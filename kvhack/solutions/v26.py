"""Encoder-only prefix rewriting. Compact new states, with only the four anchor rows retained for readout."""
import math

import torch

WRITER = "readout"


def capacity(n):
    # Four exact newly written prefix states, then 3 bits + a fp16 scale per 32 components.
    return min(n, max(5, 4 + math.floor((n / 128 - 4) * 16 / 3.5) - 2))


def summarize(ids, count):
    """Choose ordered text fragments using only the multiset of context token pairs."""
    x = ids.flatten()
    if count >= x.numel():
        return x[None]
    span = min(12, count)
    blocks = len(x)//span
    pairs = (x.long() << 32) | x.roll(1).long()
    _, which, freq = torch.unique(pairs, return_inverse=True, return_counts=True)
    score = freq[which].float().rsqrt()
    gain = score[:blocks*span].view(blocks, span).sum(1)
    slots = count // span
    chosen = gain.argsort(descending=True, stable=True)[:slots].sort().values
    start = (chosen[:, None]*span + torch.arange(span, device=x.device)).flatten()
    extra = count - slots*span
    if extra:
        available = torch.ones_like(x, dtype=torch.bool)
        available[start] = False
        start = torch.cat((start, available.nonzero().flatten()[-extra:])).sort().values
    return x[start][None]


def pool_embeddings(model, x, count):
    """Synthesize one soft input per disjoint contiguous source span."""
    emb = model.get_input_embeddings()(x).float()[0]
    group = torch.arange(x.numel(), device=x.device) * count // x.numel()
    _, inv, freq = torch.unique(x.flatten(), return_inverse=True, return_counts=True)
    vectors = emb * freq[inv, None].float().rsqrt()
    summed = emb.new_zeros((count, emb.shape[-1])).index_add_(0, group, vectors)
    scale = emb.norm(dim=-1).mean() / summed.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return (summed * scale)[None].to(next(model.parameters()).dtype)


def phase_shift(k, delta):
    d = k.shape[-1]
    angle = delta * 1_000_000.0 ** (-torch.arange(0,d,2,dtype=torch.float32,device=k.device) / d)
    u,v = k.float().chunk(2,-1)
    c,s = angle.cos(), angle.sin()
    return torch.cat((u*c-v*s, v*c+u*s),-1).to(k.dtype)


def write_memory(model, kv, ids, writer):
    from transformers import DynamicCache
    n = ids.shape[-1]
    size = capacity(n)
    if n < 6:
        return kv
    sink, body = 4, size-4
    dev = ids.device
    cache = DynamicCache()
    if writer == "readout":
        for li, (k,v) in enumerate(kv):
            cache.update(k, v, li)
        extra = summarize(ids[:,sink:],body)
        model(input_ids=extra, past_key_values=cache, position_ids=torch.arange(n,n+body,device=dev)[None],
              use_cache=True, logits_to_keep=1)
        result = []
        for layer in cache.layers:
            new_k = phase_shift(layer.keys[:, :, -body:], -body)
            result.append((torch.cat((layer.keys[:, :, :sink], new_k), 2),
                           torch.cat((layer.values[:, :, :sink], layer.values[:, :, -body:]), 2)))
        return result
    if writer == "soft":
        start = model.get_input_embeddings()(ids[:,:sink])
        args = dict(inputs_embeds=torch.cat((start, pool_embeddings(model, ids[:,sink:], body)), 1))
    elif writer in ("rewrite", "recent"):
        extra = summarize(ids[:,sink:],body) if writer == "rewrite" else ids[:,-body:]
        args = dict(input_ids=torch.cat((ids[:,:sink],extra),1))
    else:
        raise ValueError("unknown memory writer")
    pos = torch.cat((torch.arange(sink,device=dev),torch.arange(n-body,n,device=dev)))
    model(**args, position_ids=pos[None], past_key_values=cache, use_cache=True, logits_to_keep=1)
    return [(layer.keys, layer.values) for layer in cache.layers]


def pack(memory):
    values = torch.stack([torch.stack((k[0],v[0])) for k,v in memory]).bfloat16()
    prefix = values[..., :4, :].clone()
    body = values[..., 4:, :].float().reshape(-1,32)
    scale = (.71 * body.square().mean(-1,keepdim=True).sqrt()).clamp_min_(1e-6).half()
    q = ((body / scale.float()).round().clamp(-3,3).int()+3).view(-1,8)
    shifts = torch.arange(8,dtype=torch.int32,device=q.device)
    packed = torch.stack([(((q >> bit)&1) << shifts).sum(1,dtype=torch.int32).byte() for bit in range(3)])
    return dict(prefix=prefix, scale=scale, packed=packed, count=values.shape[-2])


def unpack(wire):
    prefix, scale, packed = wire["prefix"], wire["scale"], wire["packed"]
    shifts = torch.arange(8,dtype=torch.int32,device=packed.device)
    q = torch.zeros((packed.shape[1],8),dtype=torch.int32,device=packed.device)
    for bit, plane in enumerate(packed):
        q |= ((plane[:,None].int() >> shifts) & 1) << bit
    shape = (*prefix.shape[:-2], wire["count"]-prefix.shape[-2], prefix.shape[-1])
    x = ((q.reshape(-1,32).float()-3)*scale.float()).reshape(shape).bfloat16()
    values = torch.cat((prefix,x),-2)
    return [(k[None], v[None]) for k,v in values]


class KVCompressor:
    query_window = 1

    def __init__(self, model, tokenizer):
        self.model = model

    @torch.no_grad()
    def compress(self, kv, queries, info):
        return pack(write_memory(self.model, kv, info["input_ids"].reshape(1,-1), WRITER))

    @torch.no_grad()
    def decompress(self, wire):
        return unpack(wire)
