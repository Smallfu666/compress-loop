"""Learn a small integer cache from the current document only. No model in the decoder."""
import math

import torch


def capacity(n):
    return min(n, max(5, 4 + math.floor((n / 128 - 4) * 16 / 3.5) - 2))


def landmarks(ids):
    """Find locally distinctive substrings and build a separate document-only rehearsal sequence."""
    x = ids.reshape(-1).long()
    n = x.numel()
    # Cover the neighbourhood of changes from repetitive to distinctive text.
    score = torch.zeros(n, device=x.device)
    for width in (1, 2, 4, 8):
        if width > n:
            break
        h = x[:n-width+1].clone()
        for i in range(1, width):
            h = h * 1000003 + x[i:i+h.numel()]
        _, inv, freq = torch.unique(h, return_inverse=True, return_counts=True)
        gain = freq[inv].float().reciprocal() / width
        for i in range(width):
            score[i:i+gain.numel()] += gain
    # Keep whole short runs together. Preserve the anchor and a short suffix.
    size = capacity(n)
    tail = min(12, (size-4)//4)
    body = size-4-tail
    idx = torch.arange(n, device=x.device)
    rank = score[4:n-tail].argsort(descending=True, stable=True)[:body].sort().values + 4
    keep = torch.cat((idx[:4], rank, idx[n-tail:]))
    # Interleave distinctive chunks and regularly spaced spans, including material not in the cache.
    chunks = x[:n//16*16].view(-1, 16)
    priority = score[:chunks.numel()].view(-1,16).sum(-1).argsort(descending=True, stable=True)
    regular = torch.arange(6,device=x.device) * chunks.shape[0] // 6
    chosen = torch.cat((priority[:6], regular)).unique(sorted=True)
    return keep, chunks[chosen].reshape(1,-1)


def initial(kv, keep):
    reduced = torch.stack([torch.stack([a[0].index_select(1, keep) for a in pair]) for pair in kv])
    anchors = reduced[..., :4, :].bfloat16().clone()
    blocks = reduced[..., 4:, :].float().reshape(-1,32)
    scales = (.71*blocks.square().mean(-1,keepdim=True).sqrt()).clamp_min_(1e-6).half()
    codes = (blocks / scales.float()).clamp(-3,3)
    return anchors, scales, codes


def pack(anchors, scales, codes):
    q = (codes.round().clamp(-3,3).int()+3).view(-1,8)
    shifts = torch.arange(8, dtype=torch.int32, device=q.device)
    planes = torch.stack([(((q >> b)&1) << shifts).sum(1,dtype=torch.int32).byte() for b in range(3)])
    return dict(prefix=anchors, scale=scales, packed=planes)


def materialize(prefix, scale, codes, dtype):
    size = (*prefix.shape[:-2], -1, prefix.shape[-1])
    body = (codes * scale.float()).reshape(size).bfloat16()
    data = torch.cat((prefix,body),-2).to(dtype)
    return [(k[None],v[None]) for k,v in data]


def unpack(wire):
    prefix, scale, packed = wire["prefix"], wire["scale"], wire["packed"]
    shifts = torch.arange(8, dtype=torch.int32, device=packed.device)
    q = torch.zeros((packed.shape[1],8), dtype=torch.int32, device=packed.device)
    for b, plane in enumerate(packed):
        q |= ((plane[:,None].int() >> shifts) & 1) << b
    return materialize(prefix, scale, q.reshape(-1,32).float()-3, torch.bfloat16)


def predict(model, kv, rehearsal, n):
    from transformers import DynamicCache
    cache = DynamicCache()
    for i, (k,v) in enumerate(kv):
        cache.update(k, v, i)
    pos = torch.arange(n, n+rehearsal.numel(), device=rehearsal.device)[None]
    logits = model(input_ids=rehearsal, position_ids=pos, past_key_values=cache, use_cache=True).logits
    return logits.float().log_softmax(-1)


@torch.no_grad()
def distill(model, kv, ids, steps=3):
    n = ids.numel()
    if n < 32:
        return {"short": [(k.bfloat16().clone(), v.bfloat16().clone()) for k,v in kv]}, []
    keep, rehearsal = landmarks(ids)
    anchors, scales, codes = initial(kv, keep)
    if not steps:
        return pack(anchors, scales, codes), []
    target = predict(model, kv, rehearsal, n)
    weights = target.exp()
    dtype = kv[0][0].dtype
    best_loss = math.inf
    best = None
    losses = []
    divisor = 512
    for step in range(steps+1):
        with torch.set_grad_enabled(step < steps):
            u = codes.detach().requires_grad_(step < steps)
            # Straight-through derivative of rounding. The forward pass sees exactly the decoded bins.
            discrete = u + (u.round()-u).detach()
            memory = materialize(anchors, scales, discrete, dtype)
            output = predict(model, memory, rehearsal, n)
            loss = (weights * (target - output)).sum(-1).mean()
            if step < steps:
                grad, = torch.autograd.grad(loss, u)
        value = float(loss.detach())
        if not math.isfinite(value):
            raise ValueError("nonfinite rehearsal loss")
        if value < best_loss:
            best_loss, best = value, codes
            if step < steps:
                best_grad = grad
        else:
            divisor *= 8
        losses.append(value)
        if step < steps:
            # A trust region in integer space. Only high-gain unsaturated bins may move.
            x = best.round().reshape(len(kv)*2,-1)
            g = best_grad.reshape_as(x)
            direction = -g.sign()
            gain = g.abs() * ((x+direction).abs() <= 3)
            idx = gain.topk(max(1, x.shape[1]//divisor), dim=1).indices
            update = direction.gather(1,idx) * (gain.gather(1,idx) > 0)
            codes = x.scatter_add(1,idx,update).view_as(best)
        del loss, output, memory, u, discrete
    return pack(anchors, scales, best), losses


class KVCompressor:
    query_window = 1

    def __init__(self, model, tokenizer):
        self.model = model

    @torch.no_grad()
    def compress(self, kv, queries, info):
        return distill(self.model, kv, info["input_ids"])[0]

    @torch.no_grad()
    def decompress(self, wire):
        if "short" in wire:
            return wire["short"]
        return unpack(wire)
