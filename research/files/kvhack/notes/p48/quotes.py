"""Isolate the effect of an eight-token source quotation on later retrieval."""
import torch
from transformers import DynamicCache
from solutions.v10 import _value_log_norm, rope


def prompts(tok, ids, groups=48):
    dev = ids.device
    # One quote in each interval. Prefer locally distinctive spans without
    # inspecting any future question, label or continuation.
    tokens = ids[0, 4:-16]
    _, inverse, count = torch.unique(tokens, sorted=True, return_counts=True, return_inverse=True)
    utility = -count[inverse].float().log()
    scores = utility.unfold(0, 8, 1).sum(1)
    edges = torch.arange(groups + 1, device=dev) * scores.numel() // groups
    width = (scores.numel() + groups - 1) // groups
    at = edges[:-1, None] + torch.arange(width, device=dev)
    pick = scores[at.clamp_max(scores.numel()-1)].masked_fill(at >= edges[1:, None], -torch.inf).argmax(1)
    start = edges[:-1] + pick
    quotes = tokens[start[:, None] + torch.arange(8, device=dev)]
    def literal(s):
        y = ids.new_tensor(tok(s, add_special_tokens=False).input_ids)
        return y[None].expand(groups, -1)
    pre = literal('\nWhat comes after "')
    post = literal('"?\nThe next words are')
    real = torch.cat((pre, quotes, post), 1)
    blank = torch.cat((pre, literal(".")[:, :1].expand_as(quotes), post), 1)
    assert real.shape == blank.shape and post.size(1) >= 3
    return torch.stack((real, blank), 1)


@torch.no_grad()
def retrieve(model, tok, ids, kv, contrast):
    n = ids.numel()
    dev = ids.device
    queries = prompts(tok, ids)
    pairs, _, width = queries.shape
    total = queries.numel()
    index = torch.arange(total, device=dev)
    ordinal = index % width
    causal = (index[:, None] >= index[None]) & (index[:, None] // width == index[None] // width)
    assert torch.equal(causal.sum(1), ordinal+1)
    dtype = kv[0][0].dtype
    bias = torch.zeros(1, 1, total, n+total, device=dev, dtype=dtype)
    bias[0, 0, :, n:].masked_fill_(~causal, torch.finfo(dtype).min)
    probes = (ordinal >= width-3).nonzero().flatten()
    cache = DynamicCache()
    score = torch.empty(len(kv), 8, n, device=dev, dtype=torch.float32)
    for layer, (k, v) in enumerate(kv):
        cache.update(k, v, layer)
    visited = set()

    def read(attn, args, kw):
        layer = attn.layer_idx
        k, v = kv[layer]
        h = kw["hidden_states"]
        cos, sin = (x[0, :, None, :64] for x in kw["position_embeddings"])
        q = attn.q_norm(attn.q_proj(h[:, probes]).reshape(-1, 32, 128))
        q = rope(q, cos[probes], sin[probes]).transpose(0, 1)
        local = attn.k_norm(attn.k_proj(h).reshape(-1, 8, 128))
        keys = torch.cat((k[0], rope(local, cos, sin).transpose(0, 1)), 1).repeat_interleave(4, 0)
        best = torch.zeros(32, n, device=dev)
        for i in range(0, pairs, 8):
            part = slice(i*6, (i+8)*6)
            logits = torch.bmm(q[:, part], keys.mT).float() * 128**-.5
            logits += bias[0, 0, probes[part]].float()[None]
            weights = logits.softmax(-1)[..., :n].reshape(32, -1, 2, 3, n)
            hit, blank = weights.unbind(2)
            if contrast:
                hit = torch.maximum(hit - blank, .1 * hit)
            best = torch.maximum(best, hit.amax((1, 2)))
        strength = _value_log_norm(attn.o_proj.weight, v[0]).exp()
        score[layer] = (best.reshape(8, 4, n) * strength).mean(1)
        visited.add(layer)

    hooks = []
    try:
        for block in model.model.layers:
            hooks.append(block.self_attn.register_forward_pre_hook(read, with_kwargs=True))
        model.model(input_ids=queries.reshape(1, -1), position_ids=(n+ordinal)[None], past_key_values=cache,
                    attention_mask=bias, use_cache=True)
    finally:
        for hook in hooks:
            hook.remove()
    assert len(visited) == len(kv) and torch.isfinite(score).all()
    return score
