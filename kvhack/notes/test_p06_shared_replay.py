"""CPU verification for #99. Pack independent continuations after one shared KV prefix.

The attention override is for an isolated test interpreter. The original evaluator is restored
even when a forward call fails. This is a reference for the encoder side only.
"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p06_kl_eval as p  # noqa: E402


@torch.no_grad()
def shared_replay(model, kv, mask, seg, n, prompt):
    """Return [segments, segment length, vocabulary] log probabilities using one context cache."""
    parts = torch.cat((prompt.expand(len(seg), -1), seg[:, :-1]), 1)
    batch, width = parts.shape
    t = torch.arange(batch * width, device=parts.device)
    # Each continuation starts at the original cache length, even with a physically compact mask.
    pos = (n + t % width)[None]
    group = t // width
    causal = (group[:, None] == group[None, :]) & (t[None, :] <= t[:, None])
    cache = p.DynamicCache()
    for li, (k, v) in enumerate(kv):
        assert k.shape[0] == v.shape[0] == 1
        cache.update(k, v, li)

    def attention(module, query, key, value, attention_mask, **kw):
        batch_size, hq, qlen, _ = query.shape
        hk = key.shape[1]
        assert batch_size == 1 and qlen == batch * width and hq % hk == 0
        past = key.shape[2] - qlen
        valid = mask[module.layer_idx] if mask is not None else causal.new_ones((hk, past))
        visible = torch.cat((valid[:, None].expand(hk, qlen, past), causal[None].expand(hk, -1, -1)), dim=-1)
        visible = visible.repeat_interleave(hq // hk, dim=0)[None]
        out = p.F.scaled_dot_product_attention(query, key, value, attn_mask=visible,
                                                scale=module.scaling, enable_gqa=True)
        return out.transpose(1, 2).contiguous(), None

    p.AttentionInterface.register("p06", attention)
    try:
        logits = model(input_ids=parts.reshape(1, -1), position_ids=pos, past_key_values=cache, use_cache=True).logits
    finally:
        p.AttentionInterface.register("p06", p.p06_attention)
    return logits.reshape(batch, width, -1)[:, prompt.shape[1] - 1:].double().log_softmax(-1)


def tiny():
    model = p.build_tiny(211, layers=2, kv_heads=2, group=3, dim=16, vocab=64)
    ids = p.synthetic_context(64, 96, 211)
    kv, scores = p.prefill(model, ids)
    mask = p.keep_mask(scores, .375, 8)
    seg = torch.stack([ids[0, s:s + 6] for s in p.segments(96, 6, 10)])
    return model, ids, kv, mask, seg, p.prompt_ids(model)


@torch.no_grad()
def test_direct_teacher_and_replay_causality():
    model, ids, kv, mask, seg, prompt = tiny()
    teacher = p.replay(model, kv, None, seg, 96, prompt)
    whole = torch.cat([ids.expand(len(seg), -1), prompt.expand(len(seg), -1), seg[:, :-1]], 1)
    raw = model(input_ids=whole, use_cache=False).logits[:, -seg.shape[1]:].double().log_softmax(-1)
    assert (teacher - raw).abs().max() < 2e-5
    assert p.kl(raw, teacher).abs().max() < 1e-10
    ref = shared_replay(model, kv, mask, seg, 96, prompt)
    for j in range(seg.shape[1]):
        changed = seg.clone()
        changed[:, j:] = (changed[:, j:] + 1) % 64
        trial = shared_replay(model, kv, mask, changed, 96, prompt)
        assert torch.equal(ref[:, :j + 1], trial[:, :j + 1])


def test_one_cache_with_unequal_gqa_masks():
    model, _, kv, mask, seg, prompt = tiny()
    mask[0, 0, 4:] = False
    mask[1, 1, 18:34] = True
    for valid in (None, mask):
        out = shared_replay(model, kv, valid, seg, 96, prompt)
        expected = p.replay(model, kv, valid, seg, 96, prompt)
        print("Max log-probability error", float((out - expected).abs().max()))
        assert (out - expected).abs().max() < 2e-5
        changed = seg.clone()
        changed[0] = (changed[0] + 7) % 64
        trial = shared_replay(model, kv, valid, changed, 96, prompt)
        assert not torch.equal(out[0], trial[0]) and torch.equal(out[1:], trial[1:])
        assert torch.equal(out[:, 0], trial[:, 0])
        reverse = shared_replay(model, kv, valid, seg.flip(0), 96, prompt).flip(0)
        assert (reverse - out).abs().max() < 2e-5
    masked = [tuple(x.masked_fill(~mask[l][None, :, :, None], 888.) for x in pair) for l, pair in enumerate(kv)]
    assert torch.equal(out, shared_replay(model, masked, mask, seg, 96, prompt))


def test_40_segments_and_quantized_student():
    model = p.build_tiny(2)
    ids = p.synthetic_context(model.config.vocab_size, 384, 2)
    kv, scores = p.prefill(model, ids)
    mask = p.keep_mask(scores, .25, 16)
    seg = torch.stack([ids[0, s:s + 8] for s in p.segments(384, 8, 40)])
    prompt = p.prompt_ids(model)
    student = p.decode(model, p.encode(model, kv, mask, torch.ones(4, 4, 2)))
    refs = []
    for fn in [p.replay, shared_replay]:
        teacher = fn(model, kv, None, seg, 384, prompt)
        candidate = fn(model, student, mask, seg, 384, prompt)
        refs.append(p.kl(teacher, candidate))
    print("Mean KL", *[float(v.mean()) for v in refs], "max difference", float((refs[0] - refs[1]).abs().max()))
    assert (refs[0] - refs[1]).abs().max() < 2e-5


def test_direction_of_kl():
    t = torch.tensor([[[.97, .02, .01], [.20, .70, .10]]], dtype=torch.float64)
    s = torch.tensor([[[.05, .85, .10], [.20, .30, .50]]], dtype=torch.float64)
    expected = sum(a * math.log(a / b) for a, b in zip(t.flatten().tolist(), s.flatten().tolist())) / 2
    assert math.isclose(float(p.kl(t.log(), s.log())[0]), expected, rel_tol=1e-12)
    assert abs(float(p.kl(s.log(), t.log())[0]) - expected) > .1
