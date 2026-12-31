"""Replay historical Qwen3 queries on the received prefix before buying V rows."""

import time

import torch
from transformers.integrations.sdpa_attention import sdpa_attention_forward

from notes.lag_pq import joint_selection as joint
from notes.lag_pq.joint_selection import apply as apply


def _mask(n, positions):
    # The history already contains the self row. Never append probe K/V.
    return (torch.arange(n, device=positions.device) <= positions[:, None])[None, None]


def _replay(model, cache, ids, positions):
    from transformers.models.qwen3.modeling_qwen3 import rotate_half

    core = model.model
    hidden = core.embed_tokens(ids.index_select(1, positions))
    cos, sin = core.rotary_emb(hidden, positions[None])
    mask = _mask(ids.size(1), positions)
    queries = []
    for block, (key, value) in zip(core.layers, cache, strict=True):
        attn = block.self_attn
        x = attn.q_proj(block.input_layernorm(hidden)).view(1, len(positions), 32, 128)
        q = attn.q_norm(x).transpose(1, 2)
        q = q * cos[:, None] + rotate_half(q) * sin[:, None]
        queries.append(q)
        read, _ = sdpa_attention_forward(attn, q, key, value, mask, scaling=attn.scaling, dropout=0.)
        hidden = hidden + attn.o_proj(read.flatten(2))
        hidden = hidden + block.mlp(block.post_attention_layernorm(hidden))
    if not torch.stack(queries).isfinite().all() or not hidden.isfinite().all():
        raise ValueError("nonfinite causal replay")
    return queries


def repair(kv, decoded, queries, packet, limit, stats, model, ids):
    positions = joint._positions(ids.size(1), ids.device)
    torch.cuda.synchronize()
    start = time.perf_counter()
    student = _replay(model, decoded, ids, positions)
    torch.cuda.synchronize()
    stats["rollout_s"] = time.perf_counter() - start
    return joint.repair(kv, decoded, queries, packet, limit, stats, model, student=student)


def compare(model, ids, kv, before, after, queries, stats, selected, packet):
    positions = joint._positions(ids.size(1), ids.device)
    teacher, student, patched = [_replay(model, cache, ids, positions) for cache in (kv, before, after)]
    # Vary every future row of the first probe without changing the GEMM shapes.
    cut = int(positions[0]) + 1
    perturbed = [(k.clone(), v.clone()) for k, v in before]
    for k, v in perturbed:
        k[:, :, cut:] = 1
        v[:, :, cut:] = -1
    changed = _replay(model, perturbed, ids, positions)
    assert all(torch.equal(a[:, :, 0], b[:, :, 0]) for a, b in zip(student, changed, strict=True))
    assert any(not torch.equal(a, b) for a, b in zip(student, changed, strict=True))

    report = joint.compare(kv, before, after, queries, model, stats, selected, student=student)
    metrics = []
    for block, original, base, restored, q, qt, qs, qp in zip(
            model.model.layers, kv, before, after, queries, teacher, student, patched, strict=True):
        weight = block.self_attn.o_proj.weight.float()
        q0 = q.index_select(2, positions)

        def read(cache, probe):
            return joint._read(joint._attention(cache[0], probe, positions), cache[1], weight).double()

        target = read(original, q0)
        floor = read(original, qt) - target
        fixed = read(base, q0)
        rolled = read(base, qs)
        direct, feedback = fixed - target, rolled - fixed
        actual = read(restored, qp) - target
        terms = [x.square().sum((1, 2)) for x in (floor, direct, feedback, rolled - target)]
        terms.append(2 * (direct * feedback).sum((1, 2)))
        terms.append(actual[:, 64:].square().sum((1, 2)))
        drift = torch.stack([(x.double() - q0).square().sum() for x in (qt, qs)])
        metrics.append(torch.cat([drift, *terms]))
    total = torch.stack(metrics).sum(0)
    assert total.isfinite().all()
    fields = ["q_floor", "q_drift"] + [view + "_" + key for key in
              ("floor", "direct", "feedback", "rolled", "cross", "replayed") for view in ("full", "far")]
    report.update(zip(fields, total.tolist(), strict=True))

    for q in student:
        q[:, :, 64:] = 0
    audit = stats.copy()
    joint.repair(kv, before, queries, packet[:2], 244 * ids.size(1), audit, model, student=student)
    assert audit["wire_sha256"] == stats["wire_sha256"]
    return dict(report, held_isolated=True, future_isolated=True)


def check():
    joint.check()
    positions = torch.tensor([65, 0, 32, 65], device="cuda")
    mask = _mask(193, positions)
    assert mask.shape == (1, 1, 4, 193)
    assert torch.equal(mask[0, 0].sum(-1), positions + 1)
    assert mask[0, 0, torch.arange(4, device="cuda"), positions].all()
    q = torch.ones(1, 1, 4, 128, device="cuda")
    v = torch.arange(193, device="cuda").float()[None, None, :, None].expand(1, 1, 193, 128).contiguous()
    k = torch.zeros_like(v)
    attend = torch.nn.functional.scaled_dot_product_attention
    actual = attend(q, k, v, attn_mask=mask)
    for i, end in enumerate(positions.tolist()):
        single = attend(q[:, :, i:i+1], k[:, :, :end+1], v[:, :, :end+1])
        torch.testing.assert_close(actual[:, :, i:i+1], single)
