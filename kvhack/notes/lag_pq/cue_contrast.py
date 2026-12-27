"""Restore divergent successor choices with opposite key corrections."""

import hashlib
import io

import torch

from notes.lag_pq import response, signs


def successors(order, sizes):
    # The inner decoder validated this permutation. Its group boundaries retain exact
    # token identity even when two prediction labels collide.
    order, sizes = order.tolist(), sizes.tolist()
    group = [None] * len(order)
    pairs, start = [], 0
    for g, size in enumerate(sizes):
        end = start + size
        for t in order[start:end]:
            group[t] = g
        pairs.extend(zip(order[start:end:2], order[start+1:end:2]))
        start = end
    n = len(order) + 1
    rows = [(u+2, v+2) for u, v in pairs if max(u, v)+2 < n-64 and group[u+1] != group[v+1]]
    return torch.tensor(rows, dtype=torch.long).reshape(-1, 2)


def apply(cache, pairs, code):
    if not isinstance(code, tuple) or len(code) != 2:
        raise ValueError("invalid contrast code")
    ids, payload = code
    m = len(pairs)
    if (not isinstance(ids, torch.Tensor) or ids.device.type != "cpu" or ids.dtype != torch.int32
            or ids.ndim != 1 or not 0 < len(ids) <= 32 * 8 * len(cache)
            or not ((ids >= 0) & (ids < len(cache) * 8 * m)).all()
            or not isinstance(payload, torch.Tensor) or payload.shape != (len(ids), 18)):
        raise ValueError("invalid contrast packet")
    index, order = ids.long().sort()
    if (index[1:] == index[:-1]).any() or (torch.bincount(index // m) > 32).any():
        raise ValueError("invalid contrast indices")
    offsets = signs.unpack(payload)[order.cuda()]
    counts = torch.bincount(index // (8 * m), minlength=len(cache)).tolist()
    rows = pairs[index % m].cuda().split(counts)
    heads = (index // m % 8).cuda().split(counts)
    for (keys, _), h, t, w in zip(cache, heads, rows, offsets.split(counts), strict=True):
        if len(h):
            at = (0, h[:, None], t)
            old = keys[at]
            new = (old.float() + torch.stack((w, -w), 1)).bfloat16()
            if not (torch.isfinite(new).all() and (new != old).any(-1).all()):
                raise ValueError("invalid or ineffective key change")
            keys[at] = new
    return cache


def _bounds(p, r, shift, valid):
    # Rows index all shortlisted cue queries. Columns index the disjoint key pairs.
    m = valid.size(1)
    z = r * shift.expm1()
    b = (p * shift - z).unflatten(-1, (m, 2)).sum(-1)
    z = z.unflatten(-1, (m, 2)).sum(-1)
    own = b.reshape(8, m, 2, 4, m).diagonal(dim1=1, dim2=4).sum(2)
    score = b.sum(1)
    keep = valid & (own > 0).all(1) & torch.isfinite(score) & (score > 0)
    return score.masked_fill(~keep, 0), z.masked_fill(~keep[:, None], 0)


def _layer(src, dst, q, pairs):
    # [head, pair, cue, stream, channel], both cues at the same future phase.
    truth, old = src[0, :, pairs].float(), dst[0, :, pairs].float()
    error = truth - old
    half = (error[:, :, 0] - error[:, :, 1]) * .5
    scale = half.abs().mean(-1, keepdim=True).half().float()
    offset = torch.where(half >= 0, scale, -scale)
    new = (old + torch.stack((offset, -offset), 2)).bfloat16().float()
    delta = new - old
    gain = (delta.double() * (2 * error.double() - delta.double())).sum((-1, -2))

    def margin(keys):
        diff = keys[:, :, 0] - keys[:, :, 1]
        a, b = (q * diff[:, :, None, None]).sum(-1).unbind(2)
        return torch.minimum(a, -b)

    target, before, after = map(margin, (truth, old, new))
    lost = (target > 0) & (before <= 0)
    restored = lost & (after > 0)
    broken = ((target > 0) & (before > 0) & (after <= 0)).any(-1)
    allowed = ~broken & (gain > 0) & (delta != 0).any(-1).all(-1)
    rank = torch.minimum(target, after).masked_fill(~restored, 0).amax(-1).masked_fill(~allowed, 0)
    top = rank.argsort(dim=1, descending=True, stable=True)[:, :32]
    at = torch.arange(8, device=q.device)[:, None], top
    valid = rank[at] > 0
    rows = pairs[top].flatten(1)
    probes = q[at].flatten(1, 3).double()
    probes.masked_fill_(~valid.repeat_interleave(8, 1)[:, :, None], 0)

    def mass(keys):
        logits = probes @ keys[0].double().mT
        return logits.softmax(-1).gather(2, rows[:, None].expand(-1, probes.size(1), -1))

    shift = probes @ delta[at].flatten(1, 2).double().mT
    scores, z = _bounds(mass(src), mass(dst), shift, valid)
    counts = torch.stack((lost.sum(), broken.sum(), (rank > 0).sum(), valid.sum()))
    return scores, z, top, half[at], offset[at], gain[at], restored.sum(-1)[at], counts


def repair(frozen, kv, decoded, queries, packet, limit, stats):
    n = kv[0][0].size(2)
    if any(q.shape != (1, 32, n, 128) for q in queries):
        raise ValueError("expected full prefix queries")
    pairs = successors(*packet[0][0][3][1:3]).cuda()
    m = len(pairs)
    stats.update(cue_groups=m, cue_collapsed=0, cue_vetoes=0, cue_screen=0, cue_short=0, cue_eligible=0,
                 cue_pairs=0, cue_restored=0, cue_sse_gain=0., cue_bound=0., cue_gain=0.)
    room = limit - stats["inner_bytes"]
    if not m or room < 22:
        return packet
    pos = pairs.flatten() - 1
    cos, sin = frozen.rope_cos_sin(n + 1, 128, "cuda")
    original = cos[pos], sin[pos]

    def layers():
        for (src, _), (dst, _), q in zip(kv, decoded, queries, strict=True):
            rows = q[0].transpose(0, 1)[pos].float()
            x = frozen.rope(rows, *original, inverse=True)
            x = frozen.rope(x, cos[n:], sin[n:]) * (128 ** -.5)
            yield _layer(src, dst, x.reshape(m, 2, 8, 4, 128).permute(2, 0, 1, 3, 4), pairs)

    score, z, top, half, offset, gain, restored, counts = map(torch.stack, zip(*layers()))
    collapsed, vetoes, screen, short = counts.sum(0).tolist()
    stats.update(cue_collapsed=collapsed, cue_vetoes=vetoes, cue_screen=screen, cue_short=short,
                 cue_eligible=int((score > 0).sum()))
    winners = score.flatten().argsort(descending=True, stable=True)[:room // 22]
    winners = winners[score.flatten()[winners] > 0]
    if not len(winners):
        return packet
    ids = winners // top.size(-1) * m + top.flatten()[winners]
    payload = signs.pack(half.reshape(-1, 128)[winners])
    assert torch.equal(signs.unpack(payload), offset.reshape(-1, 128)[winners])
    _, code = response._allocate(packet, ids.int().cpu(), payload, limit)
    if code is None:
        return packet
    selected = winners[:len(code[0])]
    mask = torch.zeros_like(score, dtype=torch.bool)
    mask.view(-1)[selected] = True
    bound = score[mask].sum()
    total = z.masked_fill(~mask.unsqueeze(-2), 0).sum(-1)
    actual = bound + (total - total.log1p()).sum()
    assert torch.isfinite(actual) and actual + 1e-10 >= bound > 0
    stats.update(cue_pairs=len(selected), cue_restored=int(restored[mask].sum()),
                 cue_sse_gain=float(gain[mask].sum()), cue_bound=float(bound), cue_gain=float(actual))
    return (*packet, code)


def factory(aligned, cap):
    class Contrast(aligned):
        query_window = 0

        @torch.no_grad()
        def compress(self, kv, queries, info):
            tail = [q[:, :, -64:].contiguous() for q in queries]
            packet = super().compress(kv, tail, dict(info, query_window=64))
            if kv[0][0].size(2) < 193:
                return packet
            result = repair(self.frozen_ops, kv, super().decompress(packet), queries, packet,
                            cap * kv[0][0].size(2), self.last_stats)
            wire = io.BytesIO()
            torch.save(result, wire)
            self.last_stats.update(cue_sha256=hashlib.sha256(wire.getbuffer()).hexdigest(),
                                   query_bytes=sum(q.nbytes for q in queries),
                                   peak_allocated=torch.cuda.max_memory_allocated())
            return result

        def decompress(self, packet):
            if len(packet) != 3:
                return super().decompress(packet)
            cache = super().decompress(packet[:2])
            return apply(cache, successors(*packet[0][0][3][1:3]), packet[2])

    return Contrast


def verify(kv, before, restored, stats):
    changes, gains = [], []
    for (truth, _), (k, v), (new, value) in zip(kv, before, restored, strict=True):
        assert torch.equal(v, value) and torch.equal(k[:, :, -64:], new[:, :, -64:])
        changes.append((new != k).any(-1).sum())
        diff = new.double() - k.double()
        gains.append((diff * (2 * truth.double() - new.double() - k.double())).sum())
    assert int(torch.stack(changes).sum()) == 2 * stats["cue_pairs"]
    torch.testing.assert_close(float(torch.stack(gains).sum()), stats["cue_sse_gain"], atol=1e-7, rtol=1e-8)


def check(frozen):
    # Two previously indistinguishable key pairs and a singleton at a group boundary.
    n = 73
    order = torch.tensor([8, 0, 2, 4, 6, 1, 3, 5, 7, *range(9, n-1)], dtype=torch.int16)
    sizes = torch.tensor([1, 4, 1, 1, 1, 1, n-10], dtype=torch.int16)
    pairs = successors(order, sizes)
    assert pairs.tolist() == [[2, 4], [6, 8]]
    assert not len(successors(order[:9], sizes[:-1]))
    assert not len(successors(order, sizes.new_tensor([1, 4, 2, 2, n-10])))
    packet = (((n, 1., None, (torch.zeros_like(order), order, sizes)), None), None)
    k = torch.zeros(1, 8, n, 128, device="cuda", dtype=torch.bfloat16)
    truth = k.clone()
    truth[0, 3, [2, 6]] = .0625
    truth[0, 3, [4, 8]] = -.0625
    q = k.new_zeros(1, 32, n, 128)
    pos = pairs.flatten().cuda() - 1
    c, s = frozen.rope_cos_sin(n+1, 128, "cuda")
    raw = torch.ones(4, 4, 128, device="cuda")
    raw[1::2].neg_()
    origin = frozen.rope(raw, c[n:], s[n:], inverse=True)
    phase = frozen.rope(origin, c[pos], s[pos])
    q[0, 12:16] = q[0, 12:16].index_copy(1, pos, phase.transpose(0, 1).bfloat16())
    src, dst = [(truth, k)], [(k, k)]
    stats = dict(inner_bytes=response._size(packet))
    assert repair(frozen, src, dst, [q], packet, stats["inner_bytes"], stats) is packet
    assert repair(frozen, dst, dst, [q], packet, 8192, stats) is packet
    out = repair(frozen, src, dst, [q], packet, 8192, stats)
    assert response._size(out) <= 8192 and stats["cue_pairs"] == 2 and stats["cue_restored"] == 8
    ids, payload = out[2]
    assert sorted(ids.tolist()) == [6, 7]
    fixed = apply([(k.clone(), k)], pairs, out[2])
    assert torch.equal(fixed[0][0], truth)
    verify(src, dst, fixed, stats)
    rows = q[0, 12:16].transpose(0, 1)[pos].float()
    back = frozen.rope(frozen.rope(rows, c[pos], s[pos], inverse=True), c[n:], s[n:])
    torch.testing.assert_close(back, raw, rtol=0, atol=.01)
    logits = (back * (128 ** -.5)).double() @ truth[0, 3].double().mT
    dense = (logits.softmax(-1) * (logits.log_softmax(-1) - torch.zeros_like(logits).log_softmax(-1))).sum()
    torch.testing.assert_close(float(dense), stats["cue_gain"], rtol=1e-9, atol=1e-10)
    for bad in ((ids.long(), payload), (ids*0, payload), (ids+16, payload), (ids, payload[:, :-1]),
                (ids, payload*0), (ids, payload.float())):
        try:
            apply([(k.clone(), k)], pairs, bad)
        except ValueError:
            continue
        raise AssertionError("invalid contrast code accepted")

    # Correct pairwise odds can still take too much probability from a third key.
    def logits3(values):
        return torch.tensor(values, device="cuda", dtype=torch.float64).expand(8, 8, 3)
    p = logits3([0., -3., 2.]).softmax(-1)
    base = logits3([0., .2, 2.])
    delta = logits3([1.6, -1.6, 0.])
    assert (p * ((base + delta).log_softmax(-1) - base.log_softmax(-1))).sum() < 0
    valid = torch.ones(8, 1, dtype=torch.bool, device="cuda")
    assert not _bounds(p[:, :, :2], base.softmax(-1)[:, :, :2], delta[:, :, :2], valid)[0].any()
