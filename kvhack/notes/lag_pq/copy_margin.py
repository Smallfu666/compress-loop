import hashlib
import io

import torch

from notes.lag_pq import signs


# Fixed on generic copy probes in #174, indexed relative to layer 18.
HEADS = [(18 + i // 8, i % 8) for i in (120, 53, 37, 112, 21, 23, 14, 26)]


def _layout(packet):
    order, sizes = packet[0][0][3][1:3]
    pos = order.long() + 1
    keep = pos < len(order) + 1 - 64
    ends = sizes.long().cumsum(0)
    counts = keep.long().cumsum(0)[ends - 1].diff(prepend=ends.new_zeros(1))
    return pos[keep], counts[counts > 0]


def _rows(counts, group):
    lengths = counts[group]
    start = (counts.cumsum(0) - counts)[group]
    local = torch.arange(int(lengths.sum())) - (lengths.cumsum(0) - lengths).repeat_interleave(lengths)
    return start.repeat_interleave(lengths) + local


def apply(cache, packet):
    code = packet[2]
    if not isinstance(code, tuple) or len(code) != 3:
        raise ValueError("invalid copy margin payload")
    ids, bits, scales = code
    pos, counts = _layout(packet)
    if (not all(isinstance(x, torch.Tensor) and x.device.type == "cpu" and x.is_contiguous() for x in code)
            or ids.dtype != torch.int32 or ids.ndim != 1 or not len(ids)
            or not ((0 <= ids) & (ids < len(HEADS) * len(counts))).all() or len(ids.unique()) != len(ids)
            or bits.dtype != torch.uint8 or bits.shape != (len(ids), 16)
            or scales.dtype != torch.float16 or scales.ndim != 1 or not torch.isfinite(scales).all()):
        raise ValueError("invalid copy margin fields")
    head, group = ids.long() // len(counts), ids.long() % len(counts)
    lengths = counts[group]
    if len(scales) != int(lengths.sum()):
        raise ValueError("wrong copy margin scale count")
    owner = torch.arange(len(ids)).repeat_interleave(lengths)
    if len(owner[scales != 0].unique()) != len(ids):
        raise ValueError("empty copy margin group")
    directions = signs.unpack(torch.cat((torch.ones(len(ids), 1, dtype=torch.float16).view(torch.uint8), bits), 1))
    delta = directions[owner.cuda()] * scales.cuda().float()[:, None]
    where = pos[_rows(counts, group)]
    changed = []
    for i, (layer, h) in enumerate(HEADS):
        rows = (head[owner] == i).nonzero().flatten()
        if not len(rows):
            continue
        v = cache[layer][1][0, h]
        at = where[rows].cuda()
        old = v[at]
        new = (old.float() + delta[rows.cuda()]).bfloat16()
        changed.append(torch.isfinite(new).all() & ((new != old).any(1) == (scales[rows] != 0).cuda()).all())
        v[at] = new
    if not torch.stack(changed).all():
        raise ValueError("ineffective copy margin coefficient")
    return cache


def _project(readout, weight, h):
    return (readout @ weight[:, h*512:(h+1)*512].float()).reshape(-1, 4, 128)


def _inner(x, y):
    return (x * y).sum(-1) + x.sum(-1) * y.sum(-1)


def _fit(g, src, old, groups, lengths):
    signs4 = torch.where(g >= 0, 1., -1.)
    grad = g[groups].double()
    error = src.double() - old.double()
    m = (grad * error[:, None]).sum(-1)
    initial = _inner(m, m)
    c = (signs4.double() @ g.double().transpose(1, 2))[groups]
    denom = _inner(c, c)
    scale = _inner(c, m[:, None]) / denom.masked_fill(denom <= 0, 1)
    direction = signs4[groups]
    gain = torch.zeros_like(scale)
    coeff = torch.zeros_like(scale, dtype=torch.float16)
    physical = torch.zeros_like(scale)
    for a in (scale.half(), (scale * .5).half()):
        new = (old.float()[:, None] + direction * a.float()[..., None]).bfloat16()
        delta = new.double() - old.double()[:, None]
        d = delta @ grad.transpose(1, 2)
        dot = _inner(d, m[:, None])
        saved = initial[:, None] - _inner(m[:, None] - d, m[:, None] - d)
        sse = (delta * (2 * error[:, None] - delta)).sum(-1)
        use = ((denom > 0) & (dot >= 0) & (dot <= initial[:, None]) & (sse >= 0)
               & (saved > gain) & torch.isfinite(saved) & torch.isfinite(a))
        gain = torch.where(use, saved, gain)
        coeff = torch.where(use, a, coeff)
        physical = torch.where(use, sse, physical)
    total, winner = torch.segment_reduce(gain, "sum", lengths=lengths).max(1)
    key = torch.arange(len(groups), device=g.device), winner[groups]
    signs1 = signs4[torch.arange(len(g), device=g.device), winner]
    return total, signs1, coeff[key], physical[key], initial.sum(), error.square().sum()


def _pack(packet, counts, fit, limit, stats):
    total, directions, scales, physical, margin, energy = map(torch.stack, zip(*fit))
    stats.update(margin_before=float(margin.sum()), margin_sse=float(energy.sum()))
    total = total.flatten().cpu()
    sizes = counts.repeat(len(HEADS))
    cost = 20 + 2 * sizes
    rank = (total / sizes / cost).argsort(descending=True, stable=True)
    rank = rank[total[rank] > 0]
    stats["margin_eligible"] = len(rank)
    if not len(rank):
        return packet
    lengths = sizes[rank]
    rows = _rows(sizes, rank)
    bits = signs.pack(directions.flatten(0, 1)[rank.cuda()])[:, 2:].contiguous()
    a = scales.flatten().cpu()[rows]
    ends = lengths.cumsum(0)
    cumulative = cost[rank].cumsum(0)
    room = limit - stats["inner_bytes"]
    count = int((cumulative <= room).sum())
    while count:
        end = int(ends[count-1])
        code = rank[:count].int(), bits[:count].clone(), a[:end].clone()
        wire = io.BytesIO()
        torch.save((*packet, code), wire)
        if wire.tell() <= limit:
            used = a[:end]
            mixed = (torch.segment_reduce(used.float(), "min", lengths=lengths[:count]) < 0) & (
                torch.segment_reduce(used.float(), "max", lengths=lengths[:count]) > 0)
            stats.update(margin_groups=count, margin_rows=end, margin_changed=int((used != 0).sum()),
                         margin_mixed=int(mixed.sum()), margin_gain=float(total[rank[:count]].sum()),
                         margin_sse_gain=float(physical.flatten()[rows[:end].cuda()].sum()),
                         margin_sha256=hashlib.sha256(wire.getbuffer()).hexdigest())
            return (*packet, code)
        overhead = wire.tell() - cumulative[count-1]
        count = int((cumulative[:count] <= limit - overhead).sum())
    return packet


def factory(aligned, cap, model):
    class CopyMargin(aligned):
        @torch.no_grad()
        def compress(self, kv, queries, info):
            packet = super().compress(kv, queries, info)
            n = kv[0][0].size(2)
            if n < 193:
                return packet
            stats = self.last_stats
            stats.update(margin_groups=0, margin_rows=0, margin_changed=0, margin_mixed=0, margin_eligible=0,
                         margin_gain=0., margin_sse_gain=0., margin_sha256=stats["inner_sha256"])
            decoded = super().decompress(packet)
            pos, counts = _layout(packet)
            ids = info["input_ids"][0].cuda()
            read = model.lm_head.weight[ids.unique()].float().mean(0)
            types = ids[pos[counts.cumsum(0) - counts].cuda()]
            readout = (model.lm_head.weight[types].float() - read) * model.model.norm.weight.float()
            groups = torch.arange(len(counts)).repeat_interleave(counts).cuda()
            assert torch.equal(ids[pos.cuda()], types[groups])
            at, lengths = pos.cuda(), counts.cuda()
            fit = []
            for layer, h in HEADS:
                g = _project(readout, model.model.layers[layer].self_attn.o_proj.weight, h)
                fit.append(_fit(g, kv[layer][1][0, h, at], decoded[layer][1][0, h, at], groups, lengths))
            return _pack(packet, counts, fit, n * cap, stats)

        def decompress(self, packet):
            if len(packet) == 3:
                return apply(super().decompress(packet[:2]), packet)
            return super().decompress(packet)

    return CopyMargin


def verify(kv, before, restored, stats):
    gains, counts = [], []
    for i, ((_, truth), (k, v), (key, new)) in enumerate(zip(kv, before, restored, strict=True)):
        assert torch.equal(k, key) and torch.equal(v[:, :, -64:], new[:, :, -64:])
        assert torch.equal(v[:, :, 0], new[:, :, 0])
        for h in range(8):
            if (i, h) not in HEADS:
                assert torch.equal(v[:, h], new[:, h])
                continue
            delta = new[:, h].double() - v[:, h].double()
            gain = (delta * (2 * truth[:, h].double() - v[:, h].double() - new[:, h].double())).sum(-1)
            assert (gain >= 0).all()
            gains.append(gain.sum())
            counts.append((delta != 0).any(-1).sum())
    assert int(torch.stack(counts).sum()) == stats["margin_changed"]
    torch.testing.assert_close(float(torch.stack(gains).sum()), stats["margin_sse_gain"], atol=1e-8, rtol=1e-8)


def check():
    order = torch.tensor([2, 3, 0, 1, *range(4, 67)], dtype=torch.int16)
    packet = (((68, 1., None, (None, order, order.new_tensor([3, 1, 63]))), None), None)
    pos, counts = _layout(packet)
    assert pos.tolist() == [3, 1, 2] and counts.tolist() == [2, 1]
    assert _rows(counts, torch.tensor([1, 0])).tolist() == [2, 0, 1]
    w = torch.zeros(2, 8, 4, 128, device="cuda")
    w[0, 3, :, :4] = torch.eye(4, device="cuda")
    w[1, 3, :, 4] = .25
    read = w.new_tensor([[1., 2.], [-1., -2.]])
    g = _project(read, w.flatten(1), 3)
    assert not _project(read, w.flatten(1), 4).any()
    src = torch.zeros(3, 128, device="cuda", dtype=torch.bfloat16)
    src[0], src[1] = .5, -.5
    direct = torch.stack([read[0] @ (block @ src[0].float()) for block in w[:, 3].unbind(1)])
    assert torch.equal(g[0] @ src[0].float(), direct)
    groups = torch.tensor([0, 0, 1], device="cuda")
    args = src, torch.zeros_like(src), groups, counts.cuda()
    fit = _fit(g, *args)
    zero = _fit(g * 0, *args)
    assert not zero[0].any() and not zero[2].any()
    assert fit[2].tolist() == [.5, -.5, 0.]
    assert fit[0][0] == 2 * (direct.square().sum() + direct.sum().square())
    stats = dict(inner_bytes=0)
    trials = [fit] + [zero] * 7
    assert _pack(packet, counts, trials, 22, stats) is packet
    assert _pack(packet, counts, trials, 24, stats) is packet
    assert _pack(packet, counts, [zero] * 8, 10000, stats) is packet
    result = _pack(packet, counts, trials, 10000, stats)
    assert stats["margin_mixed"] == 1 and stats["margin_changed"] == 2
    ids, bits, scales = result[2]
    assert ids.tolist() == [0] and scales.tolist() == [.5, -.5]
    x = torch.zeros(1, 8, 68, 128, dtype=torch.bfloat16, device="cuda")

    def decode(code, base=x):
        cache = [(x, base.clone()) for _ in range(36)]
        return apply(cache, (*packet, code))

    actual = decode(result[2])
    expected = [(x, x.clone()) for _ in range(36)]
    layer, h = HEADS[0]
    expected[layer][1][0, h, pos.cuda()] = src
    assert torch.equal(expected[layer][1], actual[layer][1])
    verify(expected, [(x, x)] * 36, actual, stats)
    for bad in (None, (ids + 16, bits, scales), (ids, bits[:, :-1], scales), (ids, bits, scales[:1]),
                (ids, bits, scales * 0), (ids, bits, scales * float("nan")),
                (ids.repeat(2), bits.repeat(2, 1), scales.repeat(2)), result[2]):
        try:
            decode(bad, torch.full_like(x, 1024) if bad is result[2] else x)
        except ValueError:
            continue
        raise AssertionError("invalid copy margin payload accepted")
