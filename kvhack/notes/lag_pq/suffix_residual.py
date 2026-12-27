import io

import torch

from notes.lag_pq import response, signs


def _tail(cache, rows):
    # Pack positions first, with K then V in each layer. Keys are already rotated.
    streams = [x[0, :, -rows:] for pair in cache for x in pair]
    return torch.stack(streams).permute(2, 0, 1, 3).reshape(rows, len(cache), 2, 8, 128)


def _apply(cache, code):
    n = cache[0][0].size(2)
    if (not isinstance(code, torch.Tensor) or code.device.type != "cpu" or code.dtype != torch.uint8
            or code.ndim != 5 or not 0 < len(code) <= min(n - 1, 64)
            or code.shape[1:] != (len(cache), 2, 8, 18) or not code.is_contiguous()):
        raise ValueError("invalid suffix payload")
    delta = signs.unpack(code.view(-1, 18)).view(*code.shape[:-1], 128)
    old = _tail(cache, len(code))
    new = torch.where(delta == 0, old, (old.float() + delta).bfloat16())
    if not torch.isfinite(new).all() or torch.equal(old, new):
        raise ValueError("invalid suffix update")
    for layer, pair in enumerate(cache):
        for stream, x in enumerate(pair):
            x[0, :, -len(code):] = new[:, layer, stream].transpose(0, 1)
    return cache


def _repair(kv, decoded, packet, limit, stats):
    n = kv[0][0].size(2)
    shape = (len(kv), 2, 8, 18)
    maximum = min(n - 1, 64)
    room = limit - stats["inner_bytes"]
    # Measure the first excluded row as well, including serialization overhead.
    rows = min(maximum, max(0, room // (len(kv) * 2 * 8 * 18) + 1))
    stats.update(suffix_rows=0, suffix_next=None, suffix_k=0, suffix_v=0,
                 k_before=0., k_after=0., v_before=0., v_after=0.)
    while rows:
        size = response._size((*packet, torch.zeros((rows, *shape), dtype=torch.uint8)))
        if size <= limit:
            break
        stats["suffix_next"] = size
        rows -= 1
    if not rows:
        return packet

    target = _tail(kv, rows).float()
    old = _tail(decoded, rows).float()
    error = target - old
    data = signs.pack(error.reshape(-1, 128))
    updated = (old + signs.unpack(data).reshape_as(old)).bfloat16()
    before = (target.double() - old.double()).square().sum(-1)
    after = (target.double() - updated.double()).square().sum(-1)
    active = after < before
    if not active.any():
        return packet
    data[~active.flatten().cpu()] = 0
    code = data.view(rows, *shape)
    assert response._size((*packet, code)) == size
    stats["suffix_rows"] = rows
    stats["suffix_k"], stats["suffix_v"] = active.sum((0, 1, 3)).tolist()
    stats["k_before"], stats["v_before"] = before.sum((0, 1, 3)).tolist()
    stats["k_after"], stats["v_after"] = torch.minimum(before, after).sum((0, 1, 3)).tolist()
    return (*packet, code)


def factory(aligned, cap):
    class SuffixResidual(aligned):
        @torch.no_grad()
        def compress(self, kv, queries, info):
            packet = super().compress(kv, queries, info)
            buf = io.BytesIO()
            torch.save(packet, buf)
            self.last_stats["inner_bytes"] = buf.tell()
            buf.seek(0)
            decoded = super().decompress(torch.load(buf, weights_only=True))
            return _repair(kv, decoded, packet, cap * kv[0][0].size(2), self.last_stats)

        def decompress(self, packet):
            if len(packet) == 3:
                return _apply(super().decompress(packet[:2]), packet[2])
            return super().decompress(packet)

    return SuffixResidual


def verify(kv, before, after, stats):
    rows = stats["suffix_rows"]
    counts = []
    for truth, base, result in zip(kv, before, after, strict=True):
        for x, a, b in zip(truth, base, result, strict=True):
            start = x.size(2) - rows
            assert torch.equal(a[:, :, :start], b[:, :, :start])
            x, a, b = (t[0, :, start:].double() for t in (x, a, b))
            changed = (a != b).any(-1)
            assert ((x - a).square().sum(-1) > (x - b).square().sum(-1)).equal(changed)
            counts.append(changed.sum())
    assert torch.stack(counts).view(-1, 2).sum(0).tolist() == [stats["suffix_k"], stats["suffix_v"]]


def check():
    x = torch.zeros(1, 8, 5, 128, device="cuda", dtype=torch.bfloat16)
    cache = [(x.clone(), x.clone()) for _ in range(2)]
    truth = [(x.clone(), x.clone()) for _ in range(2)]
    truth[0][0][:, 3, -1] = -.25
    truth[1][1][:, 7, -2] = .5
    packet = (torch.ones(5), None)
    stats = dict(inner_bytes=response._size(packet))
    limit = response._size((*packet, torch.zeros(2, 2, 2, 8, 18, dtype=torch.uint8)))
    assert _repair(truth, cache, packet, stats["inner_bytes"], stats) is packet
    assert _repair(cache, cache, packet, limit, stats) is packet
    one = _repair(truth, cache, packet, limit - 1, stats)
    assert len(one[2]) == 1 and stats["suffix_next"] == limit
    full = _repair(truth, cache, packet, limit, stats)
    assert len(full[2]) == 2 and response._size(full) == limit
    buf = io.BytesIO()
    torch.save(full, buf)
    buf.seek(0)
    code = torch.load(buf, weights_only=True)[2]
    bad = code.clone()
    bad[0, 0, 0, 0, 1] = 0xFC
    for invalid in (code[:0], code.repeat(3, 1, 1, 1, 1), code.float(), code[..., :-1], code * 0, bad):
        try:
            _apply(cache, invalid)
        except ValueError:
            continue
        raise AssertionError("accepted bad suffix")
    restored = _apply(cache, code)
    verify(truth, [(x, x)] * 2, restored, stats)
    for src, dst in zip(truth, restored, strict=True):
        assert all(torch.equal(a, b) for a, b in zip(src, dst, strict=True))
