import io

import torch

from notes.lag_pq import response


EMPTY = dict(gradient_rows=0, response_rank=0, response_heads=0, response_rows=0,
             response_before=0., response_after=0., response_gain=0.)


def _basis(f):
    z = f.clone()
    a = f.new_ones((len(f), 8))
    rank = 0
    for i in range(8):
        energy, pivot = z.square().sum(0).max(0)
        if not i:
            cutoff = energy * 1e-10
        if energy <= 0 or energy < cutoff:
            break
        u = z[:, pivot] / energy.sqrt()
        a[:, i] = torch.where(u < 0, -1., 1.) * (1 + 2 * (u.abs() > u.square().mean().sqrt()))
        z -= u[:, None] * (u @ z)
        rank += 1
    return a, rank


def _pack(a):
    q = ((a + 3) / 2).byte().view(len(a), 2, 4)
    return (q[:, :, 0] | q[:, :, 1] << 2 | q[:, :, 2] << 4 | q[:, :, 3] << 6).cpu()


def _unpack(code):
    return torch.stack([(code >> i) & 3 for i in (0, 2, 4, 6)], -1).flatten(1).float() * 2 - 3


def _select(a, f, b, g):
    h = a.T @ a
    r = a.T @ f
    d = b.float() @ g.transpose(1, 2)
    hd = h @ d
    penalty = (d * hd).sum((1, 2))
    selected = []
    for _ in range(8):
        gain = 2 * (d * r).sum((1, 2)) - penalty
        gain[~torch.isfinite(gain)] = -torch.inf
        best, index = gain.max(0)
        if best <= 0:
            break
        selected.append(int(index))
        penalty[index] = torch.inf
        r -= hd[index]
    return selected


def _write(v, a, b):
    return (v.float() + a @ b.float()).to(v.dtype)


def repair(original, current, gradients, packet, limit, stats):
    m = current[0][1].size(2) - 65
    if limit - response._size(packet) < 2 * m + 2050:
        return packet
    norm = gradients.flatten(1).norm(dim=1)
    if not torch.isfinite(norm).all():
        raise ValueError("nonfinite source gradient")
    keep = (norm > 0) & (norm >= norm.max() * 1e-6)
    if not keep.any():
        return packet
    g = (gradients[keep] / norm[keep, None, None]).transpose(0, 1)
    stats["gradient_rows"] = g.size(1)

    def error(i):
        return original[i][1][0, :, 1:-64].float() - current[i][1][0, :, 1:-64].float()

    f = g.new_zeros((m, g.size(1)))
    for i, block in enumerate(g.split(8)):
        f += (error(i) @ block.transpose(1, 2)).sum(0)
    a, rank = _basis(f)
    stats["response_rank"] = rank
    if not rank:
        return packet
    x = a[:, :rank]
    gram = x.T @ x
    gram.diagonal().add_(.001 * gram.diagonal().mean())
    fit = torch.linalg.solve(gram, x.T)
    b = g.new_zeros((len(g), 8, 128), dtype=torch.float16)
    for i in range(len(current)):
        b[8*i:8*i+8, :rank] = fit @ error(i)

    # BF16 rounding can erase individual updates or break cancellation across heads.
    selected = []
    code = _pack(a)
    before = float(f.double().square().sum())
    stats.update(response_before=before, response_after=before)
    result = packet
    gain = rows = 0
    for head in _select(a, f, b, g):
        i, j = divmod(head, 8)
        v = current[i][1][0, j, 1:-64]
        delta = _write(v, a, b[head]).float() - v.float()
        e = original[i][1][0, j, 1:-64].float() - v.float()
        drop = float((delta.double() * (2 * e.double() - delta.double())).sum())
        if not 0 < drop < float("inf"):
            continue
        selected.append(head)
        patch = torch.tensor(selected, dtype=torch.int16), code, b[selected].cpu()
        candidate = (*packet, patch)
        if response._size(candidate) > limit:
            break
        gain += drop
        rows += int(delta.any(-1).sum())
        f -= delta @ g[head].T
        after = float(f.double().square().sum())
        if after < before:
            result = candidate
            stats.update(response_heads=len(selected), response_rows=rows, response_after=after, response_gain=gain)
    return result


def apply(cache, patch):
    if (not isinstance(patch, tuple) or len(patch) != 3
            or any(not isinstance(t, torch.Tensor) or t.device.type != "cpu" or not t.is_contiguous()
                   for t in patch)):
        raise ValueError("invalid response packet")
    heads, code, weights = patch
    m = cache[0][1].size(2) - 65
    if (m < 128 or heads.dtype != torch.int16 or heads.ndim != 1 or not 1 <= len(heads) <= 8
            or heads.min() < 0 or heads.max() >= 8 * len(cache) or heads.unique().numel() != len(heads)
            or code.dtype != torch.uint8 or code.shape != (m, 2)
            or weights.dtype != torch.float16 or weights.shape != (len(heads), 8, 128)
            or not torch.isfinite(weights).all()):
        raise ValueError("invalid response fields")
    device = cache[0][1].device
    a = _unpack(code.to(device))
    result = list(cache)
    for head, b in zip(heads.tolist(), weights.to(device), strict=True):
        i, j = divmod(head, 8)
        if result[i] is cache[i]:
            k, v = cache[i]
            result[i] = k, v.clone()
        v = result[i][1][0, j, 1:-64]
        v.copy_(_write(v, a, b))
    return result


def check():
    z = torch.zeros(1, 8, 194, 128, device="cuda", dtype=torch.bfloat16)
    source = z.clone()
    source[0, 3, 1:-64, 7] = 1
    original, current = [(z, source)], [(z, z)]
    g = z.new_zeros((2, 8, 128), dtype=torch.float32)
    packet = (None, None)
    assert repair(original, current, g, packet, 100000, EMPTY.copy()) is packet
    g[:, 3, 7] = 1
    assert repair(original, current, g, packet, 1, EMPTY.copy()) is packet
    stats = EMPTY.copy()
    saved = repair(original, current, g, packet, 100000, stats)
    assert stats["response_rank"] == stats["response_heads"] == 1 and stats["response_rows"] == 129
    buf = io.BytesIO()
    torch.save(saved, buf)
    buf.seek(0)
    heads, code, b = patch = torch.load(buf, weights_only=True)[2]
    assert heads.tolist() == [3] and not b[:, 1:].any()
    updated = apply(current, patch)
    assert (updated[0][1].float() - source).square().sum() < .001
    assert not z.any() and not updated[0][1][:, :, -64:].any() and not updated[0][1][:, :, 0].any()
    symbols = g.new_tensor([[-3, -1, 1, 3, 3, 1, -1, -3]])
    assert _pack(symbols).tolist() == [[228, 27]]
    assert torch.equal(_unpack(_pack(symbols)).cuda(), symbols)
    ones = g.new_ones((3, 1))
    tied = g.new_ones((2, 1, 1))
    assert _select(ones, ones, tied, tied) == [0]
    assert _select(ones, 2 * ones, tied, tied) == [0, 1]
    # Opposite heads cancel. Correcting either alone would increase joint error.
    source[0, 4, 1:-64, 7] = -1
    g[:, 4, 7] = 1
    assert repair(original, current, g, packet, 100000, EMPTY.copy()) is packet
    for bad in ((heads.repeat(2), code, b.repeat(2, 1, 1)), (heads + 8, code, b), (heads, code[:-1], b),
                (heads, code, b * torch.inf), (heads, code.int(), b), (heads, code, b[:, :7])):
        try:
            apply(current, bad)
        except ValueError:
            continue
        raise AssertionError("accepted invalid response patch")
