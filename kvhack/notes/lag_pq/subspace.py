import torch

from notes.lag_pq import response, signs


PROFILES = {"prefix_svd_k": 0, "prefix_svd_v": 1}
MAX_RANK = 8


def fit(source, decoded, kind, body, limit):
    heads = 8 * len(decoded)
    m = decoded[0][0].size(2) - 65
    reserve = torch.zeros(len(decoded), 2, 8, 64, dtype=torch.uint8)
    room = limit - response._size((body, reserve))
    rank = min(MAX_RANK, room // (18 * heads + m + 4))
    while rank > 0:
        blank = (torch.zeros(rank * heads, 18, dtype=torch.uint8),
                 torch.zeros(m, rank, dtype=torch.int8), torch.ones(rank))
        if response._size((body, reserve, blank)) <= limit:
            break
        rank -= 1
    if rank <= 0:
        return None
    error = torch.cat([a[kind][0, :, 1:-64].float() - b[kind][0, :, 1:-64].float()
                       for a, b in zip(source, decoded, strict=True)], 0).transpose(0, 1).reshape(m, -1)
    with torch.random.fork_rng():
        torch.manual_seed(336)
        _, _, vectors = torch.svd_lowrank(error, q=rank + 8, niter=2)
    bits = signs.pack(vectors[:, :rank].T.contiguous().view(-1, 128))
    basis = signs.unpack(bits).view(rank, -1)
    gram = basis @ basis.T
    gram.diagonal().add_(1e-4)
    weights = torch.linalg.solve(gram, basis @ error.T).T.contiguous()
    scale = weights.abs().amax(0).clamp_min(1e-6) / 127
    code = (weights / scale).round().clamp(-127, 127).to(torch.int8)
    factors = bits, code.cpu(), scale.cpu()
    assert response._size((body, reserve, factors)) <= limit
    return factors


def apply(decoded, factors, kind):
    if (not isinstance(factors, tuple) or len(factors) != 3
            or not all(isinstance(x, torch.Tensor) and x.device.type == "cpu" for x in factors)):
        raise ValueError("invalid subspace packet")
    bits, code, scale = factors
    rank = scale.numel()
    m = decoded[0][0].size(2) - 65
    if (m < 128 or not 1 <= rank <= MAX_RANK or scale.shape != (rank,) or scale.dtype != torch.float32
            or not torch.isfinite(scale).all() or not (scale > 0).all()
            or bits.shape != (rank * len(decoded) * 8, 18)
            or code.shape != (m, rank) or code.dtype != torch.int8 or (code == -128).any()):
        raise ValueError("invalid subspace factors")
    basis = signs.unpack(bits).view(rank, -1)
    weights = code.cuda().float() * scale.cuda()
    result = []
    for pair, block in zip(decoded, basis.split(1024, 1), strict=True):
        values = list(pair)
        x = pair[kind]
        correction = (weights @ block).view(m, 8, 128).transpose(0, 1)
        middle = (x[:, :, 1:-64].float() + correction).to(x.dtype)
        if not torch.isfinite(middle).all():
            raise ValueError("nonfinite subspace reconstruction")
        values[kind] = torch.cat((x[:, :, :1], middle, x[:, :, -64:]), 2)
        result.append(tuple(values))
    return result


def check():
    x = torch.zeros(1, 8, 193, 128, device="cuda", dtype=torch.bfloat16)
    y = x.clone()
    y[:, :, 1:65] = 1
    y[:, :, 65:-64] = -1
    src, dst = [(y, y)], [(x, x)]
    for kind in (0, 1):
        assert fit(src, dst, kind, None, 1) is None
        factors = fit(src, dst, kind, None, 8192)
        pair = apply(dst, factors, kind)[0]
        assert pair[1-kind] is x
        assert torch.equal(pair[kind][:, :, :1], x[:, :, :1])
        assert torch.equal(pair[kind][:, :, -64:], x[:, :, -64:])
        assert (pair[kind].float() - y).square().mean() < 1e-3
    bits, code, scale = factors
    for bad in ((bits[1:], code, scale), (bits, code[:-1], scale), (bits, code, scale * float("nan"))):
        try:
            apply(dst, bad, 1)
        except ValueError:
            continue
        raise AssertionError("invalid subspace factors accepted")
