import torch


PROFILES = {"radial_k": 0, "radial_v": 1}


def fit(original, decoded, kind):
    offsets = []
    for src, dst in zip(original, decoded, strict=True):
        x = src[kind][0, :, 1:-64].float()
        y = dst[kind][0, :, 1:-64].float()
        offsets.append(((x - y) * y).sum(-1) / y.square().sum(-1).clamp_min(1e-12))
    matrix = torch.cat(offsets).T.contiguous().clamp(-.25, .25)
    _, basis = torch.linalg.eigh(matrix.T @ matrix)
    basis = basis[:, -4:]
    factors = matrix @ basis
    scale = factors.abs().amax(0).clamp_min(1e-6) / 127
    code = (factors / scale).round().clamp(-127, 127).to(torch.int8)
    return code.cpu(), (scale[:, None] * basis.T).half().contiguous().cpu()


def apply(decoded, factors, kind):
    x = decoded[0][kind]
    n = x.size(2) - 65
    if not isinstance(factors, tuple) or len(factors) != 2 or n < 128:
        raise ValueError("invalid radial packet")
    rows, basis = factors
    if (not all(isinstance(t, torch.Tensor) and t.device.type == "cpu" for t in factors)
            or rows.dtype != torch.int8 or rows.shape != (n, 4) or (rows == -128).any()
            or basis.dtype != torch.float16 or basis.shape != (4, 8 * len(decoded))
            or not torch.isfinite(basis).all()):
        raise ValueError("invalid radial factors")
    offsets = (rows.to(x.device).float() @ basis.to(x.device).float()).clamp(-.25, .25)
    out = []
    for pair, delta in zip(decoded, offsets.T.split(8), strict=True):
        streams = list(pair)
        y = pair[kind]
        mid = y[:, :, 1:-64].float() * (1 + delta[None, :, :, None])
        streams[kind] = torch.cat((y[:, :, :1], mid.to(y.dtype), y[:, :, -64:]), 2)
        out.append(tuple(streams))
    return out


def error(original, decoded, kind):
    return float(sum((a[kind][:, :, 1:-64].float() - b[kind][:, :, 1:-64].float()).square().sum()
                     for a, b in zip(original, decoded, strict=True)))


def check():
    y = torch.ones(1, 8, 193, 128, device="cuda", dtype=torch.bfloat16)
    x = y.clone()
    x[:, :, 1:65] *= 1.125
    x[:, :, 65:-64] *= .875
    for kind in (0, 1):
        src, dst = [(x, x)], [(y, y)]
        code = fit(src, dst, kind)
        out = apply(dst, code, kind)
        assert out[0][1 - kind] is y and torch.equal(out[0][kind], x)
        assert error(src, out, kind) < error(src, dst, kind)
    rows, basis = code
    for bad in ((rows[1:], basis), (rows, basis.float()), (rows, basis * float("nan"))):
        try:
            apply(dst, bad, 0)
        except ValueError:
            continue
        raise AssertionError("invalid radial packet accepted")
