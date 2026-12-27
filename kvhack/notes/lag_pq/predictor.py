import torch

from notes.lag_pq import value


PROFILES = ("direct", "calibrated", "head_gain", "joint_gain")
ADAPTIVE = PROFILES[2:]


def features(codec, decoded):
    return torch.cat([z for k, v, _ in codec.analyze(decoded) for z in (k, v)], 1)


def solve(x, y, rank):
    mean = x.mean(0)
    scale = x.std(0, unbiased=False).clamp_min(1e-5)
    design = torch.cat(((x - mean) / scale, x.new_ones(len(x), 1)), 1)
    gram = (design.T @ design) / len(x)
    gram.diagonal()[:-1].add_(.1)
    lower = torch.linalg.cholesky(gram)
    target = torch.linalg.solve_triangular(lower, (design.T @ y) / len(x), upper=False)
    u, s, basis = torch.svd_lowrank(target, q=min(rank + 24, *target.shape), niter=2)
    a = torch.linalg.solve_triangular(lower.T, u[:, :rank] * s[:rank], upper=True)
    return mean, scale, a, basis[:, :rank].T


def _gain(x, y, dims):
    gain = (x * y).sum(dims, keepdim=True) / x.square().sum(dims, keepdim=True).clamp_min(1e-12)
    return gain.clamp_(0, 2).half()


def _predict(model, x, capture=None):
    mean, scale, a, b, _ = model
    z = ((x - mean) / scale) @ a[:-1] + a[-1]
    if capture is not None:
        capture.append((z, b, model[-1]))
    return (z @ b).view(len(x), 288, 128)


def load(asset, *, width=3072):
    mean, scale, a, basis, gains = asset
    if basis[0].dtype != torch.int8 or basis[0].shape != (value.RANK, 288, 128) or basis[1].shape != (value.RANK, 288, 1):
        raise ValueError("invalid value synthesis basis")
    for t, shape, dtype in ((mean, (width,), torch.float32), (scale, (width,), torch.float32),
                            (a, (width + 1, value.RANK), torch.float16), (gains, (1, 288, 1), torch.float16),
                            (basis[1], (value.RANK, 288, 1), torch.float32)):
        if t.dtype != dtype or t.shape != shape or not torch.isfinite(t).all():
            raise ValueError("invalid value regression parameters")
    if not (scale > 0).all() or not (basis[1] > 0).all() or not ((gains >= 0) & (gains <= 2)).all():
        raise ValueError("invalid value predictor scale")
    return mean.cuda(), scale.cuda(), a.cuda().float(), value._restore(basis).flatten(1), gains.cuda().float()


def fit(inputs, errors):
    mean, scale, a, b = solve(torch.cat(inputs[:2]), torch.cat(errors[:2]), value.RANK)
    basis = value._quantize(b.contiguous().view(value.RANK, 288, 128))
    asset = mean.cpu(), scale.cpu(), a.half().cpu(), basis
    provisional = (*asset, torch.ones(1, 288, 1, dtype=torch.float16))
    x = _predict(load(provisional, width=mean.numel()), inputs[2])
    y = errors[2].view_as(x)
    gain = _gain(x, y, (0, 2))
    total = y.square().sum()
    return (*asset, gain.cpu()), dict(rank=value.RANK, direct_nmse=float((y - x).square().sum() / total),
                                     fitted_nmse=float((y - x * gain).square().sum() / total))


def encode(frozen, codec, model, name, source, body):
    codec.last_stats.update(side_groups=len(body[1][1]), gain_bytes=0)
    if name not in ADAPTIVE:
        return body
    decoded = codec._restore(body)
    x = _predict(model, features(codec, decoded))
    y = value.error(frozen, codec.blocks, source, decoded).view_as(x)
    heads = _gain(x, y, (0, 2))
    gains = (heads.cpu(),)
    if name == "joint_gain":
        gains += (_gain(x * heads, y, (1, 2)).cpu(),)
    codec.last_stats.update(gain_bytes=sum(t.nbytes for t in gains))
    return body, gains


def decode(codec, model, name, packet):
    body, gains = packet if name in ADAPTIVE else (packet, ())
    decoded = codec._restore(body)
    x = _predict(model, features(codec, decoded), getattr(codec, "predictor_capture", None))
    if name == "calibrated":
        x.mul_(model[-1])
    if name in ADAPTIVE:
        shapes = [(1, 288, 1)]
        if name == "joint_gain":
            shapes.append((len(x), 1, 1))
        for gain, shape in zip(gains, shapes, strict=True):
            if gain.shape != shape or gain.dtype != torch.float16 or not ((gain >= 0) & (gain <= 2)).all():
                raise ValueError("invalid adaptive V gain")
            x.mul_(gain.cuda())
    return value.add(codec.blocks, decoded, x.flatten(1).split(18432, 1))


def check():
    x, y = torch.randn(48, 8, device="cuda"), torch.randn(48, 11, device="cuda")
    mean, scale, a, b = solve(x, y, 9)
    d = torch.cat(((x - mean) / scale, x.new_ones(len(x), 1)), 1)
    gram = d.T @ d
    gram.diagonal()[:-1].add_(.1 * len(x))
    torch.testing.assert_close(a @ b, torch.linalg.solve(gram, d.T @ y), atol=1e-4, rtol=1e-4)
    pred = torch.randn(8, 3, 5, device="cuda")
    truth = pred * pred.new_tensor([0., .75, 1.5]).view(1, 3, 1)
    g = _gain(pred, truth, (0, 2))
    assert torch.equal(pred * g, truth)
    r = _gain(pred, pred * .5, (1, 2))
    assert r.shape == (8, 1, 1) and (r == .5).all()
