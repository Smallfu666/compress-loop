import math

import torch

from notes.lag_pq import entropy


HEADER = 512


def _directions(sample):
    groups = sample.view(len(sample), 256, 8).transpose(0, 1)
    values, basis = torch.linalg.eigh(groups.mT @ groups)
    v = basis[:, :, -1]
    q = (127 * v / v.abs().amax(1, keepdim=True)).round().to(torch.int8)
    first = (q != 0).int().argmax(1, keepdim=True)
    q = torch.where(q.gather(1, first) < 0, -q, q)
    unique = values[:, -1] > values[:, -2].clamp_min(0) * 1.00001
    return q.view(32, 8, 8), unique.view(32, 8).all(1)


def _transform(groups, q, inverse=False):
    a = q.float()
    a = a / a.norm(dim=-1, keepdim=True)
    denom = 1 + a[..., :1].abs()
    a[..., 0] += torch.where(a[..., 0] < 0, -1., 1.)
    if inverse:
        groups = groups.mT
    y = groups - ((groups * a).sum(-1, keepdim=True) / denom) * a
    return y if inverse else y.mT


def _cost(groups, step):
    scaled = groups / step
    q = scaled.round()
    # In bit units, the high-rate squared-error slope cancels the common step squared.
    distortion = (scaled - q).square().sum((0, 2, 3), dtype=torch.float64) * (6 / math.log(2))
    escape = q.abs() > 127
    symbols = q.masked_fill(escape, 128).long() + 127
    offset = torch.arange(256, device=q.device).view(1, 32, 8, 1) * 256
    counts = torch.bincount((symbols + offset).flatten(), minlength=256 * 256).view(32, 8, 256).double()
    bits = (counts * ((8 * len(groups)) / counts.clamp_min(1)).log2()).sum((1, 2))
    return distortion + bits + 16 * escape.sum((0, 2, 3))


def apply(x, code, *, inverse):
    if (not isinstance(code, torch.Tensor) or code.device.type != "cpu" or code.dtype != torch.int8
            or code.ndim != 2 or not 1 <= len(code) <= 32 or code.size(1) != 65 or not code.is_contiguous()):
        raise ValueError("invalid key reflector layout")
    idx, q = code[:, 0].long(), code[:, 1:].reshape(-1, 8, 8)
    if (idx[0] < 0 or idx[-1] >= 32 or (idx[1:] <= idx[:-1]).any() or (q == -128).any()
            or (q.abs().amax(-1) != 127).any()):
        raise ValueError("invalid key reflector data")
    idx = idx.to(x.device)
    groups = x.clone().view(len(x), 32, 8, 8)
    groups[:, idx] = _transform(groups[:, idx], q.to(x.device), inverse)
    if not torch.isfinite(groups).all():
        raise ValueError("nonfinite reflected keys")
    return groups.flatten(1)


def prepare(x, budget, stats):
    m = len(x)
    count = min(m, 512)
    idx = (2 * torch.arange(count, device=x.device) + 1) * m // (2 * count)
    sample = x[idx]
    step, _ = entropy.estimate_step(sample, budget, m)
    q, unique = _directions(sample)
    groups = sample.view(count, 32, 8, 8)
    gain = (_cost(groups, step) - _cost(_transform(groups, q), step)) * (m / count) - 65 * 8
    chosen = (unique & (gain > 0)).nonzero().flatten()
    saving = float(gain[chosen].sum())
    if not math.isfinite(saving):
        raise ValueError("nonfinite pilot savings")
    stats.update(reflect_pilot=saving, reflect_blocks=0, reflect_bytes=0, reflect_budget=budget)
    if saving <= HEADER * 8 or budget - HEADER - 65 * len(chosen) < 8192:
        return x, None
    code = torch.cat((chosen[:, None].to(torch.int8), q[chosen].flatten(1)), 1).cpu()
    stats.update(reflect_blocks=len(code), reflect_bytes=code.nbytes)
    return apply(x, code, inverse=False), code


def decode(packet, delta, m):
    if not isinstance(delta, tuple):
        return entropy.decode(packet, delta, m)
    if len(delta) != 2 or not isinstance(delta[0], float) or "plane" in packet:
        raise ValueError("invalid reflected key step")
    return apply(entropy.decode(packet, delta[0], m), delta[1], inverse=True)


def check():
    x = torch.zeros(513, 2048, device="cuda")
    assert prepare(x, 100000, {})[1] is None
    correlated = torch.ones_like(x)
    correlated[::2].neg_()
    rotated, active = prepare(correlated, 100000, {})
    assert active is not None and len(active) == 32
    torch.testing.assert_close(apply(rotated, active, inverse=True), correlated)
    tied = torch.eye(8, device=x.device).repeat(1, 256)
    assert not _directions(tied)[1].any()
    x[:, :64] = torch.arange(1, 65, device=x.device)
    x[:, -64:] = tied[1, :64]
    q, valid = _directions(x)
    assert valid.nonzero().flatten().tolist() == [0, 31]
    code = torch.cat((torch.tensor([[0], [31]], dtype=torch.int8), q[[0, 31]].flatten(1).cpu()), 1)
    y = apply(x, code, inverse=False)
    assert torch.equal(y[:, 64:-64], x[:, 64:-64]) and not torch.equal(x, y)
    assert (y[:, -64:-56] == -1).all() and not y[:, -56:].any()
    torch.testing.assert_close(x.norm(dim=1), y.norm(dim=1))
    torch.testing.assert_close(apply(y, code, inverse=True), x, atol=1e-4, rtol=1e-5)
    packet, step, received = entropy.encode(y, 100000)
    packet = entropy.repack(y, packet, step)
    assert torch.equal(decode(packet, (step, code), len(x)), apply(received, code, inverse=True))
    assert torch.equal(decode(packet, step, len(x)), received)
    bad_value = code.clone()
    bad_value[0, 1] = -128
    for bad in (bad_value, code.float(), code[:0], code[:, :-1], code.flip(0), code[[0, 0]],
                code.clone().index_fill_(1, torch.arange(1, 9), 0)):
        try:
            apply(y, bad, inverse=True)
        except ValueError:
            continue
        raise AssertionError("invalid key reflector accepted")
