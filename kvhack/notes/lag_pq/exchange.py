"""Exchange eight prefix-specific key directions with the last entropy group."""
import math

import torch

from notes.lag_pq import entropy, pq


DEBIT = 9216 + 1024  # Eight packed directions and a conservative tensor framing allowance.


def _pack(vectors):
    blocks = torch.nn.functional.pad(vectors.T, (0, 8)).reshape(8, 64, 32)
    scale = (blocks.abs().amax(2) / 7).clamp_min(2 ** -24).half()
    q = ((blocks / scale.float().unsqueeze(2)).round().clamp(-7, 7) + 7).byte().flatten(1)
    return torch.cat((scale.contiguous().view(torch.uint8), q[:, ::2] | (q[:, 1::2] << 4)), 1).cpu()


def _basis(code):
    if (not isinstance(code, torch.Tensor) or code.device.type != "cpu" or code.dtype != torch.uint8
            or code.shape != (8, 1152) or not code.is_contiguous() or code.storage_offset()):
        raise ValueError("invalid exchange header")
    scale = code[:, :128].view(torch.float16)
    data = code[:, 128:]
    q = torch.stack((data & 15, data >> 4), -1).reshape(8, 64, 32)
    if (not ((scale > 0) & (scale <= 1/7 + .001)).all() or (q == 15).any() or (q[:, -1, -8:] != 7).any()):
        raise ValueError("invalid exchange basis fields")
    b = ((q.cuda().double() - 7) * scale.cuda().double().unsqueeze(2)).flatten(1)[:, :2040]
    gram = b @ b.T
    eig = torch.linalg.eigvalsh(gram)
    if eig[0] < .25 or eig[-1] > 4:
        raise ValueError("ill-conditioned exchange basis")
    u = torch.linalg.solve_triangular(torch.linalg.cholesky(gram), b, upper=False).T
    if not torch.allclose(u.T @ u, torch.eye(8, device=u.device, dtype=u.dtype), atol=1e-10, rtol=0):
        raise ValueError("nonorthogonal exchange basis")
    return u


def _swap(x, u):
    t, c = x.double().split((2040, 8), 1)
    w = t @ u
    y = torch.cat((t + (c - w) @ u.T, w), 1).float()
    if not torch.isfinite(y).all():
        raise ValueError("nonfinite exchange")
    return y


def _sse(x, y):
    return float((x.double() - y.double()).square().sum())


def prepare(x, budget, stats, codes, weights, reserve):
    m = len(x)
    stats.update(exchange_bytes=0, exchange_budget=budget, exchange_pilot=None)
    if m < 16 or budget - DEBIT < 8192 + 16 * m:
        return x, None
    n = min(m, 512)
    rows = (2 * torch.arange(n, device=x.device) + 1) * m // (2 * n)
    sample = x[rows]
    step, peak = entropy.estimate_step(sample, budget, m)
    if not peak:
        return x, None
    t = x[:, :2040].double()
    normalized = (t / (t.square().mean(1, keepdim=True) + step**2 / (2 * math.pi * math.e)).sqrt()).float()
    with torch.random.fork_rng():
        torch.manual_seed(486)
        _, s, vectors = torch.svd_lowrank(normalized, q=16, niter=2)
    if s[7] <= s[0] * 1e-6:
        return x, None
    code = _pack(vectors[:, :8])
    try:
        u = _basis(code)
    except ValueError:
        return x, None
    rotated = _swap(sample, u)
    trial, _ = entropy.estimate_step(rotated, budget - DEBIT, m)
    plain = (sample / step).round() * step
    matched = _swap((rotated / step).round() * step, u)
    swapped = _swap((rotated / trial).round() * trial, u)
    before, after = _sse(sample, plain), _sse(sample, swapped)
    subset = [(None, y[rows], cross) for _, y, cross in codes]

    def innovation(k):
        return pq._innovations(subset, (k / weights).view(n, 2, 1024)).flatten(1)

    v = innovation(plain)
    vstep, _ = entropy.estimate_step(v, reserve, m)

    def error(y):
        return _sse(y, (y / vstep).round() * vstep)

    stats["exchange_pilot"] = dict(rows=n, plain_step=step, trial_step=trial, plain=before, trial=after,
                                   matched=_sse(sample, matched), v_step=vstep, v_plain=error(v),
                                   v_matched=error(innovation(matched)), v_trial=error(innovation(swapped)),
                                   carrier_plain=_sse(sample[:, -8:], plain[:, -8:]),
                                   carrier_trial=_sse(sample[:, -8:], swapped[:, -8:]),
                                   rank_energy=float(rotated[:, -8:].double().square().sum()))
    if after >= before:
        return x, None
    stats["exchange_bytes"] = code.nbytes
    return _swap(x, u), code


def decode(packet, delta, m):
    if isinstance(delta, float):
        return entropy.decode(packet, delta, m)
    if not isinstance(delta, tuple) or len(delta) != 2 or not isinstance(delta[0], float) or "plane" in packet:
        raise ValueError("invalid exchange step")
    u = _basis(delta[1])
    return _swap(entropy.decode(packet, delta[0], m), u)


def check():
    x = torch.zeros(513, 2048, device="cuda")
    assert prepare(x, 100000, {}, (), None, None)[1] is None
    assert prepare(x, DEBIT, {}, (), None, None)[1] is None
    vectors = x.new_zeros(2040, 8)
    vectors[:32] = torch.eye(8, device=x.device).repeat_interleave(4, 0) * .5
    code = _pack(vectors)
    assert code.nbytes == 9216
    u = _basis(code)
    torch.testing.assert_close(u, vectors.double())
    x[0, :4], x[1, -8] = .4, .9
    x[2, :4], x[2, -8] = 2**20, .25
    x[3, 3:6] = -0.
    y = _swap(x, u)
    torch.testing.assert_close(_swap(y, u), x)
    torch.testing.assert_close(y.double().norm(dim=1), x.double().norm(dim=1))
    restored = _swap(y.round(), u)
    assert math.isclose(_sse(x[0], restored[0]), .04, abs_tol=1e-6)
    assert math.isclose(_sse(x[1], restored[1]), .81, abs_tol=1e-6)
    for bad in (code.float(), code[:7], code.repeat(1, 2), code[[0]*8],
                code.clone().index_fill_(1, torch.tensor([1151]), 0),
                code.clone().index_fill_(1, torch.tensor([128]), 255),
                code.clone().index_fill_(1, torch.tensor([0, 1]), 0)):
        try:
            _basis(bad)
        except ValueError:
            continue
        raise AssertionError("invalid exchange basis accepted")
    x[2].zero_()
    packet, step, received = entropy.encode(_swap(x, u), 100000)
    assert torch.equal(decode(packet, (step, code), len(x)), _swap(received, u))
    assert torch.equal(decode(packet, step, len(x)), received)
