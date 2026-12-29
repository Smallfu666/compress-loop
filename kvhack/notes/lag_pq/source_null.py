"""First-step calibration with a source-hidden student control."""

import hashlib
import itertools
import math
import time

import torch

from notes.lag_pq import channel, distill, recall, source_credit


def solve(g, h, stats):
    # The stable median and mass sums run on the host under deterministic algorithms.
    g, h = (x.detach().flatten().cpu().double() for x in (g, h))
    if not (torch.isfinite(g).all() and torch.isfinite(h).all()):
        raise ValueError("nonfinite source derivative")
    ordinary = g.sign()
    active = h.nonzero().flatten()
    if not active.numel() or not g.any():
        stats.update(reason="zero_shadow" if not active.numel() else "zero_clean")
        return ordinary

    ratios, order = (g[active] / h[active]).sort(stable=True)
    indices = active[order]
    mass = h[indices].abs()
    cum = mass.cumsum(0)
    k = int(torch.searchsorted(cum, cum[-1] / 2))
    pivot = indices[k]
    lam = float(ratios[k])
    z = (mass[:k].sum() - mass[k+1:].sum()) / mass[k]
    d = ordinary.clone()
    d[indices[:k]] = -h[indices[:k]].sign()
    d[indices[k+1:]] = h[indices[k+1:]].sign()
    d[pivot] = h[pivot].sign() * z.clamp(-1, 1)
    corrected = g - lam * h
    dual = float(corrected.abs().sum())
    tol_h = 1e-10 * float(mass.sum())
    tol_g = 1e-10 * float(g.abs().sum() + abs(lam) * mass.sum())
    actual, residual = float(g @ d), float(h @ d)
    if abs(residual) > tol_h or abs(actual - dual) > tol_g:
        raise ValueError("source constraint or dual gap")
    stats.update(multiplier=lam, dual=dual, continuous=actual, residual=residual,
                 tol_g=tol_g, tol_h=tol_h, pivot_mass=float(mass[k]))
    if dual <= tol_g:
        stats.update(reason="zero_gain")
        return ordinary

    d[pivot] = h[pivot].sign() * (2 * z.clamp(-1, 1)).ceil() / 2
    clean, shadow, net = float(g @ d), float(h @ d), float(corrected @ d)
    if not -tol_h <= shadow <= .5 * float(mass[k]) + tol_h or abs(net - dual) > tol_g:
        raise ValueError("source grid certificate failed")
    stats.update(clean=clean, shadow=shadow, corrected=net)
    if clean <= shadow or net <= 0 or torch.equal(ordinary, d):
        stats.update(reason="unchanged" if torch.equal(ordinary, d) else "no_contrast")
        return ordinary
    stats.update(reason="directed")
    return d


def hidden(model, cache, ids):
    seq, pos, mask = source_credit.paired(ids, cache[0][0].size(2), ablate=True)
    logits, _ = distill._log_probs(model, cache, seq, track_cache=True, position_ids=pos, attention_mask=mask)
    return recall._read(logits[:, -64:], ids)


def first(model, decoded, ids, point, kinds, grad, weights, step, stats):
    start = time.perf_counter()
    with torch.enable_grad():
        trial = channel.transform(decoded, point, kinds)
        loss = -(weights * hidden(model, trial, ids)).sum()
        h, = torch.autograd.grad(loss, point)
    del trial, loss
    d = solve(grad, h, stats).view_as(grad).to(grad)
    ordinary = channel.pack(-step * grad.sign())
    packed = channel.pack(-step * d)
    actual = channel.offsets(packed)
    if step != 2 * channel.STEP or not torch.equal(actual, (-step * d).cpu()):
        raise ValueError("source grid changed after packing")
    applied = -actual.double().flatten() / float(actual.new_tensor(step))
    stats.update(ordinary=hashlib.sha256(ordinary.numpy().tobytes()).hexdigest(),
                 grid=hashlib.sha256(packed.numpy().tobytes()).hexdigest(),
                 changed=int((actual != channel.offsets(ordinary)).sum()),
                 applied_clean=float(grad.cpu().double().flatten() @ applied),
                 applied_shadow=float(h.cpu().double().flatten() @ applied),
                 seconds=time.perf_counter() - start)
    return d


@torch.no_grad()
def measure(model, kv, decoded, ids, control, proposed):
    def clean(cache):
        return recall._read(distill._log_probs(model, cache, ids)[0], ids)

    base = clean(decoded)
    weights = 2 * (clean(kv) - base).clamp_min(0) / base.numel()
    shadow = hidden(model, decoded, ids)
    result = {}
    for name, grids in (("ordinary", control), ("directed", proposed)):
        for step, code in zip((1, 6), grids, strict=True):
            cache = channel.apply(decoded, code, channel.PROFILES["copy_both"])
            gains = [(weights * delta).sum() for delta in (clean(cache) - base, hidden(model, cache, ids) - shadow)]
            if not all(math.isfinite(float(x)) for x in gains):
                raise ValueError("nonfinite diagnostic change")
            result[f"{name}_{step}"] = dict(clean=float(gains[0]), shadow=float(gains[1]),
                                            grid=hashlib.sha256(code.numpy().tobytes()).hexdigest())
    return result


def check():
    def test(g, h):
        g, h = torch.tensor(g, dtype=torch.float64), torch.tensor(h, dtype=torch.float64)
        stats = {}
        d = solve(g, h, stats)
        # Enumerate all tiny box vertices with a single free coordinate.
        if h.any() and g.any():
            best = -math.inf
            for i in h.nonzero().flatten().tolist():
                for signs in itertools.product((-1., 1.), repeat=len(g) - 1):
                    x = g.new_tensor((*signs[:i], 0., *signs[i:]))
                    x[i] = -(x @ h) / h[i]
                    if abs(x[i]) <= 1:
                        best = max(best, float(g @ x))
            assert math.isclose(best, stats["dual"], abs_tol=1e-12)
        assert (2 * d == (2 * d).round()).all() and d.abs().max() <= 1
        return d.tolist(), stats

    d, info = test([2, 0], [1, 3])
    assert d == [1, 0] and info["shadow"] == 1 and info["clean"] == 2
    assert test([6, 2, 3], [3, 2, 1])[0] == [.5, -1, 1]
    assert test([2, -1], [0, 0])[1]["reason"] == "zero_shadow"
    assert test([0, 0], [1, 2])[1]["reason"] == "zero_clean"
    assert test([2, -4], [1, -2])[1]["reason"] == "zero_gain"
    assert test([-2, 2, 1], [1, -1, 0])[1]["multiplier"] == -2
    test([4, 2, -1, 0], [-2, 1, 0, 3])
