"""One simultaneous K and innovation step per aligned row and layer block."""

import hashlib
import io
import time

import torch

from notes.lag_pq import entropy


EPS = 1e-6


def _moves(x, y, cross, w, d, s, q, p):
    # Work in cells of the two received quantizers, weighting each stream equally.
    c = cross.double()
    scale = d / w.double()
    A = scale[:, None] * c / s
    cols = c.abs().argsort(dim=1, descending=True, stable=True)[:, :4]
    coupling = A.gather(1, cols)
    cost = 1 + 2 * A.square().sum(1)
    moves = []
    for start in range(0, len(q), 512):
        part = slice(start, start + 512)
        k, v = q[part].double(), p[part].double()
        r = x[part].double() / scale - k
        target = y[part].double()
        residual = (target - (k * scale) @ c) / s
        e = residual - v
        grad = r + 2 * (e @ A.T)
        scores = []
        for a in (-1, 1):
            b = -a * coupling.sign()
            gk = 2 * a * grad - cost
            gv = 4 * b * e[:, cols] - 2
            both = gk[:, :, None] + gv - 4 * a * b * coupling
            valid = ((gk < -EPS) & ((k + a).abs() <= 32767))[:, :, None]
            valid = valid & (gv < -EPS) & ((v[:, cols] + b).abs() <= 32767) & (both > EPS)
            scores.append(both.masked_fill(~valid, 0).flatten(1))
        # Ties prefer -1, then lower K index, then shortlist order.
        gain, index = torch.cat(scores, 1).max(1)
        rows = (gain > 0).nonzero().flatten()
        if not len(rows):
            continue
        choice = index[rows]
        a = 2 * (choice // cols.numel()) - 1
        i = (choice % cols.numel()) // cols.size(1)
        j = cols[i, choice % cols.size(1)]
        b = -a * c[i, j].sign()

        # Recompute all four row losses from the integer codes, without the gain formula.
        t = torch.arange(len(rows), device=x.device)
        new_k, new_v = k[rows], v[rows]
        new_k[t, i] += a
        new_v[t, j] += b
        rk = x[part][rows].double() / scale - new_k
        shifted = (target[rows] - (new_k * scale) @ c) / s
        ev, ek, ep = shifted - new_v, shifted - v[rows], residual[rows] - new_v

        def loss(u, z):
            return u.square().sum(1) + 2 * z.square().sum(1)

        old = loss(r[rows], e[rows])
        singles = old - loss(rk, ek), old - loss(r[rows], ep)
        joint = old - loss(rk, ev)
        keep = (singles[0] < -EPS) & (singles[1] < -EPS) & (joint > EPS)
        rows = rows[keep]
        q[part][rows, i[keep]] += a[keep].to(q)
        p[part][rows, j[keep]] += b[keep].to(p)
        moves.append(torch.stack((*singles, joint, a, b), dim=1)[keep])
    return torch.cat(moves) if moves else c.new_empty((0, 5))


def _changes(q0, p0, q, p):
    dk, dv = (q - q0).view(-1, 2, 1024), (p - p0).view(-1, 2, 512)
    nk, nv = dk.abs().sum(2), dv.abs().sum(2)
    singles = int(((nk > 0) ^ (nv > 0)).sum())
    assert not singles and torch.equal(nk, nv) and (nk <= 1).all()
    return int(nk.sum()), singles


def refine(codes, weights, d, s, keys, values, paid, reserve, stats):
    start = time.monotonic()
    m = len(codes[0][0])
    buf = io.BytesIO()
    torch.save((values, (s, weights.cpu(), keys, d)), buf)
    q0 = entropy.decode(keys, 1., m)
    p0 = entropy.decode(values, 1., m, width=1024)
    q, p = q0.clone(), p0.clone()
    reports = []
    for block, (x, y, cross) in enumerate(codes):
        if cross is None:
            continue
        k = slice(1024 * block, 1024 * (block + 1))
        v = slice(512 * block, 512 * (block + 1))
        reports.append(_moves(x, y, cross, weights[k], d, s, q[:, k], p[:, v]))
    moves = torch.cat(reports) if reports else q.new_empty((0, 5))
    count = len(moves)
    changed, singles = _changes(q0, p0, q, p)
    assert changed == count and torch.isfinite(moves).all()
    trial_k = entropy.pack_swaps(q, keys) if count else keys
    trial_v = entropy.pack_swaps(p, values) if count else values
    sizes = entropy.size(trial_k), entropy.size(trial_v)
    use = count > 0 and sizes[0] <= paid and sizes[1] <= reserve
    if use:
        assert torch.equal(entropy.decode(trial_k, 1., m), q)
        assert torch.equal(entropy.decode(trial_v, 1., m, width=1024), p)
    stats.update(pair_original=hashlib.sha256(buf.getbuffer()).hexdigest(),
                 pair_before=[entropy.size(keys), entropy.size(values)], pair_limits=[paid, reserve],
                 pair_trial=list(sizes), pair_proposed=count, pair_used=count if use else 0,
                 pair_gains=moves[:, :3].sum(0).tolist(), pair_positive=(moves[:, 3:] > 0).sum(0).tolist(),
                 pair_singles=singles, pair_readback=True, pair_seconds=time.monotonic() - start)
    return (trial_k, trial_v, q, p) if use else (keys, values, q0, p0)


def verify(old, new, m, stats):
    arrays = []
    for data in (old, new):
        values, (s, w, keys, d) = data[3:]
        assert (s, d) == (old[4][0], old[4][3]) and torch.equal(w, old[4][1])
        for stream, ref in ((keys, old[4][2]), (values, old[3])):
            assert stream.keys() == ref.keys()
            if "bands" in ref:
                assert torch.equal(stream["bands"], ref["bands"])
        arrays.extend((entropy.decode(keys, 1., m), entropy.decode(values, 1., m, width=1024)))
    assert _changes(*arrays) == (stats["pair_used"], 0)


def check():
    # Direct enumeration includes no move and excludes either beneficial single step.
    cases = [
        (.4, [-.48], [.25], 0, 0), (-.4, [.48], [.25], 2, -1),
        (.4, [.48], [-.25], -2, 1), (.4, [-.48], [0.], 0, 0),
        (.4, [-.52], [.25], 0, 0), (.9, [-.48], [.25], 0, 0),
        (.4, [-.48], [.25], 32767, 0), (.4, [-.48], [.25], 0, -32767),
        (.4, [.5, -.4], [.6, .5], 0, 0),
        (.4, [-.48, -.48], [.1, .1], 0, 0),
    ]
    for r, e, c, q0, p0 in cases:
        def loss(a, j, b):
            return (r - a)**2 + 2 * sum((v - a * t - b * (j == h))**2 for h, (v, t) in enumerate(zip(e, c)))

        old = loss(0, 0, 0)
        best, expected = 0., (0, 0, 0)
        for a in (-1, 1):
            for j in range(len(c)):
                for b in (-1, 1):
                    if max(abs(q0 + a), abs(p0 + b)) > 32767:
                        continue
                    if min(loss(a, j, 0), loss(0, j, b)) <= old + EPS:
                        continue
                    gain = old - loss(a, j, b)
                    if gain > max(EPS, best):
                        best, expected = gain, (a, j, b)
        x = torch.tensor([[q0 + r]], device="cuda", dtype=torch.float64)
        y = x.new_tensor([[p0 + v + q0 * t for v, t in zip(e, c)]])
        q, p = torch.full_like(x, q0), torch.full_like(y, p0)
        moves = _moves(x, y, x.new_tensor([c]), x.new_ones(1), 1., 1., q, p)
        a, j, b = expected
        assert q.item() == q0 + a and p.tolist() == [[p0 + b * (j == h) for h in range(len(c))]]
        assert abs(float(moves[:, 2].sum()) - best) < 1e-8

    x = torch.zeros(17, 1024, device="cuda")
    y = torch.zeros(17, 512, device="cuda")
    cross = x.new_zeros(1024, 512)
    cross[:2, 0] = .25
    x[:, :2], y[:, 0] = .4, -.48
    w = x.new_ones(2048).half()
    keys = entropy.pack_swaps(x.new_zeros(17, 2048), {})
    values = entropy.pack_swaps(x.new_zeros(17, 1024), {"bands": entropy._bands(y)[1]})
    for ck, cv, c in ((10**6, 10**6, cross), (0, 10**6, cross), (10**6, 0, cross), (10**6, 10**6, None)):
        stats = {}
        k, v, _, _ = refine([(x, y, c), (x, y, None)], w, 1., 1., keys, values, ck, cv, stats)
        assert stats["pair_proposed"] == (0 if c is None else 17)
        if ck and cv and c is not None:
            assert stats["pair_used"] == 17 and abs(stats["pair_gains"][2] - 17 * .115) < 1e-5
            assert (entropy.decode(k, 1., 17)[:, 0] == 1).all()
            assert (entropy.decode(v, 1., 17, width=1024)[:, 0] == -1).all()
        else:
            assert not stats["pair_used"] and k is keys and v is values
