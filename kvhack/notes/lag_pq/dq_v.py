import itertools
import math

import torch

from notes.lag_pq import entropy, response, v_factor


def _path(x, q):
    # A singleton starts on the scalar grid and cannot influence another value.
    groups = q.reshape(-1, 8)
    active = (groups != 0).sum(1) > 1
    values = x.reshape(-1, 8)[active].double().abs()
    signs = groups[active].sign()
    state = torch.arange(2, device=x.device)
    parity = state[:, None] ^ state[None, :]
    cost = values.new_zeros((len(values), 2))
    cost[:, 1] = torch.inf
    history = []
    for value, sign in zip(values.T, signs.T, strict=True):
        # Rows are predecessors, columns are destinations. Each edge fixes parity.
        target = value[:, None, None] + state[:, None] * .5
        k = ((target - parity) / 2).round() * 2 + parity
        k = k.maximum(2 - parity).minimum(32766 + parity)
        live = sign[:, None, None] != 0
        edge = torch.where(live, (target - k).square(), torch.zeros_like(k))
        edge.masked_fill_(~live & parity.bool(), torch.inf)
        cost, prev = (cost[:, :, None] + edge).min(1)
        history.append((prev, k.gather(1, prev[:, None]).squeeze(1)))
    dest = cost.argmin(1, keepdim=True)
    result = groups.clone()
    path = []
    for prev, k in reversed(history):
        path.append(k.gather(1, dest))
        dest = prev.gather(1, dest)
    result[active] = torch.cat(path[::-1], 1).to(q) * signs
    return result.view_as(q)


def _states(q):
    k = q.abs().int().reshape(-1, 8)
    return ((k.cumsum(1, dtype=torch.int32) - k) & 1).view_as(q)


def _restore(q, step):
    return (q - q.sign() * _states(q) * .5) * step


def decode(packet, spec, rows):
    if (not isinstance(spec, tuple) or len(spec) != 2 or spec[1] != "dq8"
            or not isinstance(spec[0], float) or not 0 < spec[0] < math.inf or "plane" in packet):
        raise ValueError("invalid dependent V stream")
    q = entropy.decode(packet, 1., rows, width=1024)
    v = _restore(q, spec[0])
    if q.abs().amax() > 32767 or not torch.isfinite(v).all():
        raise ValueError("invalid dependent V levels")
    return v


def select(x, data, groups, header, reserve, limit, stats):
    packet, (step, weights, keys, delta) = data
    rows = len(x)
    old = entropy.decode(packet, 1., rows, width=1024)
    scaled = x / step
    assert torch.equal(old, scaled.round())
    q = torch.cat([_path(a, b) for a, b in zip(scaled.split(1024), old.split(1024), strict=True)])
    assert torch.equal(q.sign(), old.sign())
    trial = entropy.pack_swaps(q, packet)
    spec = step, "dq8"
    assert torch.equal(q, entropy.decode(trial, 1., rows, width=1024))
    received = decode(trial, spec, rows)
    assert torch.equal(received, _restore(q, step))
    candidate = trial, (spec, weights, keys, delta)
    total = v_factor.reserved_size(header, candidate, groups, rows)
    wire = response._size((trial, spec))
    before, shifted, after = [float((x.double() - v).square().sum())
                              for v in (old * step, _restore(old, step), received)]
    states = _states(q)
    target = scaled.abs().double() + states * .5
    nearest = target.round().clamp(1, 32767)
    costly = (q != 0) & ((q.abs() - target).abs() > (nearest - target).abs())
    changed = int((q != old).sum())
    decoded = int((received != old * step).sum())
    used = bool(changed and decoded and after < min(before, shifted) and wire <= reserve and total <= limit)
    stats.update(dq_used=used, dq_changed=changed, dq_decoded=decoded, dq_lookahead=int(costly.sum()),
                 dq_shifted=int(((q != 0) & (states != 0)).sum()), dq_before=before,
                 dq_fixed=shifted, dq_after=after, dq_base=entropy.size(packet), dq_trial=entropy.size(trial),
                 dq_wire=wire, dq_reserved=total)
    if used:
        stats.update(v_paid=entropy.size(trial), v_error_after=float((x - received).square().mean()))
        return candidate
    return data


def verify(base, new, rows, stats):
    if not stats["dq_used"]:
        torch.testing.assert_close(base, new, atol=0, rtol=0)
        return
    step, spec = base[4][0], new[4][0]
    assert spec == (step, "dq8")
    a, b = base[3], new[3]
    assert ("bands" in a) == ("bands" in b)
    if "bands" in a:
        assert torch.equal(a["bands"], b["bands"])
    old, q = (entropy.decode(p, 1., rows, width=1024) for p in (a, b))
    assert torch.equal(old.sign(), q.sign()) and int((old != q).sum()) == stats["dq_changed"]
    state = torch.zeros_like(q[:, ::8])
    levels = []
    for i in range(8):
        value = q[:, i::8]
        levels.append((value - value.sign() * state * .5) * step)
        state = (state + value.abs()) % 2
    v = torch.stack(levels, -1).reshape_as(q)
    assert torch.equal(v, decode(b, spec, rows))
    assert int((old * step != v).sum()) == stats["dq_decoded"]


def check():
    x = torch.tensor([[1., 0., -.55], [1.45, 1., 0.], [1., 1., 0.], [2.4, -1.3, 2.1],
                      [0., 0., 0.], [-1.45, -1., 0.], [1., 1.5, 1.]], device="cuda")
    x = torch.cat((x, x.new_zeros((len(x), 5))), 1)
    q = _path(x, x.round())
    assert q[1, :2].tolist() == [2., 1.] and torch.equal(q[1], -q[5])
    assert _restore(q, 1.)[0, 2] == -.5
    assert (_restore(q[2], 1.) - x[2]).square().sum() == .25
    assert torch.equal(_path(x[4:], x[4:].round())[:1], q[4:5])
    for row, chosen in zip(x.tolist(), q.tolist(), strict=True):
        def loss(path):
            state, error = 0, 0.
            for v, k in zip(row, path, strict=True):
                if k:
                    error += (abs(v) - (abs(k) - state / 2)) ** 2
                    state ^= int(abs(k)) & 1
            return error

        options = [range(1, 5) if v else [0] for v in row]
        assert math.isclose(loss(chosen), min(map(loss, itertools.product(*options))), abs_tol=1e-12)
    edge = x.new_tensor([[32767., -32767., 0., 0., 0., 0., 0., 1.]])
    assert _path(edge, edge).abs().max() == 32767
    stream = torch.cat((edge, x[:1]), 1).repeat(5, 64)
    assert not _states(stream)[:, ::8].any()
    assert torch.equal(_path(stream * 0, stream * 0), stream * 0)
    for layout in ({}, {"bands": entropy._bands(stream)[1]}):
        packet = entropy.pack_swaps(stream.round(), layout)
        assert torch.equal(decode(packet, (1., "dq8"), 5), _restore(stream.round(), 1.))
        for bad in ((1., "dq7"), (0., "dq8"), (math.inf, "dq8"), (1.,)):
            try:
                decode(packet, bad, 5)
            except ValueError:
                continue
            raise AssertionError("accepted invalid dependent V step")
