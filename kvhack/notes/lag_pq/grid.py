import math

import torch

from notes.lag_pq import entropy, lift


HEADER = 1536


def decode(packet, delta, m):
    if not isinstance(delta, tuple):
        if not isinstance(delta, float) or "plane" in packet:
            raise ValueError("invalid plain grid step")
        return entropy.decode(packet, delta, m)
    if (len(delta) != 3 or not isinstance(delta[0], float) or not 0 < delta[0] < math.inf
            or "plane" in packet or "bands" not in packet):
        raise ValueError("invalid conditional grid")
    step, index, slope = delta
    restored = entropy.decode(packet, step, m)
    lower, upper = restored.chunk(2, 1)
    offset = lift.predict(lower, index, slope).clamp(-step / 2, step / 2)
    if not torch.equal(offset.any(0).cpu(), slope != 0):
        raise ValueError("ineffective grid offset")
    upper.add_(offset)
    if not torch.isfinite(upper).all():
        raise ValueError("nonfinite grid reconstruction")
    return restored


def _recode(y, q, step, offset):
    # Keep integer zeros and break ties in favor of the original symbol.
    smaller = q - q.sign()
    same = q.float() * step + offset
    trial = smaller.float() * step + offset
    shrink = (y - trial).abs() < (y - same).abs()
    return torch.where(shrink, smaller, q), torch.where(shrink, trial, same)


def repack(target, packet, step, restored, stats):
    lower, old = restored.chunk(2, 1)
    y = target[:, 1024:]
    error = y.double() - old.double()
    index, slope = lift.select(lower.double(), error)
    offset = (lower.index_select(1, index) * slope.float()).clamp(-step / 2, step / 2)
    symbols = entropy._symbols(target, step, False)
    q = symbols[:, 1024:]
    residual, new = _recode(y, q, step, offset)
    before = error.square().sum(0)
    after = (y.double() - new.double()).square().sum(0)
    keep = (after < before) & (slope != 0)
    changed = int(((residual != q) & keep).sum())
    paid = entropy.size(packet)
    stats.update(grid_plain=paid, grid_trial=0, grid_proposed=changed, grid_changes=0, grid_axes=0,
                 grid_bytes=0, grid_before=float(before.sum()), grid_after=float(before.sum()),
                 grid_parallel=0., grid_orthogonal=0., grid_filled=0, grid_nonzero_axes=0,
                 grid_gain_sum=0., grid_centroid_sum=0.)
    if changed:
        q.copy_(torch.where(keep, residual, q))
        trial = entropy.pack_swaps(symbols, {"bands": entropy._bands(target)[1]})
        stats["grid_trial"] = entropy.size(trial) + lift.TABLE
        if stats["grid_trial"] + HEADER <= paid:
            table = index.masked_fill(~keep, 0).short().cpu(), slope.masked_fill(~keep, 0).cpu()
            delta = step, *table
            received = decode(trial, delta, len(y))
            upper = received[:, 1024:]
            assert torch.equal(lower, received[:, :1024])
            assert torch.equal(upper, torch.where(keep, new, old))
            # Separate scalar shrinkage from changes a gain on the old axis cannot express.
            update = upper.double() - old.double()
            norm = old.double().square().sum(0)
            live = norm > 0
            dot = (old * update).sum(0)[live]
            parallel = (dot.square() / norm[live]).sum()
            stats.update(grid_changes=changed, grid_axes=int(keep.sum()), grid_bytes=lift.TABLE,
                         grid_after=float(torch.where(keep, after, before).sum()),
                         grid_parallel=float(parallel), grid_orthogonal=float((update.square().sum() - parallel).clamp_min(0)),
                         grid_filled=int(((old == 0) & (upper != 0)).sum()), grid_nonzero_axes=int(live.sum()),
                         grid_gain_sum=float((1 + dot / norm[live]).sum()),
                         grid_centroid_sum=float(((y.double() * old).sum(0)[live] / norm[live]).sum()))
            return trial, delta, received
    return entropy.repack(target, packet, step), step, restored


def check():
    y = torch.tensor([.49, 1.5, -1.5, .51, -.51], device="cuda")
    offset = y.new_tensor([-.1, 0, 0, .125, -.125])
    q, values = _recode(y, y.round().int(), 1., offset)
    assert q.tolist() == [0, 2, -2, 0, 0] and torch.equal(values, q + offset)
    x = y.new_zeros(513, 2048)
    x[:, 3] = x[:, 7] = 1
    x[:, 1024:] = y.new_tensor([.4, .4, .51]).repeat(171)[:, None]
    x[:, 1536:].neg_()
    plain = entropy.pack_swaps(x.round(), {})
    stats = {}
    trial, delta, got = repack(x, plain, 1., x.round(), stats)
    assert stats["grid_changes"] == 171 * 1024 and stats["grid_after"] < stats["grid_before"]
    step, idx, slope = delta
    assert (idx == 3).all() and idx.nbytes + slope.nbytes == lift.TABLE
    assert torch.equal(got[:, 1024:], slope.cuda().float().expand(len(x), -1))
    assert torch.equal(decode(trial, delta, len(x)), got)
    for bad in ((1.,), (0., idx, slope), (1., idx.int(), slope), (1., idx[:-1], slope),
                (1., idx + 1024, slope), (1., -idx, slope), (1., idx, slope.float()),
                (1., idx, slope[:-1]), (1., idx, slope * float("inf")), (1., idx, slope * 0),
                (1., idx, slope.clone().index_fill_(0, torch.tensor([3]), 0)), (1., idx + 1, slope)):
        try:
            decode(trial, bad, len(x))
        except ValueError:
            continue
        raise AssertionError("accepted corrupt grid")
    for target in (x[:3], torch.zeros_like(x[:3])):
        base = entropy.pack_swaps(target.round(), {})
        packed, d, same = repack(target, base, 1., target.round(), stats)
        assert not stats["grid_changes"] and d == 1. and torch.equal(decode(packed, d, len(target)), same)
        assert bool(stats["grid_proposed"]) == bool(target.any())
    _, overflow = lift.select(torch.ones(3, 1, dtype=torch.float64, device="cuda"), x[:3, 3:4].double() * 70000)
    assert not overflow.any()
