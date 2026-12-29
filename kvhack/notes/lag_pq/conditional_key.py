"""Condition odd K symbols on the transmitted even symbols within each layer block."""
import hashlib
import io
import time

import torch

from notes.lag_pq import entropy, rates


def _round(x, q, step, h):
    x = x.double()
    e = x - step * q.double()
    bb = h[1::2, 1::2]
    system = bb.clone()
    system.diagonal().add_((bb.diagonal().mean() * 1e-4).clamp_min(1e-12))
    transfer = torch.cholesky_solve(h[1::2, ::2], torch.linalg.cholesky(system)).T
    shift = e[:, ::2] @ transfer
    old = q[:, 1::2]
    new = torch.where(shift == 0, old, ((x[:, 1::2] + shift) / step).round())
    # Rounding coordinates independently can lose against the dense, unridged Gram.
    u = step * (new - old)
    grad = e @ h
    gain = (u * (2 * grad[:, 1::2] - u @ bb)).sum(1)
    if not torch.isfinite(gain).all():
        raise ValueError("nonfinite conditional key gain")
    proposed = (new != old).any(1)
    keep = (gain > 0) & (new.abs() <= 32767).all(1)
    old.copy_(torch.where(keep[:, None], new, old))
    return torch.stack((proposed.sum(), keep.sum(), (u[keep] != 0).sum(),
                        (e * grad).sum(), gain[keep].sum()))


def _pack(q, packet, paid, stats):
    trial = entropy.pack_swaps(q, packet) if stats["cond_passed"] else packet
    size = entropy.size(trial)
    use = size <= paid
    selected = trial if use else packet
    received = entropy.decode(selected, 1., len(q))
    if use:
        assert torch.equal(received, q)
    stats.update(cond_base=entropy.size(packet), cond_limit=paid, cond_trial=size,
                 cond_used=stats["cond_passed"] if use else 0)
    return selected, received


def refine(target, weights, blocks, queries, packet, step, paid, stats):
    start = time.monotonic()
    buf = io.BytesIO()
    torch.save((weights.cpu(), packet, step), buf)
    q = (target / step).round()
    assert torch.equal(q, entropy.decode(packet, 1., len(q)))
    totals = target.new_zeros(5, dtype=torch.float64)
    for i, (_, scale, basis, *_) in enumerate(blocks):
        cols = slice(i * 1024, (i + 1) * 1024)
        u = (basis * rates._energy(queries, i, scale).sqrt() / weights[cols, None].float()).double()
        totals += _round(target[:, cols], q[:, cols], step, u @ u.T)
    proposed, kept, passed, before, gain = totals.tolist()
    stats.update(cond_original=hashlib.sha256(buf.getbuffer()).hexdigest(),
                 cond_rows=int(proposed), cond_kept=int(kept), cond_passed=int(passed),
                 cond_before=before, cond_gain=gain)
    selected, received = _pack(q, packet, paid, stats)
    original = (target / step).round()
    assert torch.equal(received[:, ::2], original[:, ::2])
    assert int((received != original).sum()) == stats["cond_used"]
    stats["cond_seconds"] = time.monotonic() - start
    return selected, received * step


def check():
    x = torch.tensor([[.4, .4], [-.4, -.4], [0., .49], [.4, 32767.4]], device="cuda", dtype=torch.float64)
    for c in (0., .5, -.5):
        u = x.new_tensor([[1., c], [0., 1.]])
        target = x.clone()
        if c < 0:
            target[:, 0].neg_()
        q = target.round()
        old = (target - q) @ u
        stats = _round(target, q, 1., u @ u.T)
        expected = [1., -1., 0., 32767.] if c else [0., 0., 0., 32767.]
        assert q[:, 1].tolist() == expected
        gain = old.square().sum() - ((target - q) @ u).square().sum()
        torch.testing.assert_close(stats[-1], gain)
    u = x.new_tensor([[.25], [1.], [0.], [1.]])
    dense = x.new_tensor([[.4, .48, 0., -.49]])
    q = dense.round()
    assert _round(dense, q, 1., u @ u.T)[:3].tolist() == [1, 0, 0]
    assert not q.any()
    assert not _round(dense, q, 1., u.new_zeros(4, 4)).any()
    q = torch.zeros(17, 2048, device="cuda")
    packet = entropy.pack_swaps(q, {"bands": entropy._bands(q)[1]})
    q[0, 1] = 1
    for paid in (0, 10**6):
        stats = {"cond_passed": 1}
        selected, result = _pack(q, packet, paid, stats)
        assert (selected is packet) == (paid == 0)
        assert stats["cond_used"] == int(paid > 0)
        assert torch.equal(result, q if paid else torch.zeros_like(q))
