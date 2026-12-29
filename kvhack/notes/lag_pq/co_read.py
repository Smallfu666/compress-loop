import torch

from notes.lag_pq import entropy, response, support, v_factor
from solutions.latent_residual import _rotate


def _reads(k, q):
    n = k.size(2)
    if n <= 65:
        return k.new_zeros((2, 8, n - 1), dtype=torch.float32)
    p = support._logits(k, q[:, :, -64:], 64).softmax(-1).view(8, 4, 64, n)
    rows = []
    for half in p.split(32, 2):
        a = half.flatten(1, 2)
        idx = a[:, :, 1:-64].square().sum(-1).argmax(1)
        rows.append(a[torch.arange(8, device=k.device), idx, 1:])
    rows[0][:, -64:] = 0
    return torch.stack(rows)


def _read(r, f, basis):
    return ((f.T @ r)[:, None] @ basis).squeeze(1)


def _moves(r, q, f, basis):
    energy = basis.square().sum(2)
    trace = f.square().sum(0).clamp_min(1e-4) @ energy.sum(1)
    scale = r.numel() / trace.clamp_min(1e-20)
    output = _read(r, f, basis)
    adjoint = (output[:, None] @ basis.mT).squeeze(1)
    grad = r + f @ (scale * adjoint)
    diagonal = 1 + f.square() @ (scale * energy)
    sign = r.sign()
    gain = 2 * sign * grad - diagonal
    gain.masked_fill_((r.abs() < .375) | ((q + sign).abs() > 32767), -torch.inf)
    best, row = gain.max(0, keepdim=True)
    change = torch.zeros_like(q).scatter_(0, row, sign.gather(0, row) * (best > 0))
    return change, scale


def _loss(r, f, held, basis, scale):
    point = r.square().sum()
    fit = _read(r, f, basis).square().sum()
    test = _read(r, held, basis).square().sum()
    return torch.stack((point, fit, test, point + scale * fit))


def select(x, data, groups, header, reserve, limit, stats, kv, queries, blocks, plan):
    packet, extra = data
    step = extra[0]
    scaled = x / step
    old = scaled.round()
    q = old.clone()
    reads = torch.cat([_reads(k, a) for (k, _), a in zip(kv, queries, strict=True)], 1)
    f = reads.flatten(0, 1).T.contiguous()
    _rotate(f, plan)
    fit, held = f.chunk(2, 1)
    metrics = []
    for i, block in enumerate(blocks):
        head = slice(i * 144, (i + 1) * 144)
        col = slice(i * 512, (i + 1) * 512)
        sigma, basis = block[4:6]
        synth = (basis * sigma.flatten()).view(512, 144, 128).transpose(0, 1).double()
        train, test = fit[:, head].double(), held[:, head].double()
        r = (scaled[:, col] - old[:, col]).double()
        move, scale = _moves(r, old[:, col].double(), train, synth)
        q[:, col] += move.float()
        metrics.append((col, train, test, synth, scale))
    trial = entropy.pack_swaps(q, packet)
    received = entropy.decode(trial, 1., len(x), width=1024)
    assert torch.equal(q, received)
    losses = torch.stack([sum(_loss((scaled[:, col] - codes[:, col]).double(), *args)
                              for col, *args in metrics) for codes in (old, received)])
    if not torch.isfinite(losses).all():
        raise ValueError("nonfinite co-read loss")
    (point, fit0, held0, before), (cost, fit1, held1, after) = losses.tolist()
    candidate = trial, extra
    total = v_factor.reserved_size(header, candidate, groups, len(x))
    wire = response._size((trial, step))
    changed = int((received != old).sum())
    used = bool(changed and after < before and wire <= reserve and total <= limit)
    stats.update(cr_used=used, cr_changed=changed, cr_on=int(((old == 0) & (q != 0)).sum()),
                 cr_off=int(((old != 0) & (q == 0)).sum()), cr_point=point, cr_cost=cost,
                 cr_fit0=fit0, cr_fit1=fit1, cr_held0=held0, cr_held1=held1, cr_before=before,
                 cr_after=after, cr_base=entropy.size(packet), cr_trial=entropy.size(trial),
                 cr_wire=wire, cr_reserved=total)
    if used:
        stats.update(v_paid=entropy.size(trial), v_error_after=float((x - received * step).square().mean()))
        return candidate
    return data


def verify(base, new, rows, stats):
    if not stats["cr_used"]:
        torch.testing.assert_close(base, new, atol=0, rtol=0)
        return
    assert base[4][0] == new[4][0] and ("bands" in base[3]) == ("bands" in new[3])
    if "bands" in base[3]:
        assert torch.equal(base[3]["bands"], new[3]["bands"])
    old, q = (entropy.decode(p[3], 1., rows, width=1024) for p in (base, new))
    assert (q - old).abs().sum(0).max() == 1
    assert int((old != q).sum()) == stats["cr_changed"]
    assert int(((old == 0) & (q != 0)).sum()) == stats["cr_on"]
    assert int(((old != 0) & (q == 0)).sum()) == stats["cr_off"]


def check():
    r = torch.tensor([[.48, -.30], [.12, -.30]], device="cuda", dtype=torch.float64)
    f = r.new_full((2, 1), .5)
    basis = r.new_ones((1, 2, 1))
    q = torch.zeros_like(r)
    assert not _moves(r, q, f, basis)[0].any()
    assert not _moves(r, q, f * 0, basis)[0].any()
    for sign in (1, -1):
        z = sign * r[:, :1]
        move, scale = _moves(z, q[:, :1], f, basis[:, :1])
        choices = [z * 0, *torch.eye(2, device=z.device, dtype=z.dtype).split(1, 1)]
        losses = [_loss(z - sign * d, f, f, basis[:, :1], scale)[-1] for d in choices]
        assert torch.equal(move, sign * choices[1]) and losses[1] < min(losses[0], losses[2])
    z = r.new_full((2, 1), .48)
    move, scale = _moves(z, q[:, :1], f, basis[:, :1])
    assert move.sum() == 1
    assert _loss(z - 1, f, f, basis[:, :1], scale)[-1] > _loss(z, f, f, basis[:, :1], scale)[-1]
    k = torch.zeros(1, 8, 67, 128, device="cuda")
    a, b = _reads(k, k.new_zeros(1, 32, 64, 128))
    torch.testing.assert_close(a[:, :2], a.new_full((8, 2), .25))
    assert not a[:, 2:].any() and not b[:, 35:].any()
    torch.testing.assert_close(b.sum(1), b.new_full((8,), 35 / 36))
