"""Select symmetric V gains once from the first prefix-copy backward pass."""

import hashlib
import io

import torch

from notes.lag_pq import channel, response


KINDS = channel.PROFILES["copy_both"]
SHAPE = (36, 8, 9)


def _pairs(device):
    columns = torch.arange(128, device=device)
    other = torch.arange(1, 128, device=device)[:, None] ^ columns
    i = torch.where(columns < other, columns, 128).sort(-1).values[:, :64]
    return i, other.gather(1, i)


def _bytes(x, shape):
    if (not isinstance(x, torch.Tensor) or x.device.type != "cpu" or x.dtype != torch.uint8
            or x.layout != torch.strided or x.shape != shape or not x.is_contiguous()
            or x.storage_offset() or x.untyped_storage().nbytes() != x.numel()):
        raise ValueError("invalid paired calibration storage")


def unpack(wire, device):
    _bytes(wire, SHAPE)
    m = wire[..., 0].long()
    bits = ((wire[..., 1:, None] >> torch.arange(8)) & 1).flatten(-2).bool()
    if (m > 127).any() or not bits.any() or not torch.equal(m != 0, bits.any(-1)):
        raise ValueError("invalid paired calibration mask")
    left, right = _pairs("cpu")
    i, j = left[m - 1], right[m - 1]
    partner = torch.arange(128).expand(*m.shape, 128).clone()
    partner.scatter_(-1, i, torch.where(bits, j, i))
    partner.scatter_(-1, j, torch.where(bits, i, j))
    return partner.to(device)


def _grid(e, h):
    z = (-e / torch.where(h > 0, h, 1.) / channel.STEP).round().clamp(-7, 7) * channel.STEP
    return torch.where(h > 0, -z * (2 * e + z * h), 0.)


def _screen(m, e, gram, d, pairs, step):
    i, j = pairs
    a, b = d[:, i], d[:, j]
    h = gram.diagonal(dim1=-2, dim2=-1)
    r = e.diagonal(dim1=-2, dim2=-1)
    cross = m[:, i, j] + m[:, j, i]
    err = e[:, i, j] + e[:, j, i]
    surplus = step * (cross.abs() - a.abs() - b.abs())
    agree = (surplus > 0) & (err.abs() > r[:, i].abs() + r[:, j].abs()) & (cross * err > 0)
    energy = h[:, i] + h[:, j]
    gain = step * (2 * cross.sign() * err - step * energy)
    native = step * d.sign() * (2 * r - step * d.sign() * h)
    finite = agree & (gain > (native[:, i] + native[:, j]).clamp_min(0))
    t = r[:, i] + r[:, j]
    hp, hm = energy * .5 + gram[:, i, j], energy * .5 - gram[:, i, j]
    best = _grid(r, h)
    advantage = (_grid((t + err) * .5, hp.clamp_min(0)) + _grid((t - err) * .5, hm.clamp_min(0))
                 - (best[:, i] + best[:, j]))
    valid = ((hp >= -1e-12 * energy) & (hm >= -1e-12 * energy)
             & torch.isfinite(gain) & torch.isfinite(advantage) & torch.isfinite(surplus))
    return finite & (advantage > 0), surplus, gain, advantage, finite, valid


def _choose(x, y, g, d, pairs, step):
    m = y.mT @ g
    e = y.mT @ (y - x)
    gram = y.mT @ y
    diag_error = (m.diagonal(dim1=-2, dim2=-1) - d).abs()
    # Autograd reduces the native diagonal in FP32, while these products use FP64.
    close = diag_error <= 5e-6 * (y * g).abs().sum(1) + 1e-12
    ok, surplus, gain, advantage, finite, valid = _screen(m, e, gram, d, pairs, step)
    winner = torch.where(ok, surplus, 0.).sum(-1).argmax(-1)
    head = torch.arange(len(y), device=y.device)
    i, j = (p[winner] for p in pairs)
    cross = m[head[:, None], i, j] + m[head[:, None], j, i]
    diag = m.diagonal(dim1=-2, dim2=-1)
    a, b = d.gather(1, i), d.gather(1, j)
    trace = diag.gather(1, i) + diag.gather(1, j)
    s = step * cross.sign()[:, None].float()
    u, v = (y.gather(2, k[:, None].expand(-1, y.size(1), -1)).float() for k in (i, j))
    left, right = (x.gather(2, k[:, None].expand(-1, x.size(1), -1)) for k in (i, j))

    def loss(l, r):
        return ((l.bfloat16().double() - left).square() + (r.bfloat16().double() - right).square()).sum(1)

    base = loss(u, v)
    mixed = loss(u - s * v, v - s * u)
    native = loss(u * (1 - step * a.sign()[:, None].float()), v * (1 - step * b.sign()[:, None].float()))
    chosen = ok[head, winner]
    keep = chosen & (mixed < base) & (mixed < native)
    update = d.clone()
    update.scatter_(1, i, torch.where(keep, (trace + cross) * .5, a))
    update.scatter_(1, j, torch.where(keep, (trace - cross) * .5, b))
    mask = (winner + 1) * keep.any(-1)
    bits = (keep.view(-1, 8, 8).long() << torch.arange(8, device=y.device)).sum(-1)
    wire = torch.cat((mask[:, None], bits), 1).byte()
    checks = (valid.all() & close.all() & torch.isfinite(base + mixed + native).all())
    metrics = torch.stack([checks, finite.sum(), ok.sum(), chosen.sum(), keep.sum(), (mask != 0).sum(),
                           (keep * surplus[head, winner]).sum(), (keep * gain[head, winner]).sum(),
                           (keep * advantage[head, winner]).sum(), (keep * (base - mixed)).sum(),
                           (keep * (native - mixed)).sum(), diag_error.max()])
    return wire, update, metrics


def prepare(body, limit, stats):
    grid = torch.zeros(36, 2, 8, 64, dtype=torch.uint8)
    reserve = response._size((body, grid, torch.zeros(SHAPE, dtype=torch.uint8)))
    stats.update(reserve=reserve, enabled=0, sent_pairs=0, effective=0, changed_v=0, extra_bytes=0,
                 final_gain=0., masks=0)
    return reserve <= limit


class Fit:
    def __init__(self, kv):
        self.kv = kv
        self.partner = None
        self.wire = None

    @torch.no_grad()
    def choose(self, decoded, grads, grad, step, stats):
        pairs = _pairs(grad.device)
        wires, rows = [], []
        for layer, ((_, x), (_, y), g) in enumerate(zip(self.kv, decoded, grads, strict=True)):
            assert y.dtype == x.dtype == torch.bfloat16 and g.shape == y[:, :, :-64].shape
            wire, update, row = _choose(x[0, :, 1:-64].double(), y[0, :, 1:-64].double(),
                                        g[0, :, 1:].double(), grad[layer, 1].double(), pairs, step)
            grad[layer, 1].copy_(update)
            wires.append(wire)
            rows.append(row)
        totals = torch.stack(rows)
        valid, finite, grid, chosen, enabled, masks, copy, gain, advantage, actual, vs_native, _ = totals.sum(0).tolist()
        if valid != len(decoded):
            raise ValueError("invalid paired moment or native gradient")
        stats.update(finite_pairs=int(finite), grid_pairs=int(grid), chosen_pairs=int(chosen), enabled=int(enabled),
                     masks=int(masks), copy_surplus=copy, quadratic_gain=gain, grid_advantage=advantage,
                     bf16_gain=actual, bf16_vs_native=vs_native, diag_error=float(totals[:, -1].max()))
        if enabled:
            self.wire = torch.stack(wires).cpu()
            self.partner = unpack(self.wire, grad.device)

    def packet(self, inner, decoded, limit, stats):
        if self.partner is None or inner[1] is None:
            return inner
        packet = (*inner, self.wire)
        buf = io.BytesIO()
        torch.save(packet, buf)
        assert buf.tell() == stats["reserve"] <= limit
        changed, effective, gain = measure(decoded, inner[1], self.partner, self.kv)

        stats.update(sent_pairs=stats["enabled"], effective=effective, changed_v=changed, final_gain=gain,
                     extra_bytes=buf.tell() - stats["inner_bytes"], mask_sha256=hashlib.sha256(
                         self.wire.numpy().tobytes()).hexdigest(),
                     mixed_sha256=hashlib.sha256(buf.getbuffer()).hexdigest())
        return packet


def decode(packet, restore):
    if not isinstance(packet, tuple) or len(packet) not in (2, 3):
        raise ValueError("invalid paired calibration packet")
    body, code = packet[:2]
    if code is not None or len(packet) == 3:
        _bytes(code, (36, 2, 8, 64))
    partner = unpack(packet[2], "cuda") if len(packet) == 3 else None
    result = channel.apply(restore(body), code, KINDS, partner=partner)
    if not torch.stack([torch.isfinite(t).all() for pair in result for t in pair]).all():
        raise ValueError("nonfinite paired reconstruction")
    return result


def measure(decoded, code, partner, truth):
    delta = channel.offsets(code[:, 1].to(partner.device))
    active = delta != delta.gather(-1, partner)
    counts, gains, checks = [], [], []
    for layer, (_, v) in enumerate(decoded):
        y = v[0, :, 1:-64].float()
        native = (y * (1 + delta[layer, :, None])).bfloat16()
        actual = channel.mix(y[None], delta[layer, :, None], partner[layer])[0].bfloat16()
        diff = native != actual
        checks.append((diff.any(1) & ~active[layer]).any())
        counts.append(diff.sum())
        target = truth[layer][1][0, :, 1:-64].double()
        gains.append(((native.double() - target).square() - (actual.double() - target).square()).sum())

    assert not torch.stack(checks).any()
    return int(torch.stack(counts).sum()), int(active.sum()) // 2, float(torch.stack(gains).sum())


def verify(packet, result, native_decoder, stats):
    assert (len(packet) == 3) == bool(stats["sent_pairs"])
    native = native_decoder.decompress(packet[:2])
    counts = []
    for (k, v), (a, b) in zip(native, result, strict=True):
        assert torch.equal(k, a) and torch.equal(v[:, :, :1], b[:, :, :1])
        assert torch.equal(v[:, :, -64:], b[:, :, -64:])
        counts.append((v != b).sum())
    assert int(torch.stack(counts).sum()) == stats["changed_v"]
    if len(packet) == 3:
        partner = unpack(packet[2], result[0][1].device)
        assert int((partner != torch.arange(128, device=partner.device)).sum()) == 2 * stats["sent_pairs"]
        delta = channel.offsets(packet[1][:, 1].to(partner.device))
        assert int((delta != delta.gather(-1, partner)).sum()) == 2 * stats["effective"]


@torch.enable_grad()
def check():
    device = "cuda"
    i, j = _pairs(device)
    assert torch.equal((i ^ j), torch.arange(1, 128, device=device)[:, None].expand_as(i))
    assert torch.equal(torch.cat((i, j), 1).sort(-1).values, torch.arange(128, device=device).expand(127, -1))
    wire = torch.zeros(SHAPE, dtype=torch.uint8)
    wire.view(-1, 9)[:127, 0] = torch.arange(1, 128)
    wire.view(-1, 9)[:127, 1] = 1
    partner = unpack(wire, device)
    assert torch.equal(partner.view(-1, 128)[:127, 0], torch.arange(1, 128, device=device))
    assert torch.equal(partner.gather(-1, partner), torch.arange(128, device=device).expand_as(partner))
    bad = wire.clone()
    bad[0, 0, 0] = 128
    extra = torch.zeros(36, 8, 10, dtype=torch.uint8)
    for malformed in (bad, wire.float(), wire[:, :, :-1], extra[..., :9], torch.zeros_like(wire),
                      wire * (torch.arange(9) != 0), wire * (torch.arange(9) == 0)):
        try:
            unpack(malformed, device)
        except ValueError:
            continue
        raise AssertionError("accepted malformed mask")
    assert not prepare((), 0, {})
    y = torch.zeros(8, 2, 128, device=device, dtype=torch.float64)
    y[:5, 0, 0] = 1
    y[:5, 1, 1] = 1
    y[2, 1, 1] = 2 ** .5
    x = y.clone()
    for h, sign in ((0, 1), (1, -1), (3, 1)):
        x[h, :, :2] += sign * .08 * y[h, :, :2].flip(1)
    x[2, :, 0] = 1.14 * y[2, :, 0] + .08 * y[2, :, 1]
    x[2, :, 1] = 1.005 * y[2, :, 1]
    g = 2 * (y - x)
    g[3].neg_()
    d = (y * g).sum(1)
    wire, grad, row = _choose(x, y, g, d, (i, j), .04)
    assert row[0] and row[1] == 3 and row[2] == 2 and row[4] == 2
    assert wire[:, 0].tolist() == [1, 1, 0, 0, 0, 0, 0, 0]
    grid = torch.arange(-7, 8, device=device, dtype=y.dtype) * .02
    diag = grid.expand(15, 15)
    for basis, expected in ((torch.eye(2, device=device, dtype=y.dtype), .01285),
                            (y.new_tensor([[1, 1], [1, -1]]) / 2 ** .5, .01645)):
        trial = (y[2, :, :2] @ basis) * (1 + torch.stack((diag, diag.T), -1)[..., None, :])
        errors = ((trial @ basis.T - x[2, :, :2]) ** 2).sum((-1, -2))
        assert abs(float(errors.min()) - expected) < 1e-10
    h = (y ** 2).sum(1)
    e = d / 2
    brute = (-2 * e[..., None] * grid - h[..., None] * grid.square()).amax(-1)
    torch.testing.assert_close(_grid(e, h), brute, atol=1e-8, rtol=1e-6)
    delta = torch.zeros(8, 1, 128, device=device, requires_grad=True)
    idx = torch.arange(128, device=device).repeat(8, 1)
    idx[:2, :2] = idx[:2, :2].flip(1)
    mixed = channel.mix(y[None].float(), delta, idx)
    assert torch.equal(mixed, y[None].float())
    actual, = torch.autograd.grad((mixed * g).sum(), delta)
    torch.testing.assert_close(actual[:, 0], grad.float())
    for a, b in ((.14, .14), (-.14, .14), (.14, -.14)):
        offsets = torch.zeros_like(delta)
        offsets[:2, :, 0], offsets[:2, :, 1] = a, b
        out = channel.mix(y[None].float(), offsets, idx)
        want = y[:2, :, :2].float() * (1 + (a+b)/2) + y[:2, :, :2].flip(2).float() * ((a-b)/2)
        assert torch.equal(out[0, :2, :, :2].bfloat16(), want.bfloat16())
