import hashlib
import io
import math

import torch

from notes.lag_pq import response, signs


def _basis(m, modes):
    t = torch.arange(m, device="cuda", dtype=torch.float64) + .5
    k = torch.arange(modes, device="cuda", dtype=torch.float64)
    phi = (t[:, None] * (math.pi / m) * k).cos_().mul_(math.sqrt(2 / m))
    phi[:, 0] = 1 / math.sqrt(m)
    return phi.float()


def _metrics(error):
    x = error.double()
    m = x.size(1)
    rows = x.square().sum(-1)
    mean = x.mean(1, keepdim=True)
    # Scan along contiguous time and omit the final, identically zero centered sum.
    prefix = (x - mean).transpose(1, 2).contiguous().cumsum(-1)[..., :-1]
    j = m * mean.square().sum((1, 2)) + 4 * math.sin(math.pi / (2 * m)) ** 2 * prefix.square().sum((1, 2))
    return torch.stack((rows.sum(1), j, rows.amax(1)), 1)


def _update(old, phi, code):
    coeff = signs.unpack(code.view(-1, 18)).view(8, phi.size(1), 128)
    delta = phi @ coeff
    return torch.where(delta == 0, old, (old.float() + delta).bfloat16())


def _apply(cache, code, cap):
    n = cache[0][1].size(2)
    m = n - 65
    if (not isinstance(code, torch.Tensor) or code.device.type != "cpu" or code.dtype != torch.uint8
            or code.ndim != 4 or code.shape[:2] != (len(cache), 8) or code.size(3) != 18
            or not 2 <= code.size(2) <= m or code.numel() > cap * n or not code.is_contiguous()):
        raise ValueError("invalid temporal DCT payload")
    active = code.flatten(2).any(2).bool()
    if not active.any():
        raise ValueError("empty temporal DCT update")
    phi = _basis(m, code.size(2))
    changed = []
    for (_, v), layer in zip(cache, code, strict=True):
        old = v[0, :, 1:-64]
        new = _update(old, phi, layer)
        changed.append(((new != old).any((1, 2)), torch.isfinite(new).all((1, 2))))
        old.copy_(new)
    used, finite = (torch.stack(items).cpu() for items in zip(*changed))
    if not finite.all() or not used.equal(active):
        raise ValueError("invalid or ineffective temporal DCT update")
    return cache


def _repair(kv, decoded, packet, limit, stats):
    m = kv[0][1].size(2) - 65
    stats.update(dct_modes=0, dct_heads=0, dct_energy=0., dct_before=[0.] * 3, dct_after=[0.] * 3)
    modes = min(m, (limit - stats["inner_bytes"]) // (len(kv) * 8 * 18))
    while modes >= 2:
        code = torch.zeros(len(kv), 8, modes, 18, dtype=torch.uint8)
        size = response._size((*packet, code))
        if size <= limit:
            break
        modes -= 1
    else:
        return packet

    phi = _basis(m, modes)
    measures = []
    for i, ((_, truth), (_, base)) in enumerate(zip(kv, decoded, strict=True)):
        old = base[0, :, 1:-64]
        target = truth[0, :, 1:-64].float()
        error = target - old.float()
        coeff = phi.T @ error
        code[i] = signs.pack(coeff.reshape(-1, 128)).view(8, modes, 18)
        updated = _update(old, phi, code[i])
        before = _metrics(error)
        after = _metrics(target - updated.float())
        measures.append(torch.cat((before, after, coeff.double().square().sum((1, 2))[:, None]), 1))
    measured = torch.stack(measures).cpu()
    if not torch.isfinite(measured).all():
        raise ValueError("nonfinite temporal DCT metrics")
    before, after, energy = measured.split((3, 3, 1), 2)
    keep = (after < before).all(2)
    code[~keep] = 0
    stats.update(dct_modes=modes, dct_heads=int(keep.sum()), dct_energy=float(energy.sum()),
                 dct_before=before.sum((0, 1)).tolist(),
                 dct_after=torch.where(keep[..., None], after, before).sum((0, 1)).tolist())
    if not keep.any():
        return packet
    assert response._size((*packet, code)) == size <= limit
    return (*packet, code)


def factory(aligned, cap):
    class TemporalDCT(aligned):
        @torch.no_grad()
        def compress(self, kv, queries, info):
            packet = super().compress(kv, queries, info)
            buf = io.BytesIO()
            torch.save(packet, buf)
            assert buf.tell() == self.last_stats["inner_bytes"]
            assert hashlib.sha256(buf.getbuffer()).hexdigest() == self.last_stats["inner_sha256"]
            buf.seek(0)
            decoded = super().decompress(torch.load(buf, weights_only=True))
            limit = cap * kv[0][0].size(2)
            patched = _repair(kv, decoded, packet, limit, self.last_stats)
            wire = io.BytesIO()
            torch.save(patched, wire)
            assert wire.tell() <= limit
            self.last_stats["dct_sha256"] = hashlib.sha256(wire.getbuffer()).hexdigest()
            return patched

        def decompress(self, packet):
            if len(packet) == 3:
                return _apply(super().decompress(packet[:2]), packet[2], cap)
            return super().decompress(packet)

    return TemporalDCT


def verify(kv, before, after, stats):
    changes = []
    for (_, truth), (k, v), (key, value) in zip(kv, before, after, strict=True):
        assert torch.equal(k, key) and torch.equal(v[:, :, :1], value[:, :, :1])
        assert torch.equal(v[:, :, -64:], value[:, :, -64:])
        x, a, b = (t[0, :, 1:-64].float() for t in (truth, v, value))
        changed = (a != b).any((1, 2))
        assert changed.equal((_metrics(x - b) < _metrics(x - a)).all(1))
        changes.append(changed)
    assert int(torch.stack(changes).sum()) == stats["dct_heads"]


def check():
    m = 17
    phi = _basis(m, m).double()
    torch.testing.assert_close(phi.T @ phi, torch.eye(m, device="cuda", dtype=torch.float64), atol=1e-6, rtol=0)
    t = torch.arange(m, device="cuda", dtype=torch.float64)
    error = (1 - 2 * (t % 2)).view(1, m, 1)
    mu = error.mean(1)
    prefix = (error - mu).cumsum(1)[:, :-1]
    for a in (torch.ones_like(t) / m, t / t.sum()):
        torch.testing.assert_close(a @ error, a.sum() * mu + (a[:-1] - a[1:]) @ prefix)
    weights = (torch.sin(t.new_tensor(math.pi / (2 * m))) / torch.sin(t[1:] * math.pi / (2 * m))).square()
    expected = (phi.T @ error).square().flatten() @ torch.cat((t.new_ones(1), weights))
    torch.testing.assert_close(_metrics(error)[0, 1], expected, atol=1e-6, rtol=1e-6)

    x = torch.zeros(1, 8, m + 65, 128, device="cuda", dtype=torch.bfloat16)
    truth = x.clone()
    truth[0, 0, 1:-64] = (.5 + phi[:, 1:2]) * (1 - 2 * (torch.arange(128, device="cuda") % 2))
    # The center spike gets worse under a DC correction despite lower SSE and J.
    truth[0, 1, 1:-64] = 1
    truth[0, 1, 1 + m // 2] = -1
    spike = truth[0, 1:2, 1:-64].float()
    assert (_metrics(spike - spike.mean(1, keepdim=True)) < _metrics(spike)).tolist() == [[True, True, False]]
    kv, cache = [(x, truth)], [(x, x.clone())]
    packet = (torch.ones(5), None)
    stats = dict(inner_bytes=response._size(packet))
    limit = response._size((*packet, torch.zeros(1, 8, 2, 18, dtype=torch.uint8)))
    assert _repair(kv, cache, packet, limit - 1, stats) is packet
    assert _repair(cache, cache, packet, limit, stats) is packet
    patched = _repair(kv, cache, packet, limit, stats)
    assert stats["dct_modes"] == 2 and stats["dct_heads"] == 1 and response._size(patched) == limit
    code = patched[2]
    assert not code[:, 1:].any() and (code[0, 0, :, 2:] == 0x55).all()
    bad = code.clone()
    bad[0, 0, 0, 1] = 0x7c
    for invalid in (code.float(), code[:, :, :1], code[..., :-1], code * 0, bad, code.repeat(1, 1, m, 1)):
        try:
            _apply([(x, x.clone())], invalid, 244)
        except ValueError:
            continue
        raise AssertionError("accepted invalid temporal DCT payload")
    old = torch.full_like(x[0, :, 1:-64], 256.)
    assert _update(old, phi[:, :2].float(), code[0])[0, 0, :2].tolist() == [256., 255.]
    old.fill_(384.)
    assert torch.equal(_update(old, phi[:, :2].float(), code[0]), old)
    restored = _apply(cache, code, 244)
    verify(kv, [(x, x)], restored, stats)
    assert (restored[0][1][0, 0].float() - truth[0, 0].float()).abs().max() < .01
