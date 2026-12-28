import hashlib
import io
import math
import time

import torch

from notes.lag_pq import channel, response
from solutions.latent_residual import _tree


KINDS = channel.PROFILES["copy_both"]


def pairs(n, order, sizes):
    if (type(n) is not int or n < 193 or
            any(not isinstance(t, torch.Tensor) or t.device.type != "cpu" or t.ndim != 1
                or t.dtype != (torch.int16 if n <= 32768 else torch.int32) for t in (order, sizes))
            or len(order) != n - 1):
        raise ValueError("invalid spatial layout")
    _, levels = _tree(order.tolist(), sizes.tolist(), "cpu")
    if not levels:
        empty = torch.empty(0, dtype=torch.long)
        return empty, empty
    i, j = levels[0][:2]
    # Pair first. Discarding tail rows earlier would change their siblings.
    keep = (i < n - 65) & (j < n - 65)
    return i[keep], j[keep]


def pack(grad, i, j):
    if not torch.isfinite(grad).all():
        raise ValueError("nonfinite spatial gradient")
    a, b = grad[i], grad[j]
    states = ((a > 0) & (b < 0)).byte() + 2 * ((a < 0) & (b > 0)).byte()
    padded = torch.nn.functional.pad(states, (0, -len(states) % 4))
    bits = (padded.view(-1, 4).long() << torch.arange(0, 8, 2)).sum(1).byte()
    return bits, int(torch.count_nonzero(states))


def apply(decoded, body, code, bits):
    n = body[0][0]
    i, j = pairs(n, *body[0][3][1:3])
    x = decoded[0][0]
    if (x.size(2) != n or code is None or not isinstance(bits, torch.Tensor)
            or bits.dtype != torch.uint8 or bits.device.type != "cpu"
            or bits.shape != ((len(i) + 3) // 4,) or not bits.is_contiguous() or not bits.any()):
        raise ValueError("invalid spatial calibration")
    states = ((bits[:, None] >> torch.arange(0, 8, 2)) & 3).flatten()
    if (states == 3).any() or states[len(i):].any():
        raise ValueError("invalid spatial orientation or padding")
    shift = torch.tensor([0., -.5, .5])[states[:len(i)]]
    scale = torch.ones(n - 65)
    scale[i], scale[j] = 1 + shift, 1 - shift
    return channel.apply(decoded, code, KINDS, spatial=scale.to(x.device))


@torch.enable_grad()
def derivative(decoded, code, fit_loss):
    x = decoded[0][0]
    scale = torch.ones(x.size(2) - 65, device=x.device, dtype=torch.float32, requires_grad=True)
    loss = fit_loss(channel.apply(decoded, code, KINDS, spatial=scale))
    grad, = torch.autograd.grad(loss, scale)
    return grad.cpu()


def changed(decoded, code, updated):
    plain = channel.apply(decoded, code, KINDS)
    rows = [(a != b).any((0, 1, 3)) for p, q in zip(plain, updated, strict=True)
            for a, b in zip(p, q, strict=True)]
    return int(torch.stack(rows).any(0).sum())


def refine(packet, decoded, path, stable, fit_loss, losses, limit, stats):
    start = time.perf_counter()
    body, original = packet
    a, b = stats["old_fit"], stats["old_check"]
    stats["plain_step"] = stats["chosen_step"]
    if not (a > 0 and b > 0):
        return packet
    scores = stats["path_losses"]
    index = min(range(len(scores)), key=lambda k: max(scores[k][0] / a, scores[k][1] / b))
    code = path[index]
    assert original is None or (index + 1 == stats["plain_step"] and torch.equal(original, code))
    n = body[0][0]
    i, j = pairs(n, *body[0][3][1:3])
    if not len(i):
        stats.update(spatial_pairs=0, spatial_proposed=0)
        return packet
    grad = stable(derivative, decoded, code, fit_loss)
    bits, count = pack(grad, i, j)
    mass = grad.double().abs()
    stats.update(spatial_step=index + 1, spatial_pairs=len(i), spatial_proposed=count,
                 spatial_mass=float(mass.sum()), spatial_peak=float(mass.max()))
    if not count:
        return packet
    candidate = body, code, bits
    buf = io.BytesIO()
    torch.save(candidate, buf)
    stats.update(spatial_trial_bytes=buf.tell(), spatial_field=bits.numel())
    if buf.tell() > limit:
        return packet
    updated = apply(decoded, *candidate)
    rows = changed(decoded, code, updated)
    stats["spatial_trial_rows"] = rows
    if not rows:
        return packet
    c, d = losses(updated)
    if not all(map(math.isfinite, (c, d))):
        raise ValueError("nonfinite spatial loss")
    stats.update(spatial_losses=(c, d), spatial_seconds=time.perf_counter() - start)
    if c >= min(a, scores[index][0]) or d >= min(b, scores[index][1]):
        return packet
    stats.update(accepted=True, chosen_step=index + 1, new_fit=c, new_check=d,
                 sent_sha256=hashlib.sha256(code.numpy().tobytes()).hexdigest(),
                 spatial_sent=count, spatial_rows=rows, spatial_bytes=buf.tell() - stats["inner_bytes"],
                 spatial_sha256=hashlib.sha256(buf.getbuffer()).hexdigest())
    return candidate


def check():
    order = torch.arange(193, dtype=torch.int16)
    order[5], order[130] = 130, 5
    sizes = torch.tensor([3, 1, 3, 2, 2] + [1] * 182, dtype=torch.int16)
    i, j = pairs(194, order, sizes)
    assert i.tolist() == [0, 7, 9] and j.tolist() == [1, 8, 10]
    assert not len(pairs(194, order, torch.ones_like(order))[0])
    grad = torch.zeros(129)
    grad[[0, 1, 7, 8, 9, 10]] = torch.tensor([1e-30, -1e-30, -1., 1., 2., 1.])
    bits, count = pack(grad, i, j)
    assert count == 2 and bits.tolist() == [9] and not pack(grad * 0, i, j)[1]
    x = torch.ones(1, 8, 194, 128, device="cuda")
    body = ((194, None, None, (None, order, sizes)), None)
    cache = [(x, x)]
    code = channel.pack(x.new_full((1, 2, 8, 128), .1))
    trial = apply(cache, body, code, bits)
    torch.testing.assert_close(trial[0][0][0, 0, [0, 1, 2, 8, 9, 10, 130], 0],
                               x.new_tensor([1., 1.05, 1.15, 1.15, 1.05, 1.1, 1.]))
    assert changed(cache, code, trial) == 4
    for bad in (None, bits.float(), bits.cuda(), bits[None], bits[:0], bits * 0, bits + 2, bits + 64):
        try:
            apply(cache, body, code, bad)
        except ValueError:
            pass
        else:
            raise AssertionError("accepted invalid spatial bits")
    for action in (lambda: pairs(194, order * 0, sizes), lambda: pairs(193, order, sizes),
                   lambda: apply(cache, body, None, bits), lambda: pack(grad * torch.inf, i, j)):
        try:
            action()
        except ValueError:
            pass
        else:
            raise AssertionError("accepted corrupt spatial inputs")

    def objective(kv):
        return kv[0][0][0, 0, 1, 0] - kv[0][1][0, 0, 2, 0]

    expected = torch.zeros(129)
    expected[0], expected[1] = .1, -.1
    torch.testing.assert_close(derivative(cache, code, objective), expected)
    cache = [(x.bfloat16(), x.bfloat16())]
    for step in (1, 6, None):
        packet = body, code if step else None
        stats = dict(inner_sha256="plain", inner_bytes=response._size(packet), old_fit=1., old_check=1.,
                     path_losses=[(1., 1.)] * 6, chosen_step=step)
        if step:
            stats["path_losses"][step - 1] = (.8, .8)

        def attempt(pair, limit=244 * 194):
            return refine(packet, cache, [code] * 6, lambda f, *args: f(*args), objective,
                          lambda _: pair, limit, stats)

        assert attempt((.1, .1), 1) is packet
        assert attempt((.1, .8 if step else 1.)) is packet
        assert attempt((1., .1)) is packet
        result = attempt((.1, .1))
        assert len(result) == 3 and stats["spatial_sent"] == 1 and stats["spatial_rows"] == 2
        assert stats["chosen_step"] == (step or 1)
        assert stats["spatial_bytes"] == response._size(result) - stats["inner_bytes"]
        assert changed(cache, code, apply(cache, *result)) == 2
