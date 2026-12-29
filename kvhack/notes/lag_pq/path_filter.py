"""Signed one-hop value calibration in the original prefix order (#508)."""

import torch

from notes.lag_pq import channel, response


KINDS = channel.PROFILES["copy_both"]


def _stencil(v):
    # Each edge contributes with opposite signs at its two endpoints.
    edge = v.diff(dim=-2) * .25
    d = torch.zeros_like(v)
    d[..., :-1, :] -= edge
    d[..., 1:, :] += edge
    return d


def directions(decoded):
    return [_stencil(v[0, :, 1:-64].detach().float()) for _, v in decoded]


def prepare(decoded, body, limit, stats):
    wire = torch.zeros(len(decoded) * channel.FILTER_COUNT // 2, dtype=torch.uint8)
    size = response._size((body, wire))
    stats.update(filter_trial=size, filter_positive=0, filter_negative=0, filter_saturated=0,
                 filter_rows=0, filter_energy=0., filter_orthogonal=0.)
    return directions(decoded) if size <= limit else None


def _gains(decoded, code):
    return code[:len(decoded) * channel.GAIN_COUNT // 2].view(len(decoded), 2, 8, 64)


def measure(decoded, code, laplacian, stats):
    gains = channel.offsets(_gains(decoded, code).to(decoded[0][1].device))
    strength = channel.offsets(code[-len(decoded) * 4:]).view(-1, 8, 1, 1)
    stats.update(filter_positive=int((strength > 0).sum()), filter_negative=int((strength < 0).sum()),
                 filter_saturated=int((strength.abs() >= 7 * channel.STEP).sum()))
    strength = strength.to(gains.device)
    changed = torch.zeros(decoded[0][1].size(2) - 65, device=gains.device, dtype=torch.bool)
    energy = []
    for i, (_, v) in enumerate(decoded):
        x = v[0, :, 1:-64].float()
        delta = strength[i] * laplacian[i]
        gain = 1 + gains[i, 1, :, None]
        changed |= ((x * gain).to(v.dtype) != ((x + delta) * gain).to(v.dtype)).any(dim=(0, 2))

        change = delta * gain
        projection = (change * x).sum(1, True) / x.square().sum(1, True).clamp_min(1e-30)
        energy.append(torch.stack((change.square().sum(), (change - projection * x).square().sum())))
    total, orthogonal = torch.stack(energy).double().sum(0).tolist()
    stats.update(filter_rows=int(changed.sum()), filter_energy=total, filter_orthogonal=orthogonal)


def verify(decoded, restored, code, stats):
    plain = _gains(decoded, code) if code is not None and code.ndim == 1 else code
    control = channel.apply(decoded, plain, KINDS)
    changed = []
    for (k, v), (new_k, new_v) in zip(control, restored, strict=True):
        assert torch.equal(k, new_k)
        changed.append((v != new_v).any(dim=(0, 1, 3)))
    assert int(torch.stack(changed).any(0).sum()) == stats["filter_rows"]


@torch.enable_grad()
def check():
    x = torch.zeros(1, 8, 193, 128, device="cuda", dtype=torch.bfloat16)
    x[:, :, :1] = 20
    x[:, :, -64:] = -20
    x[:, :, 2, 0] = 1
    x[:, :, 1, 1] = 1
    x[:, :, 1:-64, 2] = 1
    cache = [(x, x)]
    lap = directions(cache)
    assert not _stencil(x[..., :1, :]).any()
    assert _stencil(x.new_tensor([[1.], [3.]])).flatten().tolist() == [-.5, .5]
    assert not _stencil(torch.arange(9., device=x.device)[:, None])[1:-1].any()
    gains = torch.zeros(1, 2, 8, 128, device=x.device, requires_grad=True)
    point = torch.zeros(channel.FILTER_COUNT, device=x.device, requires_grad=True)
    plain = channel.transform(cache, gains, KINDS)[0]
    trial = channel.transform(cache, point, KINDS, laplacian=lap)[0]
    assert all(torch.equal(a, b) for a, b in zip(plain, trial, strict=True))
    grad, = torch.autograd.grad(trial[1][:, :, 2, 0].sum(), point)
    expected, = torch.autograd.grad(plain[1][:, :, 2, 0].sum(), gains)
    assert torch.equal(grad[:-8], expected.flatten()) and (grad[-8:] == .5).all()
    point = point.detach()
    point[-8:] = .14
    point[-1] = -.14
    code = channel.pack(point)
    out = channel.apply(cache, code, KINDS, laplacian=lap)
    y = out[0][1][0, 0, 1:-64]
    assert torch.equal(y[:3, 0], x.new_tensor([-.035, 1.07, -.035]))
    assert torch.equal(y[:3, 1], x.new_tensor([1.035, -.035, 0]))
    assert (y[:, 2] == 1).all() and y[-1, 0] == 0
    assert torch.equal(out[0][1][:, :, :1], x[:, :, :1]) and torch.equal(out[0][1][:, :, -64:], x[:, :, -64:])
    stats = {}
    measure(cache, code, lap, stats)
    assert (stats["filter_positive"], stats["filter_negative"], stats["filter_saturated"]) == (7, 1, 8)
    assert stats["filter_rows"] == 3 and 0 < stats["filter_orthogonal"] < stats["filter_energy"]
    verify(cache, out, code, stats)
    for bad in (code[:-1], code.float(), code.cuda(), code | 15, code | 240, code.repeat_interleave(2)[::2]):
        try:
            channel.apply(cache, bad, KINDS, laplacian=lap)
        except ValueError:
            continue
        raise AssertionError("invalid path filter code accepted")
    assert prepare(cache, (), 0, stats) is None
    assert prepare(cache, (), stats["filter_trial"], stats) is not None
