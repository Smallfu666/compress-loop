import torch


PROFILES = {"copy_v": (1,), "copy_k": (0,), "copy_both": (0, 1)}
STEP = .02
GAIN_COUNT = 2 * 8 * 128
FILTER_COUNT = GAIN_COUNT + 8
ROTARY = {"rotary_all": 64, "rotary_fast": 32}


def _rotary(values, delta, width):
    # Qwen3 pairs the two channel halves, with higher frequencies first.
    x, y = values.chunk(2, -1)
    a, b = delta.chunk(2, -1)
    real = (1 + a[..., :width]) * x[..., :width] - b[..., :width] * y[..., :width]
    imag = (1 + a[..., :width]) * y[..., :width] + b[..., :width] * x[..., :width]
    if width == 64:
        return torch.cat((real, imag), -1)
    return torch.cat((real, x[..., width:] * (1 + a[..., width:]),
                      imag, y[..., width:] * (1 + b[..., width:])), -1)


def centered_values(decoded, order, sizes, stats=None):
    n = decoded[0][1].size(2) - 1
    if (any(not isinstance(t, torch.Tensor) or t.device.type != "cpu" or t.dtype != torch.int16
            or t.ndim != 1 for t in (order, sizes)) or n < 192 or order.numel() != n
            or not torch.equal(order.long().sort().values, torch.arange(n))
            or (sizes <= 0).any() or sizes.sum() != n):
        raise ValueError("invalid centered value layout")
    # The permutation starts at prefix position one. Tail-only groups disappear here.
    keep = order < n - 64
    groups = torch.repeat_interleave(sizes.long())[keep]
    counts = torch.bincount(groups)
    counts = counts[counts > 0]
    if stats is not None:
        stats.update(singletons=int((counts == 1).sum()), repeated_groups=int((counts > 1).sum()), changed_v=0)
    device = decoded[0][1].device
    perm = order[keep].long()
    index = torch.repeat_interleave(counts)[perm.argsort()].to(device)
    lengths = counts.to(device)
    rows = perm.to(device)
    directions = []
    for _, v in decoded:
        x = v[0, :, 1:-64].transpose(0, 1).float()
        means = torch.segment_reduce(x[rows], "mean", lengths=lengths)
        directions.append((x - means[index]).transpose(0, 1))
    return directions


def mix(values, delta, partner):
    other = delta.gather(-1, partner[:, None])
    p = (delta + other) * .5
    q = (delta - other) * .5
    q = torch.where(partner[:, None] < torch.arange(128, device=partner.device), -q, q)
    return values * (1 + p) + values.gather(-1, partner[None, :, None].expand_as(values)) * q


def transform(decoded, offsets, kinds, rotary=0, centered=None, gate=None, spatial=None, laplacian=None, partner=None):
    if laplacian is not None:
        gains, strength = offsets.split((len(decoded) * GAIN_COUNT, len(decoded) * 8))
        offsets = gains.view(len(decoded), 2, 8, 128)
        strength = strength.view(len(decoded), 8, 1, 1)
    shift = gate.shift(offsets) if gate is not None else None
    result = []
    for i, pair in enumerate(decoded):
        layer = list(pair)
        for j, kind in enumerate(kinds):
            x = pair[kind]
            values = x[:, :, 1:-64].float()
            if kind == 1 and laplacian is not None:
                values = values + strength[i] * laplacian[i]
            delta = offsets[i, j, :, None, :]
            if spatial is not None:
                delta = delta * spatial[:, None]
            if kind == 1 and partner is not None:
                y = mix(values, delta, partner[i])
            elif kind == 1 and centered is not None:
                y = values + delta * centered[i]
            else:
                y = _rotary(values, delta, rotary) if kind == 0 and rotary else values * (1 + delta)
            if kind == 0 and shift is not None:
                y = y + shift[i, :, None]
            layer[kind] = torch.cat((x[:, :, :1], y.to(x.dtype), x[:, :, -64:]), 2)
        result.append(tuple(layer))
    return result


def pack(offsets):
    q = ((offsets / STEP).round().clamp(-7, 7) + 7).byte()
    return (q[..., ::2] | (q[..., 1::2] << 4)).cpu()


def offsets(code):
    q = torch.stack((code & 15, code >> 4), -1).flatten(-2).float() - 7
    return q * STEP


def apply(decoded, code, kinds, rotary=0, centered=None, gate=None, spatial=None, laplacian=None, partner=None):
    if code is None:
        return decoded
    x = decoded[0][0]
    if (x.size(2) < 193 or not isinstance(code, torch.Tensor)
            or code.device.type != "cpu" or code.dtype != torch.uint8
            or code.shape != ((len(decoded) * FILTER_COUNT // 2,) if laplacian is not None else (len(decoded), len(kinds), 8, 64))
            or (laplacian is not None and (code.layout != torch.strided or not code.is_contiguous()
                                          or code.storage_offset() or code.untyped_storage().nbytes() != code.numel()))
            or ((code & 15) == 15).any() or (code >> 4 == 15).any()):
        raise ValueError("invalid channel calibration")
    return transform(decoded, offsets(code.to(x.device)), kinds, rotary, centered, gate, spatial, laplacian, partner)


@torch.enable_grad()
def check_rotary():
    x = torch.ones(1, 8, 193, 128, device="cuda")
    x[..., 64:] = 2
    keys = [(x, x)]
    kinds = PROFILES["copy_both"]
    for width in ROTARY.values():
        delta = x.new_zeros(1, 2, 8, 128)
        assert torch.equal(apply(keys, pack(delta), kinds, width)[0][0], x)
        delta[0, 0, :, 64:] = .1
        delta = offsets(pack(delta).cuda())
        trial, value = transform(keys, delta.requires_grad_(), kinds, width)[0]
        restored, _ = apply(keys, pack(delta), kinds, width)[0]
        assert torch.equal(trial, restored) and torch.equal(value, x)
        assert torch.equal(trial[:, :, :1], x[:, :, :1]) and torch.equal(trial[:, :, -64:], x[:, :, -64:])
        u, v = trial[:, :, 1:-64].chunk(2, -1)
        assert (u[..., :width] == .8).all() and (v[..., :width] == 2.1).all()
        assert (u[..., width:] == 1).all() and (v[..., width:] == 2.2).all()
        rotated = torch.cat((-x[..., 64:], x[..., :64]), -1)
        r, s = _rotary(rotated[:, :, 1:-64], delta[0, 0, :, None], width).chunk(2, -1)
        assert torch.equal(r[..., :width], -v[..., :width]) and torch.equal(s[..., :width], u[..., :width])
        grad, = torch.autograd.grad(trial.sum(), delta)
        a, b = grad[0, 0].chunk(2, -1)
        assert (a[..., :width] == 384).all() and (b[..., :width] == -128).all()
        assert (a[..., width:] == 128).all() and (b[..., width:] == 256).all()


@torch.enable_grad()
def check():
    x = torch.ones(1, 8, 193, 128, device="cuda", dtype=torch.bfloat16)
    cache = [(x, 2 * x)]
    for kinds in PROFILES.values():
        assert apply(cache, None, kinds) is cache
        offsets = torch.zeros(1, len(kinds), 8, 128, device="cuda")
        offsets[0, 0, 0, :4] = offsets.new_tensor([-.16, .16, -.029, .031])
        code = pack(offsets)
        assert code[0, 0, 0, :2].tolist() == [0xe0, 0x96]
        offsets[0, 0, 0, :4] = offsets.new_tensor([-.14, .14, -.02, .04])
        trial = transform(cache, offsets.requires_grad_(), kinds)[0]
        restored = apply(cache, code, kinds)[0]
        for kind, original in enumerate(cache[0]):
            y = restored[kind]
            assert torch.equal(y, trial[kind])
            assert torch.equal(y[:, :, :1], original[:, :, :1])
            assert torch.equal(y[:, :, -64:], original[:, :, -64:])
            if kind not in kinds:
                assert y is original
        assert (restored[kinds[0]][:, 0, 1:-64, 0] < cache[0][kinds[0]][:, 0, 1:-64, 0]).all()
        loss = sum(t.float().sum() for t in trial)
        grad, = torch.autograd.grad(loss, offsets)
        for j, kind in enumerate(kinds):
            assert (grad[0, j] == 128 * (kind + 1)).all()
    short = [(x[:, :, :-1], x[:, :, :-1])]
    for source, bad in ((short, code), (cache, code.cuda()), (cache, code.float()),
                        (cache, code[..., :-1]), (cache, code | 15), (cache, code | 240)):
        try:
            apply(source, bad, kinds)
        except ValueError:
            continue
        raise AssertionError("invalid channel packet accepted")
