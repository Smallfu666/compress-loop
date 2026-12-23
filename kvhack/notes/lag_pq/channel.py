import torch


PROFILES = {"copy_v": (1,), "copy_k": (0,), "copy_both": (0, 1)}
STEP = .02


def transform(decoded, offsets, kinds):
    result = []
    for i, pair in enumerate(decoded):
        layer = list(pair)
        for j, kind in enumerate(kinds):
            x = pair[kind]
            y = x[:, :, 1:-64].float() * (1 + offsets[i, j, :, None, :])
            layer[kind] = torch.cat((x[:, :, :1], y.to(x.dtype), x[:, :, -64:]), 2)
        result.append(tuple(layer))
    return result


def pack(offsets):
    q = ((offsets / STEP).round().clamp(-7, 7) + 7).byte()
    return (q[..., ::2] | (q[..., 1::2] << 4)).cpu()


def offsets(code):
    q = torch.stack((code & 15, code >> 4), -1).flatten(-2).float() - 7
    return q * STEP


def apply(decoded, code, kinds):
    if code is None:
        return decoded
    x = decoded[0][0]
    if (x.size(2) < 193 or not isinstance(code, torch.Tensor)
            or code.device.type != "cpu" or code.dtype != torch.uint8
            or code.shape != (len(decoded), len(kinds), 8, 64)
            or ((code & 15) == 15).any() or (code >> 4 == 15).any()):
        raise ValueError("invalid channel calibration")
    return transform(decoded, offsets(code.to(x.device)), kinds)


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
