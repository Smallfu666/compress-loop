"""Binary factors for the shared V innovation, before inverse Haar."""
import math

import torch

from notes.lag_pq import response


def capacity(m, limit, size):
    lo, hi = 0, min(m, 1024) // 8
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if size(8 * mid) <= limit:
            lo = mid
        else:
            hi = mid - 1
    return 8 * lo


def pack(error, rank):
    u = torch.linalg.eigh(error.T @ error).eigenvectors[:, -rank:].flip(1)
    u *= u.gather(0, u.abs().argmax(0, keepdim=True)).sign()
    positive = error @ u >= 0
    a = positive.float().mul_(2).sub_(1)
    gram = a.T @ a
    gram.diagonal().add_(.001 * len(a))
    b = torch.linalg.solve(gram, a.T @ error)
    scale = (b.abs().amax(1) / 7).half()
    if not torch.isfinite(scale).all():
        raise ValueError("unrepresentable V factor scale")
    divisor = scale.float().masked_fill(scale == 0, torch.inf)
    q = ((b / divisor[:, None]).round().clamp(-7, 7) + 7).byte()
    shifts = torch.arange(8, dtype=torch.uint8, device=a.device)
    bits = (positive.byte().view(len(a), -1, 8) << shifts).sum(2).byte()
    return bits.cpu(), (q[:, ::2] | (q[:, 1::2] << 4)).contiguous().cpu(), scale.cpu()


def decode(code, m, step, stats=None):
    if (not isinstance(code, tuple) or len(code) != 3 or not isinstance(step, float)
            or not 0 < step < math.inf or any(not isinstance(t, torch.Tensor)
            or t.device.type != "cpu" or not t.is_contiguous() for t in code)):
        raise ValueError("invalid V factors")
    bits, table, scale = code
    rank = scale.numel()
    if (not 0 < rank <= min(m, 1024) or rank % 8 or scale.shape != (rank,)
            or bits.shape != (m, rank // 8) or table.shape != (rank, 512)
            or bits.dtype != torch.uint8 or table.dtype != torch.uint8 or scale.dtype != torch.float16
            or not (torch.isfinite(scale) & (scale >= 0)).all() or torch.signbit(scale).any()
            or ((table & 15) == 15).any() or (table >> 4 == 15).any()
            or (table[scale == 0] != 0x77).any() or (table[scale > 0] == 0x77).all(1).any()):
        raise ValueError("invalid V factor fields")
    shifts = torch.arange(8, dtype=torch.uint8, device="cuda")
    a = ((bits.cuda()[:, :, None] >> shifts) & 1).flatten(1).float().mul_(2).sub_(1)
    packed = table.cuda()
    q = torch.stack((packed & 15, packed >> 4), -1).flatten(1)
    correction = a @ ((q.float() - 7) * scale.cuda()[:, None])
    if stats is not None:
        stats["factor_clips"] = int((correction.abs() > step / 2).sum())
    return correction.clamp_(-step / 2, step / 2)


def apply(z, code, step):
    m = len(z)
    z.view(m, 2, 1536)[:, :, 1024:].add_(decode(code, m, step).view(m, 2, 512))


def reserved_size(header, data, groups, m, code=None):
    first, keys, order, sizes = header
    symbols, extra = data
    mask = (m + 1) // 2
    count = (24 * groups - mask + (m + 3) // 4) // 24
    side = (torch.empty(mask, dtype=torch.uint8), torch.empty(count, 24, dtype=torch.uint8),
            torch.empty(4, 384, dtype=torch.float16))
    calibration = torch.empty(36, 2, 8, 64, dtype=torch.uint8)

    if code is not None:
        extra = (*extra, code)
    main = m + 1, 1., first, (keys, order, sizes, symbols, extra)
    return response._size(((main, side), calibration))


def extend(header, data, groups, target, coarse, limit, stats):
    symbols, extra = data
    m = len(target)

    def size(r):
        code = (torch.empty(m, r // 8, dtype=torch.uint8), torch.empty(r, 512, dtype=torch.uint8),
                torch.empty(r, dtype=torch.float16))
        return reserved_size(header, data, groups, m, code)

    rank = capacity(m, limit, size)
    error = target - coarse
    before = error.square().sum(1, dtype=torch.float64)
    total = float(before.sum())
    if not math.isfinite(total):
        raise ValueError("nonfinite V rounding error")
    stats.update(factor_capacity=rank, factor_rank=0, factor_before=total, factor_after=total,
                 factor_clips=0, factor_worse=0, changed_rows=0, factor_bytes=0, reserved_size=0)
    if not rank or not total:
        return data
    code = pack(error, rank)
    trial = {}
    new = coarse + decode(code, m, extra[0], trial)
    after = (target - new).square().sum(1, dtype=torch.float64)
    if after.sum() < total:
        stats.update(trial, factor_rank=rank, reserved_size=size(rank), factor_bytes=sum(t.nbytes for t in code),
                     factor_after=float(after.sum()), factor_worse=int((after > before).sum()),
                     changed_rows=int((new != coarse).any(1).sum()))
        return symbols, (*extra, code)
    return data


def check():
    m = 17
    x = torch.zeros(m, 1024, device="cuda")
    header = (None,) * 4
    data = {}, (1., None, {}, 1.)
    stats = {}
    assert extend(header, data, m, x, x, 100000, stats) is data
    x[:, 0] = .25
    x[:, 513] = -.125
    x[::2].neg_()
    assert extend(header, data, m, x, torch.zeros_like(x), 0, stats) is data
    assert capacity(m, 7, lambda r: r) == 0 and capacity(m, 8, lambda r: r) == 8
    _, extra = extend(header, data, m, x, torch.zeros_like(x), 100000, stats)
    assert stats["factor_rank"] == 16 and stats["factor_after"] < stats["factor_before"]
    z = x.new_zeros(m, 3072)
    apply(z, extra[4], 1.)
    assert not z.view(m, 2, 1536)[:, :, :1024].any()
    assert (z[:, 1024] * x[:, 0] > 0).all() and (z[:, 2561] * x[:, 513] > 0).all()
    bits = torch.ones(m, 1, dtype=torch.uint8)
    table = torch.full((8, 512), 0x77, dtype=torch.uint8)
    scale = torch.zeros(8, dtype=torch.float16)
    assert not decode((bits, table, scale), m, 1.).any()
    table[0, 0] = 0x0e
    scale[0] = 1
    assert torch.equal(decode((bits, table, scale), m, 1.)[:, :2], x.new_tensor([.5, -.5]).expand(m, 2))
    for bad in ((bits[:-1], table, scale), (bits, table | 15, scale), (bits, table | 240, scale),
                (bits, table, scale * 0), (bits, table, -scale), (bits, table, scale * torch.inf),
                (bits, table, scale * 1e8), (bits, table[:, :-1], scale)):
        try:
            decode(bad, m, 1.)
        except ValueError:
            continue
        raise AssertionError("invalid factors accepted")
