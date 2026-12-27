"""One bit per pair of projected coordinates, with four independent trellises per row."""

import hashlib
import io

import torch

from notes.lag_pq import response, side


def _path(weights):
    scores = weights.new_full((len(weights), 4), -torch.inf)
    scores[:, 0] = 0
    history = []
    for pair in weights.view(len(weights), -1, 2).unbind(1):
        x, y = pair.unbind(1)
        # Destination 2*u+p has predecessors 2*p+q. Changing q negates both signs.
        diff, total = y - x, x + y
        branch = torch.stack((-total, diff, total, -diff), 1)
        low = scores[:, ::2].repeat(1, 2) + branch
        high = scores[:, 1::2].repeat(1, 2) - branch
        history.append(high > low)
        scores = torch.maximum(low, high)
    if not torch.isfinite(scores.amax(1)).all():
        raise ValueError("nonfinite trellis scores")
    state = scores.argmax(1, keepdim=True)
    bits = []
    for previous in reversed(history):
        bits.append(state >> 1)
        state = 2 * (state & 1) + previous.gather(1, state)
    return torch.cat(bits[::-1], 1).byte()


def _expand(bits):
    pad = torch.nn.functional.pad(bits, (2, 0))
    a = bits ^ pad[:, :-2]
    return torch.stack((a, a ^ pad[:, 1:-1]), 2).flatten(1).bool()


def pack(x):
    if x.ndim != 2 or x.shape[1] != 384 or not 1 <= len(x) < 32768 or not torch.isfinite(x).all():
        raise ValueError("invalid trellis coordinates")
    mean = x.mean(0)
    centered = x - mean
    bits = _path((centered * centered.square().mean(0).sqrt()).view(-1, 96))
    positive = _expand(bits).view_as(x)
    levels = []
    for mask in (~positive, positive):
        count = mask.sum(0)
        total = x.masked_fill(~mask, 0).sum(0)
        levels.append(torch.where(count > 0, total / count.clamp_min(1), mean))
    table = torch.stack(levels).half().cpu()
    if not torch.isfinite(table).all():
        raise ValueError("nonfinite trellis levels")
    shifts = torch.arange(8, device=x.device, dtype=torch.uint8)
    data = (bits.view(len(x), 24, 8) << shifts).sum(2).byte().cpu()
    return data, table


def unpack(wire, n):
    if not isinstance(wire, tuple) or len(wire) != 2 or not 2 <= n <= 32768:
        raise ValueError("invalid trellis packet")
    data, table = wire
    for tensor, dtype, shape in ((data, torch.uint8, (n - 1, 24)), (table, torch.float16, (2, 384))):
        if (not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu" or tensor.dtype != dtype
                or tensor.shape != shape or not tensor.is_contiguous()):
            raise ValueError("invalid trellis payload")
    if not torch.isfinite(table).all():
        raise ValueError("nonfinite trellis levels")
    shifts = torch.arange(8, device="cuda", dtype=torch.uint8)
    bits = ((data.cuda()[:, :, None] >> shifts) & 1).view(-1, 48)
    low, high = table.cuda().float()
    return torch.where(_expand(bits).view(n - 1, 384), high, low)


def select(base, sparse, x, restored, limit, stats):
    n = base[0]
    buf = io.BytesIO()
    torch.save((base, sparse), buf)
    trial = pack(x)
    reserve = torch.zeros(36, 2, 8, 64, dtype=torch.uint8)
    size = response._size(((base, trial), reserve))
    old = restored.view(-1, 4, 96).masked_fill(~side._mask(sparse[0], n - 1).cuda()[:, :, None], 0).view_as(x)
    new = unpack(trial, n) if size <= limit else old
    stats.update(original_sha256=hashlib.sha256(buf.getbuffer()).hexdigest(), trellis=size <= limit,
                 reserved_size=size, sparse_groups=len(sparse[1]), changed_rows=int((old != new).any(1).sum()),
                 projected_before=float((x - old).square().double().sum()),
                 projected_after=float((x - new).square().double().sum()))
    return trial if size <= limit else sparse


def check():
    def reference(bits):
        p = q = torch.zeros_like(bits[:, 0])
        signs = []
        for u in bits.unbind(1):
            signs.extend((u ^ q, u ^ q ^ p))
            p, q = u, p
        return torch.stack(signs, 1).bool()

    shifts = torch.arange(8, device="cuda")
    paths = ((torch.arange(256, device="cuda")[:, None] >> shifts) & 1).byte()
    signs = reference(paths)
    assert torch.equal(signs, _expand(paths))
    weights = (torch.arange(37 * 16, device="cuda").reshape(37, 16) * 17 % 31 - 15).float()
    best = (weights @ (2 * signs.float() - 1).T).amax(1)
    assert torch.equal(best, (weights * (2 * reference(_path(weights)).float() - 1)).sum(1))
    assert not _path(weights * 0).any()
    x = torch.arange(7 * 384, device="cuda").view(7, 384).float().sin()
    x[:, :3] = 1
    data, table = wire = pack(x)
    bits = ((data.cuda()[:, :, None] >> shifts) & 1).reshape(-1, 48)
    mask = reference(bits).view_as(x)
    assert torch.equal(mask, _expand(bits).view_as(x))
    for bit in (0, 1):
        selected = mask == bit
        count = selected.sum(0)
        expected = torch.where(count > 0, (x * selected).sum(0) / count.clamp_min(1), x.mean(0))
        assert torch.equal(table[bit], expected.half().cpu())
    assert torch.equal(unpack(wire, 8), torch.where(mask, table[1].cuda(), table[0].cuda()).float())
    assert (table[:, :3] == 1).all() and torch.equal(unpack(pack(x[:1]), 2), x[:1].half().float())
    sparse = (torch.zeros(4, dtype=torch.uint8), torch.empty(0, 24, dtype=torch.uint8), None)
    stats = {}
    assert select((8,), sparse, x, x, 0, stats) is sparse and not stats["trellis"]
    assert len(select((8,), sparse, x, x, stats["reserved_size"], stats)) == 2 and stats["trellis"]
    for invalid in ((data[:, :-1], table), (data, table.float()), (data, table * torch.nan), (data,)):
        try:
            unpack(invalid, 8)
        except ValueError:
            continue
        raise AssertionError("accepted malformed trellis packet")
    for bad in (torch.nan, 1e6):
        try:
            pack(x.new_full((1, 384), bad))
        except ValueError:
            continue
        raise AssertionError("accepted nonfinite input or overflowing levels")
