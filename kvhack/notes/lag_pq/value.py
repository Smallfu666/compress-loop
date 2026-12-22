import torch

from notes.lag_pq import moments, projected


STANDARD = {"lexical": 0, "v16": 16, "v48": 48, "v96": 96, "lexical48": 48}
WIDTH = {**STANDARD, **projected.WIDTH}
RANK = 192


def _quantize(x):
    step = x.abs().amax(-1, keepdim=True).clamp_min(1e-5) / 127
    return (x / step).round().clamp(-127, 127).to(torch.int8).cpu(), step.cpu()


def _restore(pair):
    data, step = pair
    return data.cuda().float() * step.cuda()


def error(frozen, blocks, source, decoded, *, raw=False):
    parts = []
    for i, block in enumerate(blocks):
        x = frozen.features(source, i, 1, None)
        y = frozen.features(decoded, i, 1, None)
        x.sub_(y)
        parts.append(x if raw else x.div_(block[4]))
    return torch.cat(parts, 1)


def fit(x, keys):
    if x.shape != (len(keys), 36864) or keys.dtype != torch.int16:
        raise ValueError("bad residual calibration shape")
    _, s, v = torch.svd_lowrank(x, q=RANK + 24, niter=2)
    basis = _quantize(v[:, :RANK].T.contiguous().view(RANK, 288, 128))
    z = x @ _restore(basis).flatten(1).T
    labels, index, count = torch.unique(keys.long(), return_inverse=True, return_counts=True)
    sums = z.new_zeros(len(labels), RANK).index_add_(0, index, z)
    keep = count >= 2
    means = sums[keep] / (count[keep, None] + 2)
    energy = float(s[:RANK].square().sum() / x.square().sum())
    return (basis, labels[keep].short().cpu(), _quantize(means)), energy


def load(asset):
    basis, labels, means = asset
    u = _restore(basis).flatten(1)
    table = _restore(means)
    if (u.shape != (RANK, 36864) or labels.dtype != torch.int16 or not len(labels)
            or labels.ndim != 1 or not (labels[1:] > labels[:-1]).all()
            or table.shape != (len(labels), RANK) or not torch.isfinite(table).all()
            or not torch.isfinite(u).all()):
        raise ValueError("invalid value predictor")
    return u, u, labels.cuda().long(), table


def lookup(keys, labels, table):
    ids = keys.to(device=labels.device, dtype=torch.long)
    pos = torch.searchsorted(labels, ids).clamp_max(len(labels) - 1)
    return table[pos] * (labels[pos] == ids)[:, None]


def encode(frozen, codec, model, name, source, base, wire, packed, scores, budget):
    width = WIDTH[name]
    m = base[0] - 1
    code = None
    if width:
        blank = torch.zeros(m, width // 4, dtype=torch.uint8), torch.zeros(4, width, dtype=torch.float16)
        wire = moments.reserve(base, wire, packed, scores, budget, blank)
        u, _, labels, table = model
        restored = codec._restore((base, wire))
        z = error(frozen, codec.blocks, source, restored, raw=name in projected.WIDTH) @ u[:width].T
        if name == "lexical48":
            z -= lookup(base[3][0], labels, table)[:, :width]
        code = frozen.Frozen.pack(z)
    codec.last_stats.update(side_groups=len(wire[1]), value_bytes=0 if code is None else sum(t.nbytes for t in code))
    return (base, wire), code


def apply(frozen, blocks, model, name, decoded, keys, code):
    width = WIDTH[name]
    _, u, labels, table = model
    z = lookup(keys, labels, table) if name in ("lexical", "lexical48") else None
    if width:
        data, levels = code
        if (data.shape != (len(keys), width // 4) or data.dtype != torch.uint8
                or levels.shape != (4, width) or levels.dtype != torch.float16
                or not torch.isfinite(levels).all()):
            raise ValueError("invalid value coefficients")
        extra = frozen.Frozen.unpack(code)
        if z is None:
            z = extra
        else:
            z[:, :width] += extra
    elif code is not None:
        raise ValueError("unexpected value coefficients")
    parts = (z @ basis for basis in u[:z.size(1)].split(18432, 1))
    return add(blocks, decoded, parts, raw=name in projected.WIDTH)


def add(blocks, decoded, parts, *, raw=False):
    for i, (block, diff) in enumerate(zip(blocks, parts, strict=True)):
        if not raw:
            diff.mul_(block[4])
        diff = diff.view(len(diff), 18, 8, 128)
        for layer in range(18):
            value = decoded[18 * i + layer][1][0, :, 1:]
            value.copy_(value.float() + diff[:, layer].transpose(0, 1))
    return decoded


def check(frozen):
    labels = torch.tensor([-20, 0, 9], device="cuda")
    table = torch.tensor([[3., 1.], [2., -1.], [8., 0.]], device="cuda")
    keys = torch.tensor([-21, -20, -1, 0, 8, 9, 10], dtype=torch.int16)
    out = lookup(keys, labels, table)
    assert torch.equal(out[1::2], table) and not out[::2].any()
    for width in (16, 48, 96):
        x = torch.tensor([-2., -1., 1., 2.], device="cuda")[:, None].expand(-1, width)
        wire = frozen.Frozen.pack(x)
        assert sum(t.nbytes for t in wire) == 9 * width
        assert torch.equal(frozen.Frozen.unpack(wire), x)
