import torch


TABLE = 4096
COST = TABLE + 512


def predict(x, index, slope):
    if (not isinstance(index, torch.Tensor) or not isinstance(slope, torch.Tensor)
            or index.device.type != "cpu" or slope.device.type != "cpu"
            or index.dtype != torch.int16 or slope.dtype != torch.float16
            or index.shape != (1024,) or slope.shape != (1024,)
            or not index.is_contiguous() or not slope.is_contiguous()
            or not ((index >= 0) & (index < x.size(1))).all()
            or not torch.isfinite(slope).all() or not slope.any()
            or (index[slope == 0] != 0).any()):
        raise ValueError("invalid sparse lift table")
    return x.index_select(1, index.to(x.device, torch.long)) * slope.to(x)


def select(keys, values):
    norm = keys.square().sum(0)
    cross = keys.T @ values
    norm.masked_fill_(norm == 0, float("inf"))
    index = (cross.square() / norm[:, None]).argmax(0)
    slope = (cross.gather(0, index[None])[0] / norm[index]).half()
    slope.masked_fill_(~torch.isfinite(slope), 0)
    return index, slope


def fit(x, z, coarse, budget, stats):
    # Select in full precision, then measure the residual with the transmitted slope.
    values = z.double()
    index, slope = select(x.double(), values)
    residual = z - x.index_select(1, index) * slope.float()
    energy = values.square().sum(0)
    error = residual.double().square().sum(0)
    keep = error < energy
    slope.masked_fill_(~keep, 0)
    error = torch.where(keep, error, energy)
    floor = (z - coarse).double().square().sum().div(1024).clamp_min(1e-30)
    bits = float((energy.maximum(floor) / error.maximum(floor)).log2().sum() * (len(z) / 2))
    stats.update(lift_bits=bits, lift_edges=0, lift_bytes=0,
                 lift_energy=float(energy.sum()), lift_remaining=float(energy.sum()))
    if bits <= 8 * COST or budget - COST < 8192:
        return z, None
    index.masked_fill_(slope == 0, 0)
    table = index.short().cpu(), slope.cpu()
    residual = z - predict(x, *table)
    stats.update(lift_remaining=float(error.sum()), lift_edges=int(slope.count_nonzero()), lift_bytes=TABLE)
    return residual, table


def check():
    x = torch.zeros(257, 2048, device="cuda")
    z = x.new_zeros(257, 1024)
    stats = {}
    assert fit(x, z, z, 20000, stats)[1] is None
    x[:, 3] = x[:, 7] = 1
    z[0, 0], z[1, 0] = 1, -1
    assert fit(x, z, z, 20000, stats)[1] is None
    z[:, 1:65] = -2
    z[:, 65] = 70000
    coarse = z.clone()
    coarse[:, 1:65] += 0.125
    assert fit(x, z, coarse, COST + 8191, stats)[1] is None
    residual, (idx, a) = fit(x, z, coarse, COST + 8192, stats)
    assert stats["lift_edges"] == 64 and (idx[1:65] == 3).all() and (a[1:65] == -2).all()
    assert not a[65] and idx.nbytes + a.nbytes == TABLE
    assert torch.equal(residual + predict(x, idx, a), z)
    assert not residual[:, 1:65].any()
    z[:, 1] = 1 / 3
    residual, (idx, a) = fit(x, z, coarse, 20000, stats)
    assert a[1] == torch.tensor(1 / 3, dtype=torch.float16)
    assert torch.equal(residual, z - predict(x, idx, a))
    for i, s in ((idx.int(), a), (idx[:-1], a), (idx, a.float()), (idx, a[:-1]),
                 (idx - 1, a), (idx + 2048, a), (idx, a * float("inf")), (idx, a * 0)):
        try:
            predict(x, i, s)
        except ValueError:
            continue
        raise AssertionError("accepted corrupt sparse lift")
