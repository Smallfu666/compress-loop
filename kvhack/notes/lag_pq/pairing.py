import torch

from solutions.latent_residual import _rotate, _tree


PROFILES = ("same_token", "single_tree", "spatial_tree")


def partition(x, order, lengths):
    groups = lengths.tolist()
    indices = order.to(device=x.device, dtype=torch.long)
    while max(groups) > 2:
        sizes = torch.tensor(groups, device=x.device)
        ids = torch.repeat_interleave(sizes, output_size=len(indices))
        rows = x[indices]
        low = torch.segment_reduce(rows, "min", lengths=sizes)
        high = torch.segment_reduce(rows, "max", lengths=sizes)
        axis = (high - low).argmax(1)
        values = rows[torch.arange(len(rows), device=x.device), axis[ids]]
        sort = values.argsort(stable=True)
        indices = indices[sort[ids[sort].argsort(stable=True)]]
        children = []
        for size in groups:
            if size <= 2:
                children.append(size)
            else:
                left = 1 << ((size - 1).bit_length() - 1)
                children.extend((left, size - left))
        groups = children
    return indices.to(device="cpu", dtype=order.dtype)


def arrange(name, codes, h, order, sizes):
    if name not in PROFILES:
        raise ValueError("invalid pairing profile")
    if name != "same_token":
        sizes = sizes.new_tensor([len(order)])
    if name != "single_tree":
        x = torch.cat([z for k, v, _ in codes for z in (k, v)], 1) - h
        order = partition(x, order, sizes)
    return order, sizes


def energy(codes, roots, plan):
    x = torch.cat([z for k, v, _ in codes for z in (k, v)], 1)
    row_energy = x.square().sum(1)
    total = row_energy.sum().clamp_min(1e-12)
    row_energy[roots] = 0
    finest = float(row_energy[plan[0][1]].sum() / total) if plan else 0.
    return dict(detail_count=len(x) - len(roots), detail_fraction=float(row_energy.sum() / total),
                finest_fraction=finest, mean_abs=float(x.abs().mean()))


def check():
    x = torch.tensor([7., 1., 9., 3., 5., -2., -8., 1.], device="cuda")[:, None]
    order = torch.arange(8, dtype=torch.int16)
    sizes = torch.tensor([5, 3], dtype=torch.int16)
    perm = partition(x, order, sizes)
    assert perm.tolist() == [1, 3, 4, 0, 2, 6, 5, 7]
    assert torch.equal(partition(x * 0, order, sizes), order)
    assert torch.equal(partition(x, order, torch.ones_like(order)), order)
    for lengths in (sizes, sizes.new_tensor([len(x)])):
        perm = partition(x, order, lengths)
        roots, plan = _tree(perm.tolist(), lengths.tolist(), x.device)
        y = x.clone()
        _rotate(y, plan)
        assert len(roots) == len(lengths)
        torch.testing.assert_close(y.square().sum(), x.square().sum())
        data = energy([(y, y, None)], roots, plan)
        assert 0 <= data["finest_fraction"] <= data["detail_fraction"] + 1e-6
        assert abs(data["mean_abs"] - float(y.abs().mean())) < 1e-5
        _rotate(y, reversed(plan))
        torch.testing.assert_close(x, y)
