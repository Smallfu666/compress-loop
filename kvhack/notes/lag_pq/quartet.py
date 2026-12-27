import torch

from notes.lag_pq import entropy, pairing
from solutions.latent_residual import _pack, _rotate, _tree


def _neighbors(edges, pairs):
    return any((i - 1, j - 1) in pairs or (i + 1, j + 1) in pairs for i, j in edges)


def _pairs(rows):
    return {tuple(sorted(pair)) for pair in zip(rows[::2], rows[1::2])}


def _layout(order, sizes):
    live, blocks = set(), []
    offset = 0
    for size in sizes:
        live.update(_pairs(order[offset:offset + size]))
        blocks.extend(range(offset, offset + size - 3, 4))
        offset += size
    return live, [i for i in blocks if not _neighbors(_pairs(order[i:i + 4]), live)]


def _choose(order, live, starts, gains):
    changes = []
    for i, scores in zip(starts, gains, strict=True):
        a, b, c, d = order[i:i + 4]
        old = _pairs((a, b, c, d))
        live.difference_update(old)
        choices = ((a, c, b, d), (a, d, b, c))
        for k in sorted((0, 1), key=lambda k: -scores[k][0] * scores[k][1]):
            if min(scores[k]) <= 0:
                continue
            new = _pairs(choices[k])
            if _neighbors(new, live) or _neighbors(new, new):
                continue
            order[i:i + 4] = choices[k]
            changes.append((i, k, *scores[k]))
            live.update(new)
            break
        else:
            live.update(old)
    return changes


def _rotate_three(rows, second):
    # Write back to physical rows b,c,d, regardless of the new leaf order.
    x, a, y = rows.unbind(1)
    b, c = (x + y) * 2**-.5, (x - y) * 2**-.5
    if second:
        return torch.stack((c, (a - b) * 2**-.5, (a + b) * 2**-.5), 1)
    return torch.stack((b, (a + c) * 2**-.5, (a - c) * 2**-.5), 1)


def _indices(q, groups):
    return (q + 127).masked_fill(q.abs() > 127, 255).long() + groups * 256


def _gains(target, step, rows):
    groups = torch.arange(target.size(1), device=target.device) // 8
    counts = torch.bincount(_indices((target / step).round(), groups).flatten(),
                            minlength=target.size(1) * 32)
    bits = -(counts.double() / (len(target) * 8)).log2()
    bits[255::256] = torch.inf

    def costs(z):
        scaled = z / step
        q = scaled.round()
        error = (scaled - q).double().square().sum((1, 2))
        rate = bits[_indices(q, groups)].sum((1, 2))
        return torch.stack((error, rate), 1)

    gains = []
    for batch in rows.split(256):
        z = target[batch]
        old = costs(z)
        diffs = torch.stack([old - costs(_rotate_three(z, k)) for k in (0, 1)], 1)
        tolerance = 32 * torch.finfo(old.dtype).eps * old.abs().clamp_min(1)
        valid = torch.isfinite(diffs).all(2) & (diffs > tolerance[:, None]).all(2)
        gains.extend(diffs.masked_fill(~valid[:, :, None], 0).tolist())
    return gains


def match(order, sizes, codes, target, step, packet, stats):
    original = order.tolist()
    live, starts = _layout(original, sizes.tolist())
    stats.update(eligible=len(starts), proposed=0, switched=0, error_saved=0., bits_saved=0.,
                 original_paid=entropy.size(packet), trial_paid=entropy.size(packet))
    if not starts:
        return packet
    rows = torch.tensor([original[i + 1:i + 4] for i in starts], device=target.device)
    trial_order = original.copy()
    changes = _choose(trial_order, live, starts, _gains(target, step, rows))
    stats["proposed"] = len(changes)
    if not changes:
        return packet
    selected = [torch.tensor([original[i + 1:i + 4] for i, k, *_ in changes if k == choice],
                             device=target.device, dtype=torch.long) for choice in (0, 1)]
    trial = target.clone()
    for k, indices in enumerate(selected):
        if len(indices):
            trial[indices] = _rotate_three(target[indices], k)
    plain = _pack((trial / step).round().int())
    stats["trial_plain"] = entropy.size(plain)
    candidate = entropy.repack(trial, plain, step)
    stats["trial_paid"] = entropy.size(candidate)
    if entropy.size(candidate) > entropy.size(packet):
        return packet
    for _, v, _ in codes:
        for k, indices in enumerate(selected):
            if len(indices):
                v[indices] = _rotate_three(v[indices], k)
    order.copy_(order.new_tensor(trial_order))
    stats.update(switched=len(changes), error_saved=sum(x[2] for x in changes),
                 bits_saved=sum(x[3] for x in changes))
    return candidate


def check():
    assert _layout([0, 1, 2, 3, 4, 5], [3, 3])[1] == []
    assert _layout([0, 2, 4, 6, 1, 3, 5, 7], [4, 4])[1] == []
    order = [0, 2, 4, 6, 1, 5, 3, 7]
    live, starts = _layout(order, [4, 4])
    assert starts == [0, 4]
    assert _choose(order, live, starts, [[(0, 0), (1, 1)]] * 2) == [(0, 1, 1, 1)]
    assert order == [0, 6, 2, 4, 1, 5, 3, 7]
    assert not _neighbors(live, live)
    # The first four leaves share a parent with a partial tail. Other groups stay aligned.
    order = [0, 3, 6, 9, 10, 1, 11, 2, 12, 4, 5, 7, 8]
    sizes = [5, 2, 2, 2, 2]
    x = torch.eye(len(order), device="cuda")
    for k, choice in enumerate(((0, 6, 3, 9), (0, 9, 3, 6))):
        def forward(perm):
            _, plan = _tree(perm, sizes, "cuda")
            plan += pairing.aligned(plan, "aligned_pair")
            z = x.clone()
            _rotate(z, plan)
            return z, plan

        z, _ = forward(order)
        expected, plan = forward(list(choice) + order[4:])
        idx = [3, 6, 9]
        z[idx] = _rotate_three(z[idx][None], k)[0]
        torch.testing.assert_close(z, expected)
        _rotate(z, reversed(plan))
        torch.testing.assert_close(z, x)

    z = torch.zeros(4, 2048, device="cuda")
    rows = torch.tensor([[1, 2, 3]], device=z.device)
    assert _gains(z, 1., rows) == [[[0., 0.], [0., 0.]]]
    z[1, 0] = z[3, 0] = .75 * 2**-.5
    z[2, 0] = .8
    first, second = _gains(z, 1., rows)[0]
    assert first == [0., 0.] and second[0] > .45 and second[1] > 0
    order = torch.arange(4, dtype=torch.int16)
    sizes = order.new_tensor([4])
    v = z.clone()
    codes = [(z, v, None)]
    stats = {}
    empty = dict.fromkeys(("h", "t", "w"), torch.empty(0))
    assert match(order, sizes, codes, z, 1., empty, stats) is empty
    assert stats["proposed"] == 1 and not stats["switched"]
    assert order.tolist() == [0, 1, 2, 3] and torch.equal(v, z)
    room = dict(empty, h=torch.empty(stats["trial_paid"], dtype=torch.uint8))
    packed = match(order, sizes, codes, z, 1., room, stats)
    assert stats["switched"] == 1 and order.tolist() == [0, 3, 1, 2]
    torch.testing.assert_close(v[rows], _rotate_three(z[rows], True))
    assert torch.equal(entropy.decode(packed, 1., 4), v.round())
    z[1:, 0] = 1.35
    unseen = _indices(torch.tensor([-1., 128., -128.], device=z.device), 0)
    assert unseen.tolist() == [126, 255, 255]
    assert _gains(z, 1., rows) == [[[0., 0.], [0., 0.]]]
