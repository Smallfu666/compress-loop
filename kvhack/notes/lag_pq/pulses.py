from itertools import combinations, product

import torch

from notes.lag_pq import entropy


GROUPS = 187


def _dictionary():
    rows = []
    for count in range(3):
        for indices in combinations(range(11), count):
            for signs in product((1, -1), repeat=count):
                row = [0] * 11
                for i, sign in zip(indices, signs):
                    row[i] = sign
                rows.append(row)
    return torch.tensor(rows, dtype=torch.float32, device="cuda")


def _apply(coarse, step, code):
    if (not isinstance(code, torch.Tensor) or code.device.type != "cpu" or code.dtype != torch.uint8
            or code.ndim != 2 or not code.is_contiguous() or code.size(1) != len(coarse) + 1
            or not 1 <= len(code) <= GROUPS):
        raise ValueError("invalid pulse matrix")
    groups, labels = code[:, 0], code[:, 1:]
    if (groups.max() >= GROUPS or len(groups.unique()) != len(groups)
            or labels.max() >= 243 or not labels.any(1).all()):
        raise ValueError("invalid pulse groups or labels")
    cols = groups.to("cuda", torch.long)[:, None] + GROUPS * torch.arange(11, device="cuda")
    cols = cols.flatten()
    update = _dictionary()[labels.to("cuda", torch.long).T].flatten(1) * (step / 3)
    padded = torch.nn.functional.pad(coarse, (0, GROUPS * 11 - 2048))
    original = padded.index_select(1, cols)
    if ((update != 0) & (original != 0)).any() or update[:, cols >= 2048].any():
        raise ValueError("pulse on nonzero or padded key")
    padded.index_copy_(1, cols, original + update)
    return padded[:, :2048].contiguous()


def decode(packet, delta, m):
    if "plane" in packet or not isinstance(delta, (float, tuple)):
        raise ValueError("invalid pulse packet")
    if isinstance(delta, float):
        return entropy.decode(packet, delta, m)
    if (not isinstance(delta, tuple) or len(delta) != 2 or not isinstance(delta[0], float)
            or "bands" not in packet):
        raise ValueError("invalid key pulse stream")
    step, code = delta
    return _apply(entropy.decode(packet, step, m), step, code)


def _pack(x, coarse, step, limit):
    if limit <= 0:
        return None
    t = x.new_tensor(step / 3)
    magnitude = x.abs().masked_fill((coarse != 0) | (x.abs() < t), 0)
    groups = torch.nn.functional.pad(magnitude, (0, GROUPS * 11 - 2048)).view(len(x), 11, GROUPS)
    first, a = groups.max(1)
    groups.scatter_(1, a[:, None], 0.)
    second, b = groups.max(1)
    count = (first > 0).int() + (second > 0).int()
    gain = t.double() * (2 * (first.double() + second.double()) - t.double() * count)
    scores = gain.sum(0)
    ids = scores.argsort(descending=True, stable=True)[:limit]
    ids = ids[scores[ids] > 0]
    if not len(ids):
        return None
    a, b = a[:, ids], b[:, ids]
    pair = second[:, ids] > 0
    p = torch.where(pair, torch.minimum(a, b), a)
    q = torch.where(pair, torch.maximum(a, b), 0)
    neg_p = x.gather(1, ids + GROUPS * p) < 0
    neg_q = x.gather(1, ids + GROUPS * q) < 0
    # There are 10 + 9 + ... + (11 - p) pairs before the first pair starting at p.
    rank = p * (21 - p) // 2 + q - p - 1
    labels = torch.where(pair, 23 + 4 * rank + 2 * neg_p + neg_q, 1 + 2 * p + neg_p)
    labels.masked_fill_(first[:, ids] == 0, 0)
    return torch.cat((ids[:, None], labels.T), 1).byte().cpu()


def refine(x, packet, step, coarse, paid, stats):
    base = entropy.size(packet)
    code = _pack(x, coarse, step, (paid - base - 1024) // (len(x) + 1))
    before = float((x - coarse).square().sum(dtype=torch.float64))
    stats.update(pulse_plain=paid, pulse_base=base, pulse_bytes=0, pulse_groups=0, pulse_singles=0,
                 pulse_doubles=0, pulse_changes=0, pulse_before=before, pulse_after=before)
    if code is None:
        return step, coarse
    delta = step, code
    received = decode(packet, delta, len(x))
    changed = received != coarse
    assert not (changed & ((coarse != 0) | (received.sign() != x.sign()) | (received.abs() > x.abs()))).any()
    labels = code[:, 1:]
    doubles = int((labels >= 23).sum())
    singles = int((labels != 0).sum()) - doubles
    after = float((x - received).square().sum(dtype=torch.float64))
    assert int(changed.sum()) == singles + 2 * doubles and after < before
    assert base + code.nbytes + 1024 <= paid
    stats.update(pulse_groups=len(code), pulse_singles=singles, pulse_doubles=doubles, pulse_bytes=code.nbytes,
                 pulse_changes=singles + 2 * doubles, pulse_after=after)
    return delta, received


def check():
    book = _dictionary()
    assert book.shape == (243, 11) and len(book.unique(dim=0)) == 243
    x = book.new_zeros(243, 2048)
    x[:, ::GROUPS] = book
    zero = torch.zeros_like(x)
    code = _pack(x, zero, 3., 1)
    assert code[0].tolist() == [0, *range(243)] and torch.equal(_apply(zero, 3., code), x)
    assert _pack(x, zero, 3., 0) is None and _pack(zero, zero, 3., 1) is None
    tied = x[:3].clone().zero_()
    tied[0, ::GROUPS] = -1.
    tied[1, :3] = tied.new_tensor([.9999, -0., 1.])
    tied[2, -1] = 1.25
    selected = _pack(tied, torch.zeros_like(tied), 3., 187)
    assert selected.tolist() == [[0, 26, 0, 0], [177, 0, 0, 21], [2, 0, 1, 0]]
    assert _pack(tied, tied.round(), 3., 1) is None
    for invalid in (code.float(), code[:, :-1], code[:0], code.expand(2, -1).clone(),
                    code * 0, code.clone().index_fill_(1, torch.tensor([0]), 187),
                    code.clone().index_fill_(1, torch.tensor([0]), 178),
                    *(code.clone().index_fill_(1, torch.tensor([1]), i) for i in range(243, 256))):
        try:
            _apply(zero, 3., invalid)
        except ValueError:
            continue
        raise AssertionError("accepted malformed key pulses")
    try:
        _apply(x, 3., code)
    except ValueError:
        return
    raise AssertionError("overwrote a nonzero key")
