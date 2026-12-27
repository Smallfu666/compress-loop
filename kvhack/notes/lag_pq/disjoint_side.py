import hashlib
import io
from itertools import combinations, product

import torch

from notes.lag_pq import response, side


def _valid(groups):
    support = [{entry[0] for entry in group} for group in groups]
    conflicts = [(1 << i) | (1 << j) for i, j in combinations(range(4), 2) if support[i] & support[j]]
    return torch.tensor([all(mask & pair != pair for pair in conflicts) for mask in range(16)])


def _codes(bits):
    return (bits.long() << torch.arange(4)).sum(1)


def unpack(mask, groups, m):
    if mask.shape != ((m + 1) // 2,) or not mask.is_contiguous():
        raise ValueError("invalid disjoint side bitmap")
    selected = side._mask(mask, m)
    if not _valid(groups)[_codes(selected)].all():
        raise ValueError("overlapping side destinations")
    return selected.flatten().nonzero().flatten().int()


def _plan(gains, paid, locked, valid):
    # Ordered support intervals are claw-free. Alternating path exchange makes best gain concave in count.
    masks = torch.arange(16)
    bits = ((masks[:, None] >> torch.arange(4)) & 1).bool()
    blocked = _codes(paid | locked | (gains <= 0))
    allowed = valid[_codes(locked)[:, None] | masks] & ((blocked[:, None] & masks) == 0)
    scores = (gains @ bits.double().T).masked_fill(~allowed, -torch.inf)
    best, choices = [], []
    for k in range(5):
        candidates = masks[bits.sum(1) == k]
        value, index = scores[:, candidates].max(1)
        best.append(value)
        choices.append(candidates[index])
    curve = torch.stack(best, 1)
    marginal = curve.diff().masked_fill(~curve[:, 1:].isfinite(), -torch.inf)
    if (marginal[:, 1:] > marginal[:, :-1] + 1e-10).any():
        raise ValueError("inconsistent disjoint gain curve")
    marginal = marginal.cummin(1).values.flatten()
    order = marginal.argsort(descending=True, stable=True)
    return bits, torch.stack(choices, 1), order[marginal[order] > 0] // 4


def _pack(selected):
    codes = _codes(selected).byte()
    mask = codes[::2].clone()
    mask[:len(codes) // 2] |= codes[1::2] << 4
    return mask


def _fingerprint(packet):
    buf = io.BytesIO()
    torch.save(packet, buf)
    return buf.tell(), hashlib.sha256(buf.getbuffer()).hexdigest()


def extend(groups, first, limit, paid, gains, payloads, stats):
    size, digest = _fingerprint(first)
    stats.update(first_wire=size, first_sha256=digest, packed_sha256=digest,
                 extras=0, beside=0, fresh=0, extra_gain=0., single_gain=0.)
    m = len(paid)
    if len(first) == 2:
        return first
    ids, records = first[2]
    s = len(ids)
    locked = torch.zeros_like(paid)
    locked.view(-1)[ids.long()] = True
    bits, choices, order = _plan(gains, paid, locked, _valid(groups))
    cap = min(size, limit)
    lo, hi = 0, len(order)
    mask = torch.zeros((m + 1) // 2, dtype=torch.uint8)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        trial = (*first[:2], (mask, records.new_zeros((s + mid, 14))))
        if response._size(trial) <= cap:
            lo = mid
        else:
            hi = mid - 1
    if not lo:
        return first
    counts = torch.bincount(order[:lo], minlength=m)
    extra = bits[choices[torch.arange(m), counts]]
    selected = locked | extra
    data = payloads[selected]
    packet = (*first[:2], (_pack(selected), data))
    actual, wire = _fingerprint(packet)
    positions = selected.flatten().long().cumsum(0)[ids.long()] - 1
    if (actual > cap or len(data) != s + lo or not torch.equal(data[positions], records)
            or not torch.equal(unpack(packet[2][0], groups, m).long(), selected.flatten().nonzero().flatten())):
        raise ValueError("disjoint packet differs from allocation")
    occupied = locked.any(1)
    singles = gains.masked_fill(paid, 0).max(1).values[~occupied].clamp_min(0)
    gain = float(gains[extra].sum())
    control = float(singles.sort(descending=True).values[:lo].sum())
    if gain + 1e-8 < control:
        raise ValueError("disjoint gain below single-row control")
    stats.update(packed_sha256=wire, extras=lo, beside=int(counts[occupied].sum()),
                 fresh=int((counts[~occupied] > 0).sum()), extra_gain=gain, single_gain=control)
    return packet


def check():
    # A-B-C path: best singleton B must be replaced by A+C at cardinality two.
    groups = [[(a,) for a in dest] for dest in ((0,), (0, 1), (1,), (2,))]
    valid = _valid(groups)
    gains = torch.tensor([[4., 7., 4., 0.], [1., 3., 1., 2.], [1., 1., 0., 0.]], dtype=torch.float64)
    paid = torch.zeros_like(gains, dtype=torch.bool)
    paid[2, 1] = True
    locked = torch.zeros_like(paid)
    locked[1, 1] = True
    bits, choices, order = _plan(gains, paid, locked, valid)
    assert choices[0, :3].tolist() == [0, 2, 5] and order.tolist() == [0, 1, 0, 2]
    options = [b for b in product(range(16), repeat=3)
               if all(valid[x | y] and not x & z for x, y, z in zip(b, (0, 2, 0), (0, 2, 2)))]
    for budget in range(6):
        count = torch.bincount(order[:budget], minlength=3)
        chosen = bits[choices[torch.arange(3), count]]
        expected = max(float(gains[bits[list(b)]].sum()) for b in options if sum(x.bit_count() for x in b) <= budget)
        assert float(gains[chosen].sum()) == expected
    m = 131
    payloads = torch.zeros(m, 4, 14, dtype=torch.uint8)
    payloads[:, :, 1] = 60
    payloads[:, :, 2] = torch.arange(4)
    paid = torch.zeros(m, 4, dtype=torch.bool)
    gains = torch.ones(m, 4, dtype=torch.float64)
    ids = torch.arange(m, dtype=torch.int32) * 4
    first = (None, None, (ids, payloads[:, 0].clone()))
    stats = {}
    for count in (0, 1):
        small = (None, None, (ids[:count].clone(), payloads[:count, 0].clone())) if count else first[:2]
        assert extend(groups, small, 8192, paid, gains, payloads, stats) is small
    assert extend(groups, first, 1, paid, gains, payloads, stats) is first
    assert extend(groups, first, 8192, ~paid, gains, payloads, stats) is first
    mask, data = extend(groups, first, 8192, paid, gains, payloads, stats)[2]
    assert stats["extras"] == stats["beside"] > 0 and stats["fresh"] == 0
    assert torch.equal(unpack(mask, groups, m) % 4, data[:, 2].int())
    sizes = [response._size((None, None, (mask, data.new_zeros((i, 14))))) for i in range(m, m + 65)]
    assert sizes == sorted(sizes) and sizes[len(data) - m] <= stats["first_wire"] < sizes[len(data) - m + 1]
    for bad in (mask[:-1], mask | 3, mask | 128):
        try:
            unpack(bad, groups, m)
        except ValueError:
            continue
        raise AssertionError("accepted invalid disjoint mask")
