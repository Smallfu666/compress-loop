import hashlib
import io
import math
import time

import torch

from notes.lag_pq import distill, omitted_side, response, signs


def apply(cache, patch):
    if not isinstance(patch, tuple) or len(patch) != 2:
        raise ValueError("invalid paired patch")
    ids, data = patch
    for x, dtype in ((ids, torch.int32), (data, torch.uint8)):
        if (not isinstance(x, torch.Tensor) or x.device.type != "cpu" or x.dtype != dtype
                or not x.is_contiguous() or x.untyped_storage().nbytes() != x.numel() * x.element_size()):
            raise ValueError("expected compact paired buffers")
    if (ids.ndim != 1 or not len(ids) or data.shape != (len(ids), 2, 18)
            or (ids[1:] <= ids[:-1]).any() or ids.data_ptr() == data.data_ptr()):
        raise ValueError("invalid paired rows")
    scales = data[:, :, :2].contiguous().view(torch.float16)
    if not (scales.isfinite() & (scales > 0)).all():
        raise ValueError("invalid paired amplitudes")
    result = [(k.clone(), v.clone()) for k, v in cache]
    signs.apply([(v, k) for k, v in result], (ids, data[:, 0].contiguous()), require_change=True)
    return signs.apply(result, (ids, data[:, 1].contiguous()), require_change=True)


def _loss(model, cache, tokens, teacher):
    actual = distill._log_probs(model, cache, tokens, track_cache=True)[0]
    loss = distill._kl(teacher, actual)
    if not loss.isfinite():
        raise ValueError("nonfinite paired KL")
    return loss


@torch.enable_grad()
def _gradient(model, cache, tokens, teacher):
    leaves = [(k.detach().requires_grad_(), v.detach().requires_grad_()) for k, v in cache]
    loss = _loss(model, leaves, tokens, teacher)
    grads = torch.autograd.grad(loss, [x for pair in leaves for x in pair])
    peaks = torch.stack([g.abs().amax() for g in grads]).reshape(-1, 2).amax(0)
    if not (peaks.isfinite() & (peaks > 0)).all():
        raise ValueError("missing or nonfinite K/V gradients")
    return float(loss.detach()), list(zip(grads[::2], grads[1::2], strict=True))


def _terms(src, old, grad):
    old = old.float()
    err = src.float() - old
    scale = err.abs().mean(-1, keepdim=True).half().float()
    move = (old + torch.where(err >= 0, scale, -scale)).bfloat16().float() - old
    gain = (move * (2 * err - move)).sum(-1, dtype=torch.float64)
    dot = -(move * grad.float()).sum(-1, dtype=torch.float64)
    return torch.stack((dot, gain, scale.squeeze(-1)), -1)


def _rank(terms):
    if not terms.isfinite().all():
        raise ValueError("nonfinite paired score")
    gains = terms[:, :, 0].sum(1)
    eligible = (terms[:, :, 1] > 0).all(1) & (gains > 0)
    ids = eligible.nonzero().flatten()
    return ids[gains[ids].argsort(descending=True, stable=True)]


def _rows(cache, ids):
    width = cache[0][0].size(2) - 65
    index, order = ids.sort()
    counts = torch.bincount(index // (8 * width), minlength=len(cache)).tolist()
    rows = []
    for pair, group in zip(cache, index.split(counts), strict=True):
        if len(group):
            at = (0, group // width % 8, group % width + 1)
            rows.append(torch.stack([x[at] for x in pair], 1))
    return torch.cat(rows)[order.argsort()]


def _exchange(a, b, ids, m):
    c = a - b
    tau = c[:m].sum()
    size = min(m // 2, len(a) - m)
    inside = ids[:m].argsort()
    outside = ids[m:].argsort() + m
    drop = inside[b[inside].argsort(stable=True)[:size]]
    add = outside[b[outside].argsort(stable=True, descending=True)[:size]]

    def delta(x):
        return torch.cat((x.new_zeros(1), (x[add] - x[drop]).cumsum(0)))

    linear = delta(b)
    predicted = linear - delta(c).square() / (2 * tau) if tau > 0 else linear.new_zeros(size + 1)
    if not predicted.isfinite().all() or not linear.isfinite().all():
        raise ValueError("nonfinite exchange gain")
    k = int(predicted.argmax())
    return drop, add, k, int(linear.argmax()), float(tau), float(predicted[k])


def _choose(base, paid, trial):
    if trial is not None and trial < min(base, paid):
        return "T"
    return "S" if paid < base else "B"


def _wire(packet):
    buf = io.BytesIO()
    torch.save(packet, buf)
    return buf.tell(), hashlib.sha256(buf.getbuffer()).hexdigest()


def repair(original, base, packet, limit, stats, model, tokens, suffix):
    times = {}
    start = time.perf_counter()

    def mark(name):
        nonlocal start
        torch.cuda.synchronize()
        now = time.perf_counter()
        times[name] = now - start
        start = now

    stats.update(sent="B", paid=0, paired_rows=0, swaps=0, proposed_swaps=0, linear_swaps=0,
                 wire_sha256=stats["inner_sha256"], stage_seconds=times)
    target = distill._log_probs(model, original, tokens)[0]
    mark("teacher")
    before, grads = _gradient(model, base, tokens, target)
    mark("gradient0")
    layers = []
    for src, dst, grad in zip(original, base, grads, strict=True):
        layers.append(torch.stack([_terms(x[0, :, 1:-64], y[0, :, 1:-64], g[0, :, 1:-64])
                                   for x, y, g in zip(src, dst, grad, strict=True)], 2))
    terms = torch.stack(layers).reshape(-1, 2, 3)
    ranked = _rank(terms)
    # Only the shapes affect the two new storages in torch.save.
    upper = min(len(ranked), limit // 40)
    trial = omitted_side._allocate(packet, ranked[:upper].int().cpu(), torch.zeros(upper, 2, 18, dtype=torch.uint8), limit)
    m = len(trial[2][0]) if len(trial) == 3 else 0
    stats.update(eligible=len(ranked), paid=m, kl_base=before)
    if not m:
        mark("ranking")
        return packet
    ids = ranked[:2 * m]
    old = _rows(base, ids).float()
    error = _rows(original, ids).float() - old
    data = signs.pack(error.flatten(0, 1)).view(-1, 2, 18)
    residual = signs.unpack(data.view(-1, 18)).view_as(old)
    move = (old + residual).bfloat16().float() - old
    joint = terms[ids]
    assert torch.equal(residual.abs()[:, :, 0].double(), joint[:, :, 2])
    scale = joint[:, :, 2:].float()
    assert torch.equal(residual, torch.where(error >= 0, scale, -scale))
    assert torch.equal((move * (2 * error - move)).sum(-1, dtype=torch.float64), joint[:, :, 1])
    assert torch.equal(-(move * _rows(grads, ids).float()).sum(-1, dtype=torch.float64), joint[:, :, 0])
    del grads, layers, terms
    a = joint[:, :, 0].sum(1)
    paid = torch.arange(m, device=ids.device)
    cost = response._size(trial)
    mark("ranking")

    def packed(choice):
        indices, order = ids[choice].sort()
        patch = indices.int().cpu(), data[choice[order].cpu()]
        wire = (*packet, patch)
        size, digest = _wire(wire)
        assert size == cost <= limit
        cache = apply(base, patch)
        assert torch.equal(_rows(cache, ids[choice]).float() - old[choice], move[choice])
        return wire, digest, cache

    provisional, paid_hash, current = packed(paid)
    mark("apply")
    after, grads = _gradient(model, current, tokens, target)
    mark("gradient1")
    b = -(move * _rows(grads, ids).float()).sum((1, 2), dtype=torch.float64)
    del grads
    drop, add, k, simple, tau, gain = _exchange(a, b, ids, m)

    def replace(count):
        choice = paid.clone()
        choice[drop[:count]] = add[:count]
        return choice

    stats.update(kl_paid=after, paid_bytes=cost, paid_sha256=paid_hash, tau=tau,
                 predicted_gain=gain, proposed_swaps=k, linear_swaps=simple,
                 trapezoid=float((a[:m] + b[:m]).sum() / 2))
    mark("exchange")
    proposed = None
    if k:
        alternative, alt_hash, updated = packed(replace(k))
        assert paid_hash != alt_hash
        proposed = float(_loss(model, updated, tokens, target))
        stats.update(kl_trial=proposed, trial_sha256=alt_hash)
    mark("veto")
    sent = _choose(before, after, proposed)
    if suffix is not None:
        held_target = distill._log_probs(model, original, suffix)[0]

        def held(cache):
            return float(_loss(model, cache, suffix, held_target))

        stats["suffix_kl"] = dict(base=held(base), paid=held(current),
                                  linear=held(packed(replace(simple))[2]) if simple else held(current),
                                  trial=held(updated) if k else None)
    if sent == "B":
        return packet
    chosen = replace(k) if sent == "T" else paid
    selected = joint[chosen]
    stats.update(sent=sent, swaps=k if sent == "T" else 0, paired_rows=m,
                 wire_sha256=alt_hash if sent == "T" else paid_hash,
                 opposing=int((selected[:, 0, 0] * selected[:, 1, 0] < 0).sum()),
                 first_gain=selected[:, :, 0].sum(0).tolist(),
                 physical_gain=selected[:, :, 1].sum(0).tolist(),
                 changed=(move[chosen] != 0).sum((0, 2)).tolist())
    return alternative if sent == "T" else provisional


def verify(base, restored, ids, stats):
    for j in range(2):
        masks = []
        for before, after in zip(base, restored, strict=True):
            diff = (before[j] != after[j])[0]
            assert not diff[:, :1].any() and not diff[:, -64:].any()
            masks.append(diff[:, 1:-64].reshape(-1, 128))
        changed = torch.cat(masks)
        assert changed.any(-1).nonzero().flatten().tolist() == ids
        assert int(changed.sum()) == stats.get("changed", [0, 0])[j]


def check():
    ids = torch.arange(6, device="cuda")
    a = torch.tensor([1., 1., 1., 1., .25, .25], device="cuda", dtype=torch.float64)
    b = a.clone()
    b[:4] = 0
    drop, add, k, simple, tau, gain = _exchange(a, b, ids, 4)
    assert (k, simple, tau, gain) == (1, 2, 4., .125)
    assert drop.tolist() == [0, 1] and add.tolist() == [4, 5]
    for flat in (a, a + 1):
        assert _exchange(a, flat, ids, 4)[2] == 0
    assert _exchange(a[:4], b[:4], ids[:4], 4)[2] == 0
    assert _exchange(a, b, ids.flip(0), 4)[0].tolist() == [3, 2]
    # Orthogonal curvature can reverse the apparent gain of replacing both rows.
    a = a.new_tensor([1., 1., .9, .9])
    c = a.new_tensor([1., 1., 0., 0.])
    z = a.new_tensor([-1., -1., 1., 1.])
    predicted = (a - c) @ z - (c @ z).square() / 4
    assert math.isclose(float(predicted), .8)
    for h, decision in ((0., "T"), (1., "S")):
        H = torch.outer(c, c) / 2
        H[2:, 2:] = h
        actual = float((a - c) @ z - z @ H @ z / 2)
        assert math.isclose(actual, .8 - 2 * h) and _choose(2., 1., 1. - actual) == decision
    assert _choose(1., 1., None) == _choose(1., 2., 1.) == "B"
    for count in (0, 3, 4, 6):
        terms = a.new_ones((6, 2, 3))
        terms[count:, 0, 1] = 0
        assert _rank(terms).tolist() == list(range(count))
    terms[0, 0, 0] = float("nan")
    try:
        _rank(terms)
    except ValueError:
        pass
    else:
        raise AssertionError("accepted nonfinite scores")
    x = torch.zeros(1, 8, 69, 128, device="cuda", dtype=torch.bfloat16)
    base = [(x, x.clone())]
    data = signs.pack(torch.ones(4, 128, device="cuda")).view(2, 2, 18)
    rows = torch.tensor([0, 31], dtype=torch.int32)
    restored = apply(base, (rows, data))
    verify(base, restored, [0, 31], {"changed": [256, 256]})
    assert not any(t.any() for t in base[0])
    for bad in ((rows.flip(0), data), (rows * 0, data), (rows + 1, data), (rows, data * 0),
                (rows, data[:, :, :-1]), (rows[:1], data[:1])):
        try:
            apply(base, bad)
        except ValueError:
            pass
        else:
            raise AssertionError("accepted invalid paired patch")
    assert omitted_side._allocate((None, None), rows, data, 1) == (None, None)
