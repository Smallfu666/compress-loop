import math

import torch

from notes.lag_pq import entropy, exchange, grid, lift, moments, novelty, pq, predictor, pulses, quartet, reflect, v_factor, value


PROFILES = {
    "scalar": (244, False, 1),
    "query": (244, True, 1),
    "side2": (244, True, 2),
    "wide": (344, True, 2),
}
DEFAULT_PROFILES = tuple(PROFILES)
ATTENTION = {"blend": 0.25, "output": 0.90}
JOINT = ("blend", "anchor", "feedback", "coupled")
ATTENTION.update(dict.fromkeys(JOINT[1:], ATTENTION["blend"]))
ATTENTION.update(dict.fromkeys(moments.KINDS, ATTENTION["blend"]))
ATTENTION.update(dict.fromkeys(value.WIDTH, ATTENTION["blend"]))
ATTENTION.update(dict.fromkeys(predictor.PROFILES, ATTENTION["blend"]))
INDEPENDENT = ("marginal", *ATTENTION)
for profile in INDEPENDENT:
    PROFILES[profile] = PROFILES["query"]
CORRECTIONS = ("regression", "energy", "probe", "combined")
PROBES = ("probe", "combined")
VALUE_FITS = ("row_refit", "pq_seed", "matched", "matched_refit")
VALUE_RANS = {"v18": 18, "v34": 34, "v50": 50, "centroid34": 34}
LEVELS = ("levels_k", "levels_v", "levels_both")
BANDS = ("band_repack", "band_v", "band_joint")


def synthesis_weights(x, restored, weights, name):
    norm = restored.square().sum(0)
    denom = norm.clamp_min(1e-12)
    if name == "energy":
        gain = (x.square().sum(0) / denom).sqrt()
    else:
        gain = (x * restored).sum(0) / denom
    gain = torch.where(norm > 0, gain.clamp(0.625, 1.375), 1.0)
    return (weights.float() / gain).half()


def _energy(queries, i, scale):
    q = torch.stack(queries[i * 18:(i + 1) * 18]).float().reshape(18, 8, -1, 2, 64)
    return q.square().mean((2, 3)).repeat(1, 1, 2).flatten() * scale.flatten().square()


def importance(blocks, queries):
    weights = []
    for i, (_, scale, basis, *_) in enumerate(blocks):
        weights.append(basis.square() @ _energy(queries, i, scale))
    weights = torch.cat(weights)
    return (weights / weights.mean().clamp_min(1e-8)).sqrt().clamp(0.5, 2).half()


def _gram_step(x, restored, weights, h):
    z = restored / weights
    residual = x - z
    gradient = residual @ h
    r = (z * gradient).sum(0)
    diagonal = h.diagonal() * z.square().sum(0)
    direction = torch.where(diagonal > 0, r / diagonal.clamp_min(1e-30), 0.).clamp(-1/16, 1/16)
    change = z * direction
    slope = (r * direction).sum(dtype=torch.float64)
    curvature = (change * (change @ h)).sum(dtype=torch.float64)
    alpha = torch.where(curvature > 0, (slope / curvature.clamp_min(1e-30)).clamp(0, 1), 0.)
    trial = (weights.float() / (1 + alpha.float() * direction)).half()
    # Measure the actual decoder division after rounding the transmitted divisors.
    error = x - restored / trial
    before = (residual * gradient).sum(dtype=torch.float64)
    after = (error * (error @ h)).sum(dtype=torch.float64)
    old, new, step, changed = torch.stack((before, after, alpha, (trial != weights).sum())).tolist()
    if not all(map(math.isfinite, (old, new, step))) or min(old, new) < 0:
        raise ValueError("invalid key synthesis error")
    if new < old and changed:
        return trial, (old, new, step, int(changed))
    return weights, (old, old, step, 0)


def check_gram_gain():
    z = torch.tensor([[1., 0.]], device="cuda")
    w = z.new_ones(2).half()
    x = z.new_tensor([[1., 1/16]])
    h = torch.eye(2, device=z.device)
    assert torch.equal(_gram_step(x, z, w, h)[0], w)
    h[0, 1] = h[1, 0] = .5
    fit, (old, new, step, count) = _gram_step(x, z, w, h)
    assert step == count == 1 and torch.equal(fit, w.new_tensor([32/33, 1.]))
    u = torch.linalg.cholesky(h)
    for divisor, loss in ((w, old), (fit, new)):
        torch.testing.assert_close(((x - z / divisor) @ u).square().sum(), z.new_tensor(loss))
    z.fill_(1.)
    assert torch.equal(_gram_step(z + .25, z, w, h)[0], w.new_full((2,), 16/17))
    h.fill_(1.)
    assert _gram_step(z + 1/32, z, w, h)[1][2:] == (.5, 2)
    assert _gram_step(z + 1/65536, z, w, h)[1][-1] == 0
    assert _gram_step(x, z, w, h.zero_())[1] == (0., 0., 0., 0)


def _swap_block(target, q, step, h):
    # Search within entropy groups, but the gradient includes the entire block.
    pairs = torch.triu_indices(8, 8, 1, device=q.device)
    offsets = torch.arange(0, q.size(1), 8, device=q.device)
    i, j = (pairs[:, None, :] + offsets[None, :, None]).flatten(1)
    cost = h[i, i] + h[j, j] - 2 * h[i, j]
    totals = q.new_zeros(4, dtype=torch.float64)
    for x, codes in zip(target.split(512), q.split(512), strict=True):
        r = x - step * codes
        g = r @ h
        d = step * (codes[:, j] - codes[:, i])
        gain, idx = (2 * d * (g[:, i] - g[:, j]) - d.square() * cost).max(1)
        rows = torch.arange(len(x), device=x.device)
        a, b = i[idx], j[idx]
        b = torch.where(gain > 0, b, a)
        codes[rows, a], codes[rows, b] = codes[rows, b], codes[rows, a]
        new = x - step * codes
        totals += torch.stack(((gain > 0).sum(), gain.clamp_min(0).double().sum(),
                               (r * g).double().sum(), (new * (new @ h)).double().sum()))
    return totals


def _swap_keys(target, weights, blocks, queries, packet, step, stats):
    q = entropy.decode(packet, 1., len(target))
    totals = q.new_zeros(4, dtype=torch.float64)
    for i, (_, scale, basis, *_) in enumerate(blocks):
        cols = slice(i * 1024, (i + 1) * 1024)
        u = basis * _energy(queries, i, scale).sqrt() / weights[cols, None].float()
        totals += _swap_block(target[:, cols], q[:, cols], step, u @ u.T)
    count, predicted, before, after = totals.tolist()
    if not all(map(math.isfinite, (predicted, before, after))):
        raise ValueError("nonfinite swap objective")
    trial = entropy.pack_swaps(q, packet) if count else packet
    assert torch.equal(entropy.decode(trial, 1., len(q)), q)
    return _select_swaps(packet, trial, count, predicted, before, after, stats)


def _select_swaps(packet, trial, count, predicted, before, after, stats):
    keep = count > 0 and after < before and entropy.size(trial) <= entropy.size(packet)
    stats.update(swap_proposed=int(count), swap_used=int(count) if keep else 0,
                 swap_base=entropy.size(packet), swap_trial=entropy.size(trial), swap_gain=predicted,
                 swap_before=before, swap_after=after if keep else before)
    return trial if keep else packet


def check_key_swap():
    x = torch.zeros(513, 16, device="cuda")
    x[0, :2] = x.new_tensor([.6, -.6])
    x[1].fill_(1.)
    x[-1, [0, 1, 8]] = x.new_tensor([.51, .49, .4])
    h = torch.eye(16, device=x.device)
    for off_diag in (0., .9):
        h[0, 1] = h[1, 0] = off_diag
        q = x.round()
        assert _swap_block(x, q, 1., h)[0] == 0 and torch.equal(q, x.round())
    h[0, 1] = h[1, 0] = 0.
    h[0, 8] = h[8, 0] = -.5
    x[0].zero_()
    q = x.round()
    totals = _swap_block(x, q, 1., h)
    torch.testing.assert_close(totals, totals.new_tensor([1., .36, .8362, .4762]), atol=1e-6, rtol=1e-6)
    assert torch.equal(q, x.round()[:, [1, 0, *range(2, 16)]])
    u = torch.linalg.cholesky(h)
    for value, codes in zip(totals[2:], (x.round(), q), strict=True):
        torch.testing.assert_close(value.float(), ((x - codes) @ u).square().sum())
    symbols = x.new_zeros(5, 2048)
    symbols[2, :4] = x.new_tensor([-32767, 128, 127, -1])
    labels = entropy._bands(symbols)[1]
    for layout in ({}, {"bands": labels}):
        base = entropy.pack_swaps(symbols, layout)
        changed = symbols.clone()
        changed[2, :2] = symbols[2, :2].flip(0)
        trial = entropy.pack_swaps(changed, base)
        assert torch.equal(entropy.decode(trial, 1., 5), changed)
        smaller, larger = sorted((base, trial), key=entropy.size)
        if entropy.size(smaller) == entropy.size(larger):
            larger = dict(larger, w=torch.cat((larger["w"].flatten(), larger["w"].new_zeros(1))))
        stats = {}
        assert _select_swaps(smaller, larger, 1, 1., 2., 1., stats) is smaller and not stats["swap_used"]
        assert _select_swaps(larger, smaller, 1, 1., 2., 1., stats) is smaller and stats["swap_used"] == 1


def _distant(keys, queries):
    n, width = keys.size(2), queries.size(2)
    q = queries[0].reshape(8, 4 * width, 128).float() * (128 ** -.5)
    logits = (q @ keys[0].float().mT).view(8, 4, width, n)
    gap = torch.arange(n - width, n, device=q.device)[:, None] - torch.arange(n, device=q.device)
    probs = logits.masked_fill(gap < 0, -torch.inf).softmax(-1)
    return probs[..., 1:].masked_fill(gap[:, 1:] < 256, 0.).square().sum(-1).mean((1, 2))


def _project(scale, basis, heads):
    energy = (basis * scale.flatten()).square().view(len(basis), -1, 128).sum(-1)
    total = energy.sum(1)
    ratio = (energy @ heads) / total.clamp_min(1e-20)
    return torch.where(total > 0, ratio, 1.).sqrt().clamp(.75, 1.5)


def far_weights(kv, queries, blocks, kind, stats):
    scores = torch.cat([_distant(k, q) for (k, _), q in zip(kv, queries, strict=True)])
    if not torch.isfinite(scores).all():
        raise ValueError("nonfinite distant attention")
    mean = scores.mean()
    heads = torch.where(mean > 0, .5 + .5 * scores / mean.clamp_min(1e-20), 1.)
    weights = torch.cat([_project(block[1 + 3 * kind], block[2 + 3 * kind], h)
                         for block, h in zip(blocks, heads.split(144), strict=True)]).half()
    stats.update(far_mean=float(mean), far_peak=float(scores.max()), far_min_scale=float(weights.min()),
                 far_max_scale=float(weights.max()), far_changed=int((weights != 1).sum()))
    return weights


def check_far():
    keys = torch.zeros(1, 8, 259, 128, device="cuda")
    q = torch.ones(1, 32, 2, 128, device="cuda")
    # Only the final query can reach non-sink position one.
    expected = torch.ones(8, device="cuda") * (.5 / 258 ** 2)
    torch.testing.assert_close(_distant(keys[:, :, :258], q), expected, atol=1e-10, rtol=1e-5)
    keys[:, 3, -1] = 100
    expected += 1 / 259 ** 2
    expected[3] = .5 / 258 ** 2
    torch.testing.assert_close(_distant(keys, q), expected, atol=1e-10, rtol=1e-5)
    assert not _distant(keys[:, :, :257], q).any()
    basis = torch.zeros(4, 256, device="cuda")
    basis[0, 0], basis[1, 128], basis[2, 0], basis[2, 128] = 1., 1., 1., 1.
    scale = torch.ones(256, device="cuda")
    scale[0] = 2.
    projected = _project(scale, basis, scale.new_tensor([.5, 3.]))
    torch.testing.assert_close(projected, scale.new_tensor([.75, 1.5, 1., 1.]))


def _split(codes, x, weights, total, stats):
    m = len(x)
    if 34 * m < 8192 or total - 66 * m < 8192 + 16 * m:
        stats.update(split_rows=0, split_curve=[])
        return max(8192, 50 * m)
    count = min(m, 256)
    idx = (2 * torch.arange(count, device=x.device) + 1) * m // (2 * count)
    keys = x[idx] * weights
    sample = [(None, y[idx], cross) for _, y, cross in codes]
    curve = []
    for rate in (50, 42, 58, 34, 66):
        dk, _ = entropy.estimate_step(keys, total - rate * m, m)
        received = (keys / dk).round() * dk
        values = pq._innovations(sample, (received / weights).view(count, 2, 1024)).flatten(1)
        dv, _ = entropy.estimate_step(values, rate * m, m)
        k_error = float((keys - received).square().mean())
        v_error = float((values - (values / dv).round() * dv).square().mean())
        if not math.isfinite(k_error + v_error):
            raise ValueError("nonfinite split distortion")
        curve.append((rate, k_error, v_error))
    stats.update(split_rows=count, split_curve=curve)
    _, k0, v0 = curve[0]
    best = min(curve, key=lambda r: r[1] / max(k0, 1e-12) + r[2] / max(v0, 1e-12))
    return best[0] * m


def check_split():
    x = torch.zeros(257, 2048, device="cuda")
    weights = x.new_ones(2048)
    codes = [(None, x[:, :512], None)] * 2
    stats = {}
    assert _split(codes, x, weights, 257 * 180, stats) == 257 * 50
    assert stats["split_rows"] == 256 and all(k == v == 0 for _, k, v in stats["split_curve"])
    assert _split(codes, x, weights, 257 * 80, stats) == 257 * 50 and not stats["split_curve"]


def key_packet(codes, blocks, queries, name, *, saved, reserve=None, levels=False, bands=None, key_gain=None,
               plane_gain=None, stats=None, prefix_split=False, key_swap=False, gram_gain=False, reflect_k=False,
               quartets=None, conditional_grid=False, key_pulses=False, exchange_k=False, conditional_key=False, nested_key=False):
    cap, weighted, minimum = PROFILES["query" if name in CORRECTIONS else name]
    x = torch.cat([k for k, _, _ in codes], 1)
    m = len(x)
    weights = importance(blocks, queries) if weighted else x.new_ones(2048, dtype=torch.float16)
    if key_gain is not None:
        weights = weights * key_gain
    room = cap * (m + 1) - 168000 - 6 * m - (m + 3) // 4 + saved
    if prefix_split:
        reserve = _split(codes, x, weights, room - minimum * m * 24, stats)
    room -= reserve if reserve is not None else 34 * m
    budget = max(8192 + 16 * m, room - minimum * m * 24)
    target, code = reflect.prepare(x * weights, budget, stats) if reflect_k else (x * weights, None)
    overhead = code.nbytes + reflect.HEADER if code is not None else 0
    expand = exchange_k == "parseval_k"
    if exchange_k:
        target, code = exchange.prepare(target, budget, stats, codes, weights, reserve, expand=expand)
        overhead = exchange.DEBIT if code is not None else 0
    packet, delta, restored = entropy.encode(target, budget - overhead, levels=levels, banded=bands == "band_joint",
                                             expanded=expand and code is not None)
    if name in ("regression", "energy", "combined"):
        weights = synthesis_weights(target, restored, weights, name)
        target = x * weights
    paid = entropy.size(packet) + overhead
    groups = max(m, min(4 * m, (room - paid) // 24))
    if conditional_grid:
        packet, delta, restored = grid.repack(target, packet, delta, restored, stats)
    elif bands in ("band_repack", "band_v"):
        packet = entropy.repack(target, packet, delta)
    if nested_key:
        import time
        from notes.lag_pq import nested_key as nested
        assert bands == "band_repack" and code is None
        start = time.monotonic()
        packet, weights, restored = nested.refine(x, target, weights, blocks, queries, packet, delta, restored, paid, stats)
        stats["nest_seconds"] = time.monotonic() - start
    if conditional_key:
        from notes.lag_pq import conditional_key as rounding
        assert bands == "band_repack" and code is None
        packet, restored = rounding.refine(target, weights, blocks, queries, packet, delta, paid, stats)
    if quartets is not None:
        stats["original_plain"] = paid
        packet = quartet.match(*quartets, codes, target, delta, packet, stats)
        if stats["switched"]:
            restored = entropy.decode(packet, delta, m)
    if code is not None:
        delta = delta, code
        if exchange_k:
            synthesize = exchange._adjoint if expand else exchange._swap
            restored = synthesize(restored, exchange._basis(code))
            assert torch.equal(restored, exchange.decode(packet, delta, m, expand=expand))
        else:
            restored = reflect.apply(restored, code, inverse=True)
            assert torch.equal(restored, reflect.decode(packet, delta, m))
    if gram_gain:
        stats["gram_blocks"] = []
        for i, (_, scale, basis, *_) in enumerate(blocks):
            cols = slice(i * 1024, (i + 1) * 1024)
            u = basis * _energy(queries, i, scale).sqrt()
            weights[cols], report = _gram_step(x[:, cols], restored[:, cols], weights[cols], u @ u.T)
            stats["gram_blocks"].append(report)
    if key_swap:
        packet = _swap_keys(x * weights, weights, blocks, queries, packet, delta, stats)
        restored = entropy.decode(packet, delta, m)
    if key_pulses:
        delta, restored = pulses.refine(target, packet, delta, restored, paid, stats)
    if plane_gain is not None:
        header_reserve = 1024
        budget = max(0, paid - entropy.size(packet) - header_reserve)
        target = x * weights
        plane = entropy.refine_keys(target, restored, delta, plane_gain, budget, stats)
        if plane is not None:
            packet["plane"] = plane
            refined = entropy.decode(packet, delta, m)
            before = (target - restored).square().sum()
            after = (target - refined).square().sum()
            assert after < before and entropy.size(packet) <= paid
            stats.update(plane_before=float(before), plane_after=float(after))
            restored = refined
    k = (restored / weights).view(m, 2, 1024)
    return k, weights, packet, delta, groups, reserve, paid


def encode(codes, blocks, queries, books, name, *, saved=0, innovation=None, stats=None, deadzone=False, prefix_split=False,
           key_gain=None, value_gain=None, plane_gain=None, key_swap=False, two_symbol=False, v_pair=False, gram_gain=False, walsh_v=False,
           reflect_k=False, sparse_lift=False, factor_header=None, contrast_plan=None, co_context=None, dq_header=None, quartets=None, conditional_grid=False, key_pulses=False, exchange_k=False, conditional_key=False, nested_key=False):
    rate = 50 if innovation in LEVELS or innovation in BANDS else VALUE_RANS.get(innovation)
    reserve = max(8192, rate * len(codes[0][0])) if rate else None
    k, weights, packet, delta, groups, reserve, paid = key_packet(
        codes, blocks, queries, name, saved=saved, reserve=reserve, levels=innovation in ("levels_k", "levels_both"),
        bands=innovation, key_gain=key_gain, plane_gain=plane_gain, stats=stats, prefix_split=prefix_split,
        key_swap=key_swap, gram_gain=gram_gain, reflect_k=reflect_k, quartets=quartets,
        conditional_grid=conditional_grid, key_pulses=key_pulses, exchange_k=exchange_k, conditional_key=conditional_key, nested_key=nested_key)
    residual = pq._innovations(codes, k)
    if reserve is not None:
        v = residual.flatten(1)
        mask = None
        if v_pair:
            v, mask = entropy.pair_values(v, stats)
        if value_gain is not None:
            weights = torch.cat((weights, value_gain))
            reserve -= value_gain.nbytes
            v = v * value_gain
        budget = reserve if mask is None else reserve - mask.nbytes - 512
        symbols, step, restored = entropy.encode(v, budget, levels=innovation in ("levels_v", "levels_both"),
                                                 banded=innovation in ("band_v", "band_joint"), deadzone=deadzone)
        table = None
        if sparse_lift:
            original_error = (v - restored).square().mean()
            v, table = lift.fit(k.flatten(1), v, restored, reserve, stats)
            if table is not None:
                symbols, step, restored = entropy.encode(v, reserve - lift.COST)
        if innovation == "band_repack":
            symbols = entropy.repack(v, symbols, step, deadzone=deadzone)
            if conditional_key:
                assert torch.equal(entropy.decode(symbols, 1., len(v), width=1024), (v / step).round())
                stats["cond_readback"] = True
            if two_symbol:
                from notes.lag_pq import two_symbol as descent
                packet, symbols, q, p = descent.refine(codes, weights, delta, step, packet, symbols, paid, reserve, stats)
                if stats["pair_used"]:
                    k = (q * delta / weights).view(len(v), 2, 1024)
                    v = pq._innovations(codes, k).flatten(1)
                    restored = p * step
            if stats is not None:
                stats.update(v_step=step, v_nonzero=int((restored != 0).sum()))
                if deadzone:
                    stats.update(v_suppressed=int(((v / step).round() != 0).sum()) - stats["v_nonzero"])
        if value_gain is not None:
            v, restored = residual.flatten(1), restored / value_gain
        if mask is not None:
            v = residual.flatten(1)
            restored = entropy.decode(symbols, (step, mask), len(v), width=1024, v_pair=True)
        if table is not None:
            v = residual.flatten(1)
            restored = restored + lift.predict(k.flatten(1), *table)
        before = original_error if sparse_lift else (v - restored).square().mean()
        if walsh_v:
            code = entropy.walsh_values(v, restored, step, reserve - entropy.size(symbols), stats)
            if code is not None:
                restored = entropy.decode(symbols, (step, code), len(v), width=1024, walsh_v=True)
        if innovation == "centroid34":
            q = (v / step).round()
            fitted = float((q * v).sum() / q.square().sum().clamp_min(1))
            if fitted > 0 and (v - q * fitted).square().mean() < before:
                step, restored = fitted, q * fitted
        if stats is not None:
            if innovation in BANDS:
                stats.update(k_banded="bands" in packet, v_banded="bands" in symbols,
                             band_bytes=sum(p["bands"].nbytes for p in (packet, symbols) if "bands" in p))
            stats["level_bytes"] = 0 if reflect_k or conditional_grid or key_pulses or exchange_k else sum(s[1].nbytes for s in (step, delta) if isinstance(s, tuple))
            stats.update(v_reserved=reserve, v_paid=entropy.size(symbols), k_groups=groups,
                         k_paid=entropy.size(packet) + stats.get("reflect_bytes", 0) + stats.get("grid_bytes", 0)
                                + stats.get("pulse_bytes", 0) + stats.get("exchange_bytes", 0),
                         v_error_before=float(before), v_error_after=float((v - restored).square().mean()))
        if mask is not None:
            step = (step, mask)
            stats["v_paid"] += mask.nbytes
        if walsh_v and code is not None:
            step = step, code
            stats["v_paid"] += code.nbytes
        if table is not None:
            step = (step, *table)
            stats["v_paid"] += lift.TABLE
        data = symbols, (step, weights.cpu(), packet, delta)
        if co_context is not None:
            from notes.lag_pq import co_read
            header, kv, plan = co_context
            data = co_read.select(v, data, groups, header, reserve, PROFILES[name][0] * (len(v) + 1),
                                  stats, kv, queries, blocks, plan)
        if dq_header is not None:
            from notes.lag_pq import dq_v
            data = dq_v.select(v, data, groups, dq_header, reserve, PROFILES[name][0] * (len(v) + 1), stats)
        if contrast_plan is not None:
            data = novelty.extend(factor_header, data, groups, v, restored, PROFILES[name][0] * (len(v) + 1),
                                  stats, contrast_plan)
        elif factor_header is not None:
            data = v_factor.extend(factor_header, data, groups, v, restored, PROFILES[name][0] * (len(v) + 1), stats)
        return data, groups
    refit = innovation in ("row_refit", "matched_refit")
    ids, scale, _ = pq._values(residual, books[2], refit=refit, stats=stats)
    return (ids.contiguous().cpu(), (scale.cpu(), weights.cpu(), packet, delta)), groups


def decode(ids, extra, books, m, *, weighted_values=False, dq_v=False, v_pair=False, walsh_v=False, reflect_k=False, sparse_lift=False,
           conditional_grid=False, key_pulses=False, exchange_k=False):
    scale, weights, packet, delta = extra
    if (weights.shape != (3072 if weighted_values else 2048,) or weights.dtype != torch.float16
            or not ((weights >= 0.25) & (weights <= 4)).all()):
        raise ValueError("invalid entropy packet")
    if (weighted_values or dq_v or v_pair or walsh_v or reflect_k or sparse_lift or conditional_grid or key_pulses or exchange_k) and not isinstance(ids, dict):
        raise ValueError("expected a V entropy stream")
    table = None
    if sparse_lift and isinstance(scale, tuple):
        if len(scale) != 3 or not isinstance(scale[0], float):
            raise ValueError("invalid sparse lift step")
        scale, *table = scale
    if dq_v and isinstance(scale, tuple):
        from notes.lag_pq.dq_v import decode as decode_dq
        v = decode_dq(ids, scale, m).view(m, 2, 512)
    elif isinstance(ids, dict):
        v = entropy.decode(ids, scale, m, width=1024, v_pair=v_pair, walsh_v=walsh_v).view(m, 2, 512)
        if weighted_values:
            weights, gain = weights.split((2048, 1024))
            v.div_(gain.cuda().view(2, 512))
    else:
        if (ids.shape != (m, 32) or ids.dtype != torch.uint8 or scale.shape != (m,) or scale.dtype != torch.float16
                or not torch.isfinite(scale).all() or not (scale > 0).all()):
            raise ValueError("invalid V product codes")
        v = pq._lookup(ids.cuda(), books[2].cuda().float()) * scale.cuda().float()[:, None, None]
    decode_key = reflect.decode if reflect_k else entropy.decode
    if conditional_grid:
        decode_key = grid.decode
    if key_pulses:
        decode_key = pulses.decode
    if exchange_k:
        k = exchange.decode(packet, delta, m, expand=exchange_k == "parseval_k")
    else:
        k = decode_key(packet, delta, m)
    k = k / weights.cuda()
    if table is not None:
        v.add_(lift.predict(k, *table).view_as(v))
        if not torch.isfinite(v).all():
            raise ValueError("nonfinite sparse lift")
    return torch.cat((k.view(m, 2, 1024), v), 2).flatten(1)
