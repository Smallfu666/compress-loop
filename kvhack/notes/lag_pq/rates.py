import math

import torch

from notes.lag_pq import entropy, moments, pq, predictor, value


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


def importance(blocks, queries):
    weights = []
    for i, (_, scale, basis, *_) in enumerate(blocks):
        q = torch.stack(queries[i * 18:(i + 1) * 18]).float().reshape(18, 8, -1, 2, 64)
        energy = q.square().mean((2, 3)).repeat(1, 1, 2).flatten()
        weights.append(basis.square() @ (energy * scale.flatten().square()))
    weights = torch.cat(weights)
    return (weights / weights.mean().clamp_min(1e-8)).sqrt().clamp(0.5, 2).half()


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
               plane_gain=None, stats=None, prefix_split=False):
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
    packet, delta, restored = entropy.encode(x * weights, budget, levels=levels, banded=bands == "band_joint")
    if name in ("regression", "energy", "combined"):
        weights = synthesis_weights(x * weights, restored, weights, name)
    paid = entropy.size(packet)
    groups = max(m, min(4 * m, (room - paid) // 24))
    if bands in ("band_repack", "band_v"):
        packet = entropy.repack(x * weights, packet, delta)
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
    return k, weights, packet, delta, groups, reserve


def encode(codes, blocks, queries, books, name, *, saved=0, innovation=None, stats=None, deadzone=False, prefix_split=False,
           key_gain=None, value_gain=None, plane_gain=None):
    rate = 50 if innovation in LEVELS or innovation in BANDS else VALUE_RANS.get(innovation)
    reserve = max(8192, rate * len(codes[0][0])) if rate else None
    k, weights, packet, delta, groups, reserve = key_packet(
        codes, blocks, queries, name, saved=saved, reserve=reserve, levels=innovation in ("levels_k", "levels_both"),
        bands=innovation, key_gain=key_gain, plane_gain=plane_gain, stats=stats, prefix_split=prefix_split)
    residual = pq._innovations(codes, k)
    if reserve is not None:
        v = residual.flatten(1)
        if value_gain is not None:
            weights = torch.cat((weights, value_gain))
            reserve -= value_gain.nbytes
            v = v * value_gain
        symbols, step, restored = entropy.encode(v, reserve, levels=innovation in ("levels_v", "levels_both"),
                                                 banded=innovation in ("band_v", "band_joint"), deadzone=deadzone)
        if innovation == "band_repack":
            symbols = entropy.repack(v, symbols, step, deadzone=deadzone)
            if stats is not None:
                stats.update(v_step=step, v_nonzero=int((restored != 0).sum()))
                if deadzone:
                    stats.update(v_suppressed=int(((v / step).round() != 0).sum()) - stats["v_nonzero"])
        if value_gain is not None:
            v, restored = residual.flatten(1), restored / value_gain
        before = (v - restored).square().mean()
        if innovation == "centroid34":
            q = (v / step).round()
            fitted = float((q * v).sum() / q.square().sum().clamp_min(1))
            if fitted > 0 and (v - q * fitted).square().mean() < before:
                step, restored = fitted, q * fitted
        if stats is not None:
            if innovation in BANDS:
                stats.update(k_banded="bands" in packet, v_banded="bands" in symbols,
                             band_bytes=sum(p["bands"].nbytes for p in (packet, symbols) if "bands" in p))
            stats["level_bytes"] = sum(s[1].nbytes for s in (step, delta) if isinstance(s, tuple))
            stats.update(v_reserved=reserve, v_paid=entropy.size(symbols), k_paid=entropy.size(packet),
                         v_error_before=float(before), v_error_after=float((v - restored).square().mean()))
        return (symbols, (step, weights.cpu(), packet, delta)), groups
    refit = innovation in ("row_refit", "matched_refit")
    ids, scale, _ = pq._values(residual, books[2], refit=refit, stats=stats)
    return (ids.contiguous().cpu(), (scale.cpu(), weights.cpu(), packet, delta)), groups


def decode(ids, extra, books, m, *, weighted_values=False):
    scale, weights, packet, delta = extra
    if (weights.shape != (3072 if weighted_values else 2048,) or weights.dtype != torch.float16
            or not ((weights >= 0.25) & (weights <= 4)).all()):
        raise ValueError("invalid entropy packet")
    if weighted_values and not isinstance(ids, dict):
        raise ValueError("weighted values require an entropy stream")
    if isinstance(ids, dict):
        v = entropy.decode(ids, scale, m, width=1024).view(m, 2, 512)
        if weighted_values:
            weights, gain = weights.split((2048, 1024))
            v.div_(gain.cuda().view(2, 512))
    else:
        if (ids.shape != (m, 32) or ids.dtype != torch.uint8 or scale.shape != (m,) or scale.dtype != torch.float16
                or not torch.isfinite(scale).all() or not (scale > 0).all()):
            raise ValueError("invalid V product codes")
        v = pq._lookup(ids.cuda(), books[2].cuda().float()) * scale.cuda().float()[:, None, None]
    k = entropy.decode(packet, delta, m) / weights.cuda()
    return torch.cat((k.view(m, 2, 1024), v), 2).flatten(1)
