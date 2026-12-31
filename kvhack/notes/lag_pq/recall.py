import hashlib
import io
import math

import torch

from notes.lag_pq import causal_query, paired_secant, paired_value_gain
from notes.lag_pq import active_v, depth_path, layer_zero_key, pair_detail, joint_selection, live_shift, lexical_v0, query_basis, sparse_fit
from notes.lag_pq import branch_distill, spatial_gate, shared_adapter, crossfit_values, continuation_mass, write_distill, gate_contrast, copy_margin, cue_contrast, probit_transport, decision, gradient_response, key_procrustes, projected_value, suffix_residual, temporal_dct, trellis_side, zero_innovation, zero_jacobian
from notes.lag_pq import (channel, path_filter, codec, depth_key, distant, distill, energy_key, flank, joint, joint_output, omitted_side, pairing, radial, rates, response, side, signs,
                          route_var, row_kl, subspace, support, ternary, value_key)
from solutions.latent_residual import BASE_STEP, _plan, _rotate, _tree


SHRINK = ("copy_min", "copy_kl")
STABLE = {"stable_full": "copy_both", "stable_min": "copy_min", "stable_kl": "copy_kl"}
COVERAGE = ("span_pool", "span_cycle")
ROOT = {"root_step": math.sqrt(2), "detail_step": 1 / math.sqrt(2)}
INFORMATION = ("rare_step", "transition_step")
SECOND = {"refine_mid": 1, "refine_end": 2}
MARGIN = ("span_margin", "margin_copy")
SURPRISE = {"surprise_point": 0, "surprise_span": 2}
FAR = {"far_k": 0, "far_v": 1, "key_plane": 0}
DISTANT = ("distant_kl", "shared_v", "axis_k")
PATH = ("causal_query", "paired_secant", "paired_value_gain", "layer_zero_key", "pair_detail", "depth_path", "joint_selection", "query_basis", "lexical_v0", "live_shift", "active_v", "cross_step", "source_null", "conditional_key", "nested_key", "co_read", "dq_v", "two_symbol", "path_filter", "mixed_side", "predictor_flip", "joint_mask", "masked_table", "subspace_exchange", "parseval_k", "lag_contrast", "spatial_gate", "step_balanced", "refill_step", *ROOT, *radial.PROFILES, *INFORMATION, *SECOND, *channel.ROTARY,
        *MARGIN, *subspace.PROFILES, *SURPRISE, *FAR, *DISTANT, *pairing.ALIGNED, "support_k", "value_key",
        "deadzone_v", "suffix_pair", "copy_gradient", "joint_kl", "mass_k", "shared_adapter", "crossfit_values", "continuation_mass", "probit_transport", "copy_margin", "cue_contrast", "prefix_split", "span_huber", "round_fit",
        "four_detail", "root_pair", "quartet_match", "conditional_grid", "key_pulses", "cue_fit", "key_swap", "ternary_v", "v_pair", "gap_fit", "shared_side", "block_fit", "gram_gain", "reflect_k",
        "walsh_v", "sparse_lift", "zero_sum", "write_distill", "branch_distill", "decision_projection", "gate_contrast", "minimax_fit", "center_v", "angle_pair", "depth_key", "route_var", *omitted_side.PROFILES, "row_kl", "gradient_response", "suffix_residual", "temporal_dct", "key_procrustes", "zero_jacobian", "projected_value", "trellis_side", "v_factor", "novelty_contrast")
PROFILES = (*channel.PROFILES, *SHRINK, *STABLE, *COVERAGE, *PATH)


def _surprise(logits, ids, radius):
    target = ids[0, 1:]
    if logits.shape[:2] != (1, len(target)):
        raise ValueError("unaligned prefix predictions")
    losses = [-x.float().log_softmax(-1).gather(1, y[:, None]).flatten()
              for x, y in zip(logits[0].split(256), target.split(256), strict=True)]
    scores = torch.cat(losses).tolist()
    if not all(map(math.isfinite, scores)):
        raise ValueError("nonfinite prefix surprisal")
    if radius:
        windows = (scores[max(0, i-radius):i+radius+1] for i in range(len(scores)))
        scores = [math.fsum(w) / len(w) for w in windows]
    cutoff = sorted(scores, reverse=True)[len(scores) // 16]
    return torch.tensor([s > cutoff for s in scores], dtype=torch.bool)


def _refill(base, packed, gain, wire, limit):
    reserve = torch.zeros(36, 2, 8, 64, dtype=torch.uint8)
    lo = len(wire[1])
    hi = gain.numel()
    while lo < hi:
        mid = (lo + hi + 1) // 2
        trial = side.marginal(packed, gain, gain.numel(), max_groups=mid)
        if response._size(((base, trial), reserve)) <= limit:
            wire = trial
            lo = mid
        else:
            hi = mid - 1
    return wire


def _retains(old, full, candidate):
    return all(before - now >= .5 * (before - after)
               for before, after, now in zip(old, full, candidate, strict=True))


def _select(name, code, decoded, losses, old, full, model, kv, ids):
    tail = ids[:, -64:]
    teacher = distill._log_probs(model, kv, tail)[0] if name == "copy_kl" else None
    choices = []
    for scale in (.25, .5, 1.):
        proposal = channel.pack(channel.offsets(code) * scale) if scale < 1 else code
        cache = channel.apply(decoded, proposal, channel.PROFILES["copy_both"])
        result = losses(cache) if scale < 1 else full
        if not all(map(math.isfinite, result)):
            raise ValueError("nonfinite scaled recall loss")
        if not _retains(old, full, result):
            continue
        if teacher is None:
            return proposal, scale, result
        kl = float(distill._kl(teacher, distill._log_probs(model, cache, tail)[0]))
        if not math.isfinite(kl):
            raise ValueError("nonfinite tail divergence")
        choices.append((kl, scale, proposal, result))
    _, scale, proposal, result = min(choices, key=lambda x: x[:2])
    return proposal, scale, result


def _probes(ids, view=0):
    bins = torch.arange(16, device=ids.device)
    starts = 1 + bins * (ids.size(1) - 65) // 16
    if view:
        ends = 1 + (bins + 1) * (ids.size(1) - 65) // 16
        starts += (ends - starts - 8) * view // 2
    spans = ids[0, starts[:, None] + bins[:8]]
    return spans[::2].reshape(1, 64), spans[1::2].reshape(1, 64)


def _cue_fit(ids, stats):
    tokens = ids[0].tolist()
    bounds = [1 + i * (len(tokens) - 65) // 16 for i in range(17)]
    bins = [tokens[bounds[i]:bounds[i + 1]] for i in range(0, 16, 2)]
    successors = {}
    for block in bins:
        for i in range(4, len(block)):
            for width in (2, 4):
                successors.setdefault(tuple(block[i-width:i]), set()).add(block[i])

    selected = []
    before = after = moved = 0
    for block in bins:
        hits = [len(successors[tuple(block[i-2:i])]) > 1 and len(successors[tuple(block[i-4:i])]) == 1
                for i in range(4, len(block))]
        # hits[0] describes the first target, four tokens into the bin.
        scores = [sum(hits[j:j+4]) for j in range(len(block) - 7)]
        start = scores.index(max(scores))
        selected.extend(block[start:start+8])
        before += scores[0]
        after += scores[start]
        moved += start != 0
    stats.update(cue_before=before, cue_after=after, cue_moved=moved)
    return ids.new_tensor([selected])


def _read(log_probs, ids, objective=None):
    # The fourth token in each span predicts the fifth, through the seventh predicting the eighth.
    rows = log_probs.reshape(8, 8, -1)[:, 3:7]
    target = ids.reshape(8, 8)[:, 4:]
    observed = rows.gather(2, target[..., None]).squeeze(-1)
    if objective is None:
        return observed
    candidates = target.T[None].expand(8, -1, -1)
    other = candidates != target[..., None]
    rivals = rows.gather(2, candidates).masked_fill(~other, -torch.inf)
    best = torch.where(other.any(-1), rivals.max(-1).values, observed)
    return torch.stack((observed, observed - best))


def _loss(teacher, student, objective=None):
    error = (teacher - student).clamp_min(0).square()
    if objective is None:
        return error.mean()
    eligible = teacher[1] > 0
    margin = (error[1] * eligible).sum() / eligible.sum().clamp_min(1)
    return margin if objective == "span_margin" else margin + error[0].mean()


def _checkpoint(a, b, path):
    if not all(math.isfinite(v) for pair in path for v in pair):
        raise ValueError("nonfinite checkpoint loss")
    eligible = (i for i, (c, d) in enumerate(path) if c < a and d < b)
    return min(eligible, key=lambda i: max(path[i][0] / a, path[i][1] / b), default=None)


def _cross_step(a, b, path, scores, evaluate, stats):
    i, j = (min(range(len(path)), key=lambda k: scores[k][view]) for view in (0, 1))
    grids, trials = [], []
    stats["cross"] = dict(fit=i+1, check=j+1, trials=trials, winner=None)
    if i == j:
        return None

    def halves(q):
        return [hashlib.sha256(q[:, kind].numpy().tobytes()).hexdigest() for kind in (0, 1)]

    stats["cross"]["parents"] = [halves(q) for q in path]
    for key, value in ((i, j), (j, i)):
        grid = path[key].clone()
        grid[:, 1].copy_(path[value][:, 1])
        if any(torch.equal(grid, old) for old in (*path, *grids)):
            continue
        assert torch.equal(grid[:, 0], path[key][:, 0]) and torch.equal(grid[:, 1], path[value][:, 1])
        grids.append(grid)
        trials.append(dict(steps=(key+1, value+1), halves=halves(grid), losses=evaluate(grid),
                           sha256=hashlib.sha256(grid.numpy().tobytes()).hexdigest()))
    winner = _checkpoint(a, b, scores + [t["losses"] for t in trials])
    if winner is None or winner < len(path):
        return None
    k = winner - len(path)
    stats["cross"]["winner"] = trials[k]["steps"]
    return grids[k], trials[k]["losses"]


def check_cross_step():
    path = [torch.full((36, 2, 8, 64), k, dtype=torch.uint8) for k in range(6)]
    scores = [(1., 3.), (3., 1.)] * 3
    stats = {}
    grid, pair = _cross_step(4., 4., path, scores, lambda q: (2., 2.), stats)
    assert stats["cross"]["winner"] == (1, 2) and pair == (2., 2.)
    assert (grid[:, 0] == 0).all() and (grid[:, 1] == 1).all() and (path[0] == 0).all()
    assert _cross_step(4., 4., path, scores, lambda q: (3., 2.), stats) is None
    assert _cross_step(0., 4., path, scores, lambda q: (0., 0.), stats) is None
    assert _cross_step(2., 2., path, scores, lambda q: (1., 1.), stats) is not None
    assert _cross_step(4., 4., path, [(1., 1.)] * 6, None, stats) is None
    try:
        _cross_step(4., 4., path, scores, lambda q: (math.nan, 1.), stats)
    except ValueError:
        pass
    else:
        raise AssertionError("nonfinite crossover")
    path[1][:, 1].copy_(path[0][:, 1])
    assert _cross_step(4., 4., path, scores, None, stats) is None and not stats["cross"]["trials"]


def _regret(teacher, student):
    top, choice = student.max(-1, keepdim=True)
    best = teacher.amax(-1)
    chosen = teacher.gather(-1, choice).squeeze(-1)
    if not torch.isfinite(top).all() or not torch.isfinite(best).all() or not torch.isfinite(chosen).all():
        raise ValueError("nonfinite greedy prediction")
    return (best.double().exp() - chosen.double().exp()).mean(1).tolist()


def _override(a, b, path, original, regrets):
    if not all(0 <= r <= 1 for row in regrets for r in row):
        raise ValueError("invalid greedy regret")
    if original is None:
        return None
    base = regrets[original]
    choices = []
    for i, ((x, y), row) in enumerate(zip(path, regrets, strict=True)):
        if x < a and y < b and row != base and all(u <= v for u, v in zip(row, base, strict=True)):
            choices.append((sum(row), max(x / a, y / b), i))
    return min(choices)[2] if choices else original


def _span_huber(teacher, student, history):
    mse = (teacher - student).clamp_min(0).square().mean(dim=1)
    history.append(mse.detach().tolist())
    # Rationalize sqrt(1 + mse) - 1 to retain small deficits.
    return (2 * mse / ((1 + mse).sqrt() + 1)).mean()


def _round_fit(offsets, code, gaps):
    point = channel.offsets(code.to(offsets.device))
    gaps.append(float((point - offsets.detach()).square().mean().sqrt()))
    return point.requires_grad_()


def _gap_positions(n, limit, device):
    if n < 193 or n + 64 > limit:
        return None
    return torch.arange(n, n + 64, device=device)[None]


def _block_mask(n, device):
    # Keep the shared cache visible and isolate the eight synthetic excerpts.
    mask = torch.ones(1, 1, 64, n, dtype=torch.bool, device=device)
    i = torch.arange(64, device=device)
    mask[..., -64:] = (i <= i[:, None]) & (i // 8 == i[:, None] // 8)
    return mask


def _zero_sum(grad):
    # Pairing extremes minimizes the linearized K loss under a zero-sum box constraint.
    values, order = grad[:, 0].sort(stable=True)
    signed = (values - values.flip(-1)).sign()
    direction = grad.sign()
    direction[:, 0] = signed.gather(-1, order.argsort())
    return direction


def _minimax(first, second, history):
    # Accumulate median weights in FP64 on the host, also under deterministic algorithms.
    g, h = (x.flatten().cpu().double() for x in (first, second))
    a = g - h
    active = a != 0
    if not torch.isfinite(a).all():
        raise ValueError("nonfinite split gradient")
    d = h.sign()
    weight = 0.
    if active.any():
        slopes = a[active]
        roots = -h[active] / slopes
        ordered, order = roots.sort(stable=True)
        mass = slopes.abs()[order].cumsum(0)
        weight = float(ordered[torch.searchsorted(mass, mass[-1] / 2)].clamp(0, 1))
        if weight == 0:
            d = torch.where(h == 0, g.sign(), h.sign())
        elif weight == 1:
            d = torch.where(g == 0, h.sign(), g.sign())
        else:
            # At a median kink the free coordinates must equalize the two gains.
            free = roots == weight
            signs = slopes.sign() * (weight - roots).sign()
            fraction = -(slopes * signs).sum() / slopes[free].abs().sum()
            signs[free] = slopes[free].sign() * fraction.clamp(-1, 1)
            d[active] = signs
    dual = float((h + weight * a).abs().sum())
    gain = float(torch.minimum(g @ d, h @ d))
    if not math.isclose(gain, dual, rel_tol=1e-9, abs_tol=1e-10):
        raise ValueError("split gradient dual gap")
    pooled = (g + h).sign()
    history.append(dict(weight=weight, gain=gain, dual=dual, conflict=int((g * h < 0).sum()),
                        pooled=float(torch.minimum(g @ pooled, h @ pooled))))
    return d.view_as(first).to(first)


def _vote(votes, sign):
    if not votes:
        votes["anchor"] = sign.to(torch.int8)
        votes["count"] = torch.zeros_like(votes["anchor"])
    votes["count"].add_((sign != 0) & (sign == votes["anchor"]))


def _consensus(votes, path, stats):
    assert len(path) == 6
    direction = -votes["anchor"] * (votes["count"] >= 5)
    count = int(direction.count_nonzero())
    step = channel.STEP * direction
    code = channel.pack(step)
    assert torch.equal(channel.offsets(code), step.cpu())
    duplicate = any(torch.equal(code, prior) for prior in path)
    stats.update(vote_count=count, vote_duplicate=duplicate)
    if count and not duplicate:
        return code


def _fractional(grad, remainder):
    peak = grad.abs().amax(-1, keepdim=True)
    request = grad / torch.where(peak > 0, peak, 1.)
    total = remainder + request
    pulse = total.round().clamp_(-1, 1)
    return pulse, total - pulse, request.round()


def check_fractional():
    g = torch.zeros(3, 128, device="cuda")
    g[0, :4] = torch.tensor([1., .25, -.25, .5], device=g.device)
    g[1, :4] = -g[0, :4] / 8
    for _ in range(2):
        r = torch.zeros_like(g)
        u = torch.zeros_like(g)
        for i, step in enumerate((.04, .03, .025, .02, .015, .01)):
            p, r, plain = _fractional(g, r)
            assert p[0, :4].tolist() == [1, int(i == 2), -int(i == 2), i % 2]
            assert torch.equal(p[1], -p[0]) and not p[2].any() and not r[2].any()
            assert r.abs().max() <= .5 and not plain[:, 1:].any()
            u.sub_(step * p)
            code = channel.pack(u)
            assert torch.equal(code, channel.pack(channel.offsets(code)))
        assert torch.equal(_fractional(-g, r)[0][:, 0], -g[:, 0].sign())
        assert not _fractional(g * 0, r)[0].any()
    p, r, _ = _fractional(g, .5 * g.sign())
    assert p[0, 0] == 1 and p[1, 0] == -1 and r.abs().max() == .5


def _fit(model, decoded, probes, kinds, path=None, start=None, rotary=0, objective=None, span_errors=None,
         round_gaps=None, position_ids=None, attention_mask=None, balance=None, centered=None, minimax=None, votes=None,
         sources=None, projection=None, gate=None, stats=None, match=None, branch=None, laplacian=None, credit=None,
         null_stats=None, *, append_positions=None, carry=None, paired=None):
    device = probes[0][0].device
    if start is None:
        shape = (len(decoded), len(kinds), 8, 128) if laplacian is None else (len(decoded) * channel.FILTER_COUNT,)
        offsets = torch.zeros(shape, device=device, requires_grad=True)
        steps = (.04, .03, .025, .02, .015, .01)
    else:
        offsets = channel.offsets(start.to(device)).requires_grad_()
        steps = (channel.STEP,)
    if carry is not None:
        remainder = torch.zeros_like(offsets)
        plain = torch.zeros_like(offsets)
    for i, step in enumerate(steps):
        ids, teacher = probes[i % len(probes)]
        # Differentiate at the last transmitted grid point, but accumulate sub-bin updates in FP32.
        point = _round_fit(offsets, path[-1], round_gaps) if round_gaps is not None and i else offsets
        with torch.enable_grad():
            trial = channel.transform(decoded, point, kinds, rotary, centered, gate, laplacian=laplacian,
                                      partner=paired.partner if paired is not None else None)
            writes = [] if match is not None else None
            logits, values = distill._log_probs(model, trial, ids, track_cache=True, position_ids=position_ids,
                                                attention_mask=attention_mask, writes=writes,
                                                append_positions=append_positions)
            student = _read(logits[:, :64], ids[:, :64], objective)
            if minimax is not None:
                teacher, student = teacher[i % 2::2], student[i % 2::2]
            if credit is not None:
                from notes.lag_pq import source_credit
                loss = source_credit.loss(teacher, student, credit)
            elif projection is not None:
                target, lead, counts = projection
                deficit = (teacher - student).clamp_min(0).square()
                loss = decision.loss(logits.reshape(8, 8, -1)[:, 3:7], target, lead, deficit, counts)
            else:
                loss = (_loss(teacher, student, objective) if span_errors is None else
                        _span_huber(teacher, student, span_errors))
            if branch is not None:
                extra, active = branch_distill.divergence(branch[0], logits, *branch[1:])
                grad = branch_distill.gradient(loss, extra, point, stats)
                if grad is None:
                    return None
                stats["fork_steps"].append((float(loss.detach()), float(extra.detach()), active))
                del extra
            elif match is not None:
                grad = match.gradient(loss, point, writes)
            elif gate is not None and i == 0:
                grad, common = torch.autograd.grad(loss, (point, gate.free))
                grad = gate.choose(grad, common, stats)
            elif paired is not None and i == 0:
                grad, *grads = torch.autograd.grad(loss, (point, *values))
                paired.choose(decoded, grads, grad, step, stats)
                del grads
            elif sources is not None and i == 0:
                grad, *grads = torch.autograd.grad(loss, (point, *values))
                n = decoded[0][1].size(2)
                rows = _probes(torch.arange(n, device=device)[None])[0].view(8, 8)[:, 4:].flatten()
                sources.append(torch.cat([g[0].index_select(1, rows) for g in grads]).transpose(0, 1).float())
                del grads
            else:
                grad, = torch.autograd.grad(loss, point)
        if null_stats is not None and i == 0:
            weights = 2 * (teacher - student.detach()).clamp_min(0) / student.numel()
        del trial, logits, student, loss, values, writes
        if not torch.isfinite(grad).all():
            raise ValueError("nonfinite channel gradient")
        if minimax is not None:
            if i % 2 == 0:
                first = grad
                continue
            direction = _minimax(first, grad, minimax)
            offsets.sub_(steps[i-1] * direction)
            path.append(channel.pack(offsets))
            offsets.sub_(step * direction)
        elif null_stats is not None and i == 0:
            from notes.lag_pq import source_null
            direction = source_null.first(model, decoded, ids, point, kinds, grad, weights, step, null_stats)
            offsets.sub_(step * direction)
        elif carry is not None:
            pulse, remainder, rounded = _fractional(grad, remainder)
            offsets.sub_(step * pulse)
            # This shadow sees the same gradients, not a second optimization trajectory.
            plain.sub_(step * rounded)
        elif balance is None:
            sign = grad.sign()
            if votes is not None:
                _vote(votes, sign)
            offsets.sub_(step * sign)
        else:
            direction = _zero_sum(grad)
            assert (direction[:, 0].sum(-1) == 0).all()
            offsets.sub_(step * direction)
            balance.append((int((direction[:, 0] != grad[:, 0].sign()).sum()),
                            float(offsets[:, 0].mean(-1).abs().max())))
        if path is not None:
            path.append(channel.pack(offsets))
            if carry is not None:
                diff = pulse - rounded
                packed = path[-1] ^ channel.pack(plain)
                changed = (packed & 15).count_nonzero() + (packed >> 4).count_nonzero()
                carry.append(dict(pulses=int(pulse.count_nonzero()), different=int(diff.count_nonzero()),
                                  linear=-step * float((grad.double() * diff).sum()), packed=int(changed),
                                  residual=float(remainder.abs().max())))
    return channel.pack(offsets) if path is None else path[-1]


def _stable(fn, *args, **kwargs):
    enabled = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        return fn(*args, **kwargs)
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn)


@torch.enable_grad()
def _descent(model, decoded, probe, kinds, initial):
    ids, teacher = probe
    point = torch.zeros((len(decoded), len(kinds), 8, 128), device=ids.device, requires_grad=True)
    trial = channel.transform(decoded, point, kinds)
    logits, _ = distill._log_probs(model, trial, ids, track_cache=True)
    loss = _loss(teacher, _read(logits, ids))
    if not math.isclose(float(loss.detach()), initial, rel_tol=1e-5, abs_tol=1e-8):
        raise ValueError("inconsistent zero-offset loss")
    grad, = torch.autograd.grad(loss, point)
    return -grad.flatten().cpu().double() / initial


def _copy_heads(gradients, source):
    energy = torch.cat([g[0, :, 1:].float().square().sum(-1) for g in gradients])
    total = energy.sum(1)
    # Source indices are absolute. Column zero of energy is prefix position one.
    selected = energy[:, source - 1].sum(1)
    if not torch.isfinite(total).all():
        raise ValueError("nonfinite copy gradient")
    excess = (selected - total * (len(source) / energy.size(1))).clamp_min(0)
    scores = torch.where(total > 1e-12, excess / (total + .01 * total.mean() + 1e-12), 0.)
    mean = scores.mean()
    heads = torch.where(mean > 0, .75 + .25 * scores / mean.clamp_min(1e-30), 1.)
    stats = dict(copy_heads=int((scores > 0).sum()), copy_mean=float(mean), copy_peak=float(scores.max()),
                 copy_share=float(selected.sum() / total.sum().clamp_min(1e-30)))
    return heads, stats


def _copy_gain(model, kv, ids, blocks):
    positions, _ = _probes(torch.arange(ids.size(1), device=ids.device)[None])
    excerpt = ids[:, positions[0]]
    with torch.enable_grad():
        logits, values = distill._log_probs(model, kv, excerpt, grad=True)
        gradients = torch.autograd.grad(_read(logits, excerpt).mean(), values)
    source = positions.view(8, 8)[:, 4:].flatten()
    heads, stats = _copy_heads(gradients, source)
    if stats["copy_heads"]:
        gain = torch.cat([rates._project(block[1], block[2], h)
                          for block, h in zip(blocks, heads.split(144), strict=True)]).half()
    else:
        gain = heads.new_ones(2048, dtype=torch.float16)
    stats.update(copy_min_scale=float(gain.min()), copy_max_scale=float(gain.max()),
                 copy_changed=int((gain != 1).sum()))
    return gain, stats


def check_copy_gradient():
    positions = torch.arange(193, device="cuda")[None]
    fit, check = _probes(positions)
    source = fit.view(8, 8)[:, 4:].flatten()
    assert source.tolist() == [1 + 16 * i + j for i in range(8) for j in range(4, 8)]
    g = torch.zeros(1, 4, 129, 1, device="cuda")
    g[:, :, 0] = 100
    g[:, 1, check[0]] = 1
    g[:, 2, 1:] = 1
    g[:, 3, source] = 1e-8
    heads, stats = _copy_heads([g], source)
    assert stats["copy_heads"] == 0 and (heads == 1).all()
    g[:, 0, source] = 1
    heads, stats = _copy_heads([g], source)
    expected_share = (32 + 32) / (32 + 64 + 128)
    assert stats["copy_heads"] == 1 and abs(stats["copy_share"] - expected_share) < 1e-6
    torch.testing.assert_close(heads, g.new_tensor([1.75, .75, .75, .75]))
    g[:, 0, 1] = torch.inf
    try:
        _copy_heads([g], source)
    except ValueError:
        pass
    else:
        raise AssertionError("accepted nonfinite gradient")


def factory(parent, name, cap, model=None):
    if name in ("causal_query", "paired_secant", "paired_value_gain", "layer_zero_key", "pair_detail", "depth_path", "joint_selection", "query_basis", "lexical_v0", "cross_step", "source_null", "conditional_key", "nested_key", "co_read", "dq_v", "two_symbol", "path_filter", "mixed_side", "predictor_flip", "joint_mask", "masked_table", "subspace_exchange", "parseval_k", "lag_contrast", "spatial_gate", "v_factor", "novelty_contrast", "quartet_match", "conditional_grid", "key_pulses", "key_procrustes", "zero_jacobian", "shared_adapter", "crossfit_values", "continuation_mass"):
        aligned = factory(parent, "aligned_pair", cap, model)
        aligned.exchange_k = name if name in ("subspace_exchange", "parseval_k") else False
        aligned.cross_step = name == "cross_step"
        aligned.null_first = name == "source_null"
        aligned.co_read = name == "co_read"
        aligned.dq_v = name == "dq_v"
        aligned.two_symbol = name == "two_symbol"
        aligned.conditional_key = name == "conditional_key"
        aligned.nested_key = name == "nested_key"
        aligned.predictor_flip = name == "predictor_flip"
        aligned.joint_mask = name == "joint_mask"
        aligned.masked_table = name == "masked_table"
        aligned.mixed_side = name == "mixed_side"
        aligned.lag_mix = name == "lag_contrast"
        aligned.spatial = name == "spatial_gate"
        aligned.filter_values = name == "path_filter"
        aligned.paired_gain = name == "paired_value_gain"
        aligned.binary_v = name == "v_factor"
        aligned.novelty_v = name == "novelty_contrast"
        aligned.quartet_match = name == "quartet_match"
        aligned.conditional_grid = name == "conditional_grid"
        aligned.key_pulses = name == "key_pulses"
        if name in ("causal_query", "depth_path", "joint_selection", "pair_detail"):
            aligned.query_window = 0
        aligned.post_repair = {"causal_query": causal_query, "paired_secant": paired_secant, "depth_path": depth_path, "layer_zero_key": layer_zero_key, "pair_detail": pair_detail, "joint_selection": joint_selection, "query_basis": query_basis, "lexical_v0": lexical_v0, "shared_adapter": shared_adapter, "crossfit_values": crossfit_values, "continuation_mass": continuation_mass, "key_procrustes": key_procrustes, "zero_jacobian": zero_jacobian}.get(name)
        return aligned
    if name == "cue_contrast":
        return cue_contrast.factory(factory(parent, "aligned_pair", cap, model), cap)
    if name == "probit_transport":
        return probit_transport.factory(factory(parent, "aligned_pair", cap, model), cap)
    if name == "copy_margin":
        return copy_margin.factory(factory(parent, "aligned_pair", cap, model), cap, model)
    if name == "projected_value":
        return projected_value.factory(factory(parent, "aligned_pair", cap, model), cap, model)
    if name == "live_shift":
        return live_shift.factory(factory(parent, "aligned_pair", cap, model), cap, model, _probes, _stable)
    if name == "active_v":
        return active_v.factory(factory(parent, "aligned_pair", cap, model), cap)
    if name == "temporal_dct":
        return temporal_dct.factory(factory(parent, "aligned_pair", cap, model), cap)
    if name == "suffix_residual":
        return suffix_residual.factory(factory(parent, "aligned_pair", cap, model), cap)
    if name in ("joint_kl", "mass_k"):
        return joint.factory(factory(parent, "aligned_pair", cap, model), cap, mass_k=name == "mass_k")
    stable = name in STABLE or name in COVERAGE or name in PATH
    policy = STABLE.get(name, "copy_both") if stable else name
    kinds = channel.PROFILES["copy_both" if policy in SHRINK else policy]
    rotary = channel.ROTARY.get(name, 0)
    objective = name if name in MARGIN else None

    class Recall(parent):
        root_weight = ROOT.get(name, 1.)
        information = name if name in INFORMATION else None
        signed_order = name in SURPRISE
        far_kind = FAR.get(name)
        key_plane = name == "key_plane"
        cross_step = False
        null_first = False
        spatial = False
        filter_values = False
        paired_gain = False
        post_repair = None
        deadzone_v = name == "deadzone_v"
        v_pair = name == "v_pair"
        walsh_v = name == "walsh_v"
        sparse_lift = name == "sparse_lift"
        prefix_split = name == "prefix_split"
        key_swap = name == "key_swap"
        gram_gain = name == "gram_gain"
        reflect_k = name == "reflect_k"
        suffix_pair = name == "suffix_pair"
        angle_pair = name == "angle_pair"
        four_detail = name == "four_detail"
        root_pair = name == "root_pair"
        shared_side = name == "shared_side"
        aligned_mode = name if name in pairing.ALIGNED else None
        if shared_side or name in ("trellis_side", "support_k", "value_key", "deadzone_v", "suffix_pair", "copy_gradient", "prefix_split",
                    "span_huber", "round_fit", "four_detail", "root_pair", "cue_fit", "key_swap", "ternary_v", "v_pair", "gap_fit",
                    "block_fit", "gram_gain", "reflect_k", "walsh_v", "sparse_lift", "zero_sum", "write_distill", "branch_distill", "decision_projection", "gate_contrast", "minimax_fit", "center_v", "angle_pair", "depth_key", "route_var", *omitted_side.PROFILES, "row_kl", "gradient_response"):
            aligned_mode = "aligned_pair"

        def unpack(self, extra):
            if name == "trellis_side" and len(extra[1]) == 2:
                return trellis_side.unpack(extra[1], extra[0])
            return super().unpack(extra)

        def _side_wire(self, base, packed, gain, budget, projected, restored):
            wire = super()._side_wire(base, packed, gain, budget, projected, restored)
            if name == "trellis_side":
                return trellis_side.select(base, wire, projected, restored, cap * base[0], self.last_stats)
            if self.shared_side:
                buf = io.BytesIO()
                torch.save((base, wire), buf)
                self.last_stats["original_sha256"] = hashlib.sha256(buf.getbuffer()).hexdigest()
                wire = side.share(base, wire, projected, restored, cap * base[0], self.last_stats)
            if name == "refill_step" and base[0] >= 193:
                self.last_stats.update(initial_groups=len(wire[1]))
                wire = _refill(base, packed, gain, wire, cap * base[0])
            return wire

        @torch.no_grad()
        def compress(self, kv, queries, info):
            if self.signed_order:
                ids = info["input_ids"]
                logits = model(input_ids=ids[:, :-1], use_cache=False, logits_to_keep=ids.size(1)-1).logits
                info = dict(info, precision_mask=_surprise(logits, ids, SURPRISE[name]))
                del logits
            if name == "copy_gradient" and kv[0][0].size(2) >= 193:
                gain, stats = _stable(_copy_gain, model, kv, info["input_ids"], self.blocks)
                body = super().compress(kv, queries, info, key_gain=gain)
                self.last_stats.update(stats)
            elif self.post_repair in (causal_query, paired_secant, depth_path, joint_selection, pair_detail):
                tail = [q[:, :, -64:].contiguous() for q in queries]
                if self.post_repair in (causal_query, paired_secant, depth_path):
                    body, decoded = depth_path.encode(parent, self, kv, tail, dict(info, query_window=64))
                else:
                    body = super().compress(kv, tail, dict(info, query_window=64))
            else:
                body = super().compress(kv, queries, info)
            if self.mixed_side:
                self.last_stats["side_groups"] = self.last_stats["binary_groups"] + self.last_stats["full_groups"]
            if name == "trellis_side" and self.last_stats["trellis"]:
                self.last_stats["side_groups"] = 4 * (body[0][0] - 1)
            if name in ("aligned_pair", "trellis_side", "v_pair", "walsh_v", "sparse_lift", "root_pair", "angle_pair", "reflect_k"):
                stream = io.BytesIO()
                torch.save(body[0][3][4][1:4], stream)
                self.last_stats["key_sha256"] = hashlib.sha256(stream.getbuffer()).hexdigest()
                if name in ("aligned_pair", "trellis_side", "root_pair"):
                    delta = body[0][3][4][3]
                    if (self.conditional_grid or self.key_pulses or self.exchange_k) and isinstance(delta, tuple):
                        delta = delta[0]
                    self.last_stats["k_step"] = float(delta)
                    if self.key_pulses:
                        stream = io.BytesIO()
                        torch.save((*body[0][3][4][1:3], delta), stream)
                        self.last_stats["coarse_sha256"] = hashlib.sha256(stream.getbuffer()).hexdigest()
                if name == "aligned_pair":
                    stream = io.BytesIO()
                    torch.save((body[0][3][3], body[0][3][4][:4]), stream)
                    self.last_stats["entropy_sha256"] = hashlib.sha256(stream.getbuffer()).hexdigest()
            if name in ("aligned_pair", "trellis_side", "walsh_v", "sparse_lift", "root_pair", "angle_pair"):
                stream = io.BytesIO()
                torch.save(body[0][3][3], stream)
                self.last_stats["v_sha256"] = hashlib.sha256(stream.getbuffer()).hexdigest()
            if name in ("aligned_pair", "gram_gain"):
                stream = io.BytesIO()
                torch.save(body[0][3][4][2:], stream)
                self.last_stats["symbols_sha256"] = hashlib.sha256(stream.getbuffer()).hexdigest()
            if name in ("aligned_pair", "shared_side"):
                buf = io.BytesIO()
                torch.save((body[0], body[1][0], body[1][2]), buf)
                self.last_stats["main_mask_table_sha256"] = hashlib.sha256(buf.getbuffer()).hexdigest()
            if name in ("aligned_pair", "trellis_side", "shared_side", "span_huber", "round_fit", "four_detail", "root_pair", "cue_fit", "key_swap",
                        "gap_fit", "block_fit", "gram_gain", "reflect_k", "walsh_v", "sparse_lift", "zero_sum", "write_distill", "branch_distill", "decision_projection", "gate_contrast", "minimax_fit", "center_v", "angle_pair", "depth_key", "route_var", *omitted_side.PROFILES, "row_kl", "gradient_response"):
                buf = io.BytesIO()
                torch.save(body, buf)
                self.last_stats["body_sha256"] = hashlib.sha256(buf.getbuffer()).hexdigest()
                if self.sparse_lift:
                    self.last_stats["lift_wire"] = 0
                    if self.last_stats["lift_edges"]:
                        main, wire = body
                        scale, *rest = main[3][4]
                        plain = (*main[:3], (*main[3][:4], (scale[0], *rest)))
                        self.last_stats["lift_wire"] = buf.tell() - response._size((plain, wire))
            n = body[0][0]
            self.last_stats.update(accepted=False, fit=False, over_budget=False)
            if self.spatial:
                self.last_stats.update(spatial_sent=0, spatial_rows=0, spatial_bytes=0)
            if name in DISTANT:
                self.last_stats.update(distant_rows=0)
            if name == "support_k":
                self.last_stats.update(support_heads=0)
            if name == "value_key":
                self.last_stats.update(vk_heads=0)
            if name == "depth_key":
                self.last_stats.update(depth_key.EMPTY_STATS)
            if name == "route_var":
                self.last_stats.update(route_heads=0, full_before=[0.] * 3, full_after=[0.] * 3, robust_gain=[0.] * 3)
            if name == "row_kl":
                self.last_stats.update(row_kl.EMPTY)
            sources = [] if name == "gradient_response" else None
            if sources is not None:
                self.last_stats.update(gradient_response.EMPTY)
            if name in omitted_side.PROFILES:
                self.last_stats.update(side_rows=0, side_heads=0, side_counts=[0] * 4, side_before=0., side_after=0.)
                if name in ("consensus_fit", "sparse_fit"):
                    self.last_stats["rescued"] = False
                if name == "greedy_regret":
                    self.last_stats["switched"] = False
                if name == "ternary_side":
                    self.last_stats["side_zeros"] = 0
                if name == "paired_side":
                    self.last_stats["side_paired"] = 0
                if name == "flank_side":
                    self.last_stats.update(flank_eligible=0, flank_rows=0, flank_gain=0.)
            if n < 193:
                return body, None
            context = info["input_ids"] if self.post_repair is causal_query else None
            if self.post_repair is paired_secant:
                ids = info["input_ids"]
                context = _probes(ids, 1)[0], ids[:, -64:] if info.get("check_symbols") else None
            if self.post_repair in (lexical_v0, layer_zero_key):
                lexical_v0.check_tokens(body, info["input_ids"][0, 1:])
            if self.post_repair in (shared_adapter, crossfit_values):
                decoded, context = shared_adapter.read(self, parent.decompress, body)
                if self.post_repair is crossfit_values:
                    context = (*context, info["input_ids"][0, 1:-64])
            elif name == "zero_innovation":
                decoded, received = zero_innovation.read(self, parent.decompress, body)
            elif self.post_repair not in (causal_query, paired_secant, depth_path):
                decoded = super().decompress(body)
            if name in ("aligned_pair", "trellis_side", "shared_side", "sparse_lift"):
                self.last_stats["synthesis_error"] = float(sum(
                    (x.float() - y.float()).square().sum() for a, b in zip(kv, decoded, strict=True)
                    for x, y in zip(a, b, strict=True)))
            if self.predictor_flip:
                from notes.lag_pq import predictor_flip
                actual = predictor_flip.loss(kv, decoded)
                assert torch.equal(actual, self.flip_expected)
                self.last_stats["verified_mask_loss"] = float(actual.sum())
                del self.flip_expected
            if self.joint_mask:
                before_predictor = self._restore(body)
                error = 0.
                for idx, *_ in self.side:
                    layer, kind, head = idx // 16, (idx // 8) % 2, idx % 8
                    diff = kv[layer][kind][0, head, 1:].double() - before_predictor[layer][kind][0, head, 1:].double()
                    error = error + diff.square().sum()
                del before_predictor
                assert math.isclose(float(error), self.last_stats["mask_after"], rel_tol=1e-12)
                self.last_stats["verified_mask_loss"] = float(error)
            if self.binary_v or self.novelty_v or self.mixed_side or self.predictor_flip or self.joint_mask or name == "trellis_side":
                assert torch.equal(torch.stack([t[:, :, 0] for pair in kv for t in pair]),
                                   torch.stack([t[:, :, 0] for pair in decoded for t in pair]))
                self.last_stats["exact_sink"] = True
            factors = None
            if name in subspace.PROFILES:
                kind = subspace.PROFILES[name]
                self.last_stats.update(svd_rank=0)
                proposal = subspace.fit(kv, decoded, kind, body, cap * n)
                if proposal is not None:
                    updated = subspace.apply(decoded, proposal, kind)
                    before = radial.error(kv, decoded, kind)
                    after = radial.error(kv, updated, kind)
                    if not all(map(math.isfinite, (before, after))):
                        raise ValueError("nonfinite subspace error")
                    self.last_stats.update(error_before=before, error_after=after)
                    if after < before:
                        decoded, factors = updated, proposal
                        self.last_stats.update(svd_rank=factors[2].numel())
                    del updated
            paired = None
            if self.paired_gain and paired_value_gain.prepare(body, cap * n, self.last_stats):
                paired = paired_value_gain.Fit(kv)
            laplacian = None
            if self.filter_values:
                laplacian = path_filter.prepare(decoded, body, cap * n, self.last_stats)
            gate = gate_contrast.Gate(decoded) if name == "gate_contrast" else None
            centered = None
            if name == "center_v":
                centered = channel.centered_values(decoded, *body[0][3][1:3], self.last_stats)
            views = 3 if name in COVERAGE and n - 65 >= 16 * 24 else 1
            spans = [_probes(info["input_ids"], i) for i in range(views)]
            if name == "cue_fit":
                spans[0] = _cue_fit(info["input_ids"], self.last_stats), spans[0][1]

            append_positions = None
            if name == "intact_boundary":
                limit = model.config.max_position_embeddings
                append_positions = _gap_positions(n, limit, info["input_ids"].device)
                self.last_stats.update(position_limit=limit, history=n if append_positions is not None else n - 64)

            def read(cache, ids, step=None):
                logp = distill._log_probs(model, cache, ids, append_positions=append_positions)[0]
                if step is not None and name == "greedy_regret":
                    regrets[step] = _regret(held_rows, logp.reshape(8, 8, -1)[:, 3:7])
                return _read(logp, ids, objective)

            projection = None
            match = branch = None
            if name == "branch_distill":
                (ids, _), = spans
                teacher = distill._log_probs(model, kv, ids)[0]
                fit = [(ids, _read(teacher, ids))]
                student = distill._log_probs(model, decoded, ids)[0]
                at, tokens = branch_distill.forks(teacher, student, model.config.bos_token_id)
                self.last_stats.update(fork_count=at.numel(), fork_weight=0., fork_steps=[])
                del teacher, student
            elif name == "write_distill":
                (ids, _), = spans
                writes = []
                logp, _ = distill._log_probs(model, kv, ids, writes=writes)
                fit = [(ids, _read(logp, ids))]
                match = write_distill.Match(writes)
                del logp, writes
            elif name == "decision_projection":
                (ids, _), = spans
                logp = distill._log_probs(model, kv, ids)[0]
                fit = [(ids, _read(logp, ids))]
                target = ids.reshape(8, 8)[:, 4:, None]
                lead = decision.margin(logp.reshape(8, 8, -1)[:, 3:7], target)
                projection = target, lead, []
                self.last_stats.update(winners=int((lead > 0).sum()), dominant=projection[2])
                del logp
            else:
                fit = [(ids, read(kv, ids)) for ids, _ in spans]
            path = [] if name in PATH else None
            if stable:
                self.last_stats.update(views=views)
                probes = fit if name == "span_cycle" else fit[:1]
                positions = None
                mask = None
                if name == "branch_distill" and at.numel():
                    seq, positions, mask = branch_distill.tree(ids, n - 64, at, tokens)
                    target = distill._log_probs(model, kv, seq, position_ids=positions, attention_mask=mask)[0]
                    probes = [(seq, _read(target[:, :64], ids))]
                    branch = target, at, tokens
                if name == "block_fit":
                    ids, original = fit[0]
                    mask = _block_mask(n, ids.device)
                    teacher, _ = distill._log_probs(model, kv, ids, attention_mask=mask)
                    target = _read(teacher, ids)
                    probes = [(ids, target)]
                    self.last_stats.update(visible=int(mask.sum()), target_delta=float((target - original).abs().max()))
                    del teacher
                if name == "gap_fit":
                    ids = fit[0][0]
                    limit = model.config.max_position_embeddings
                    positions = _gap_positions(n, limit, ids.device)
                    self.last_stats.update(fit_shift=64 if positions is not None else 0, position_limit=limit)
                    if positions is not None:
                        # Only the gradient uses shifted targets. Score every checkpoint on the original views.
                        teacher, _ = distill._log_probs(model, kv, ids, position_ids=positions)
                        probes = [(ids, _read(teacher, ids))]
                        del teacher
                credit = None
                if name == "source_credit":
                    from notes.lag_pq import source_credit
                    credit = source_credit.measure(model, kv, *fit[0], self.last_stats)
                errors = [] if name == "span_huber" else None
                gaps = [] if name == "round_fit" else None
                balance = [] if name == "zero_sum" else None
                minimax = [] if name == "minimax_fit" else None
                votes = {} if name == "consensus_fit" else None
                code = _stable(_fit, model, decoded, probes, kinds, path, rotary=rotary, objective=objective,
                               span_errors=errors, round_gaps=gaps, position_ids=positions, attention_mask=mask,
                               balance=balance, centered=centered, minimax=minimax, votes=votes, sources=sources,
                               projection=projection, gate=gate, stats=self.last_stats, match=match, branch=branch,
                               laplacian=laplacian, credit=credit, append_positions=append_positions,
                               carry=self.last_stats.setdefault("carry", []) if name == "fractional_carry" else None,
                               null_stats=self.last_stats.setdefault("source", {}) if self.null_first else None, paired=paired)
                if code is None:
                    assert branch is not None and not path
                    code = _stable(_fit, model, decoded, fit, kinds, path)
                if match is not None:
                    match.report(self.last_stats)
                if name == "aligned_pair":
                    self.audit_grids = path[0], path[-1]
                if name in ("omitted_side", "source_credit"):
                    self.first_grid = path[0]
                if name in ("aligned_pair", "write_distill", "branch_distill", "omitted_side", "fractional_carry", "intact_boundary", "source_credit", "rank_transfer", "key_envelope", "sparse_fit"):
                    self.last_stats["path_sha256"] = [hashlib.sha256(q.numpy().tobytes()).hexdigest() for q in path]
                if minimax is not None:
                    self.last_stats["minimax"] = minimax
                if balance is not None:
                    self.last_stats["balance"] = balance
                if gaps is not None:
                    self.last_stats["round_gaps"] = gaps
                if errors is not None:
                    self.last_stats["span_errors"] = errors
                self.last_stats.update(full_sha256=hashlib.sha256(code.numpy().tobytes()).hexdigest())
            else:
                code = _fit(model, decoded, fit, kinds)
            partner = paired.partner if paired is not None else None
            candidate = (body, code)
            if gate is not None and gate.flip.any():
                candidate = body, code, torch.zeros(36, dtype=torch.uint8)
            if response._size(candidate) > cap * n:
                self.last_stats.update(over_budget=True)
                if name in ("intact_boundary", "fractional_carry", "sparse_fit"):
                    buf = io.BytesIO()
                    torch.save((body, None), buf)
                    self.last_stats.update(first_wire=buf.tell(), first_sha256=hashlib.sha256(buf.getbuffer()).hexdigest())
                    return body, None
                if name == "key_envelope":
                    from notes.lag_pq import key_envelope
                    return key_envelope.fallback(self.last_stats, (body, None))
                if self.post_repair is not None:
                    return self._repair(kv, decoded, queries, self._inner(body, None), cap * n, context)
                if name == "pooled_values":
                    from notes.lag_pq import pooled_values
                    return pooled_values.refit(self.frozen_ops, self.side, kv, decoded, self._inner(body, None),
                                               self.last_stats)
                if name == "centered_readout":
                    from notes.lag_pq import centered_readout
                    return centered_readout.unchanged(self._inner(body, None), self.last_stats)
                if name == "residual_byte":
                    from notes.lag_pq import residual_byte
                    return residual_byte.extend(self.frozen_ops, self.side, kv, decoded, self._inner(body, None),
                                                cap * n, self.last_stats)
                if name == "disjoint_side":
                    packet = self._inner(body, None)
                    digest = self.last_stats["inner_sha256"]
                    self.last_stats.update(first_wire=self.last_stats["inner_bytes"], first_sha256=digest,
                                           packed_sha256=digest, extras=0, beside=0, fresh=0, extra_gain=0., single_gain=0.)
                    return packet
                if name in ("aligned_pair", "trellis_side", "gradient_response"):
                    return self._inner(body, None)
                if name == "ternary_v":
                    return ternary.repair(kv, decoded, queries, (body, None), cap * n, self.last_stats)
                return body, None
            trial = channel.apply(decoded, code, kinds, rotary, centered, gate, laplacian=laplacian, partner=partner)
            if name == "greedy_regret":
                (_, ids), = spans
                logp = distill._log_probs(model, kv, ids)[0]
                held = [(ids, _read(logp, ids))]
                held_rows = logp.reshape(8, 8, -1)[:, 3:7].contiguous()
                del logp
                regrets = [None] * len(path)
            else:
                held = [(ids, read(kv, ids)) for _, ids in spans]
            if objective:
                counts = [int((scores[1] > 0).sum()) for _, scores in (fit[0], held[0])]
                self.last_stats.update(positive_margins=counts)

            def mean_loss(cache, probes, step=None):
                return sum(float(_loss(y, read(cache, ids, step), objective)) for ids, y in probes) / len(probes)

            def losses(cache, step=None):
                return mean_loss(cache, fit), mean_loss(cache, held, step)

            a, b = losses(decoded)
            c, d = losses(trial, -1)
            if not all(map(math.isfinite, (a, b, c, d))):
                raise ValueError("nonfinite recall loss")
            if path is not None:
                scores = [losses(channel.apply(decoded, q, kinds, rotary, centered, gate, laplacian=laplacian, partner=partner), i)
                          for i, q in enumerate(path[:-1])] + [(c, d)]
                index = _checkpoint(a, b, scores)
                if name == "greedy_regret":
                    original = index
                    index = _override(a, b, scores, original, regrets)
                    self.last_stats.update(regrets=regrets, switched=index != original,
                                           original_step=None if original is None else original + 1)
                self.last_stats.update(path_losses=scores, chosen_step=None if index is None else index + 1)
                if index is not None:
                    code, (c, d) = path[index], scores[index]
                    assert response._size((body, code)) <= cap * n
                elif name == "sparse_fit" and a > 0 and b > 0:
                    left = _stable(_descent, model, decoded, fit[0], kinds, a)
                    right = _stable(_descent, model, decoded, held[0], kinds, b)
                    alternatives = []
                    for grid, trial_info in sparse_fit.proposals(left, right, path, self.last_stats):
                        assert response._size((body, grid)) <= cap * n
                        pair = losses(channel.apply(decoded, grid, kinds))
                        trial_info["losses"] = pair
                        alternatives.append((grid, pair))
                    winner = _checkpoint(a, b, [pair for _, pair in alternatives])
                    if winner is not None:
                        code, (c, d) = alternatives[winner]
                        self.last_stats["rescued"] = True
                        if n - 65 >= 16 * 24:
                            extra = [(ids, read(kv, ids)) for ids in _probes(info["input_ids"], 2)]
                            check = (mean_loss(decoded, extra), mean_loss(channel.apply(decoded, code, kinds), extra))
                            if not all(map(math.isfinite, check)):
                                raise ValueError("nonfinite diagnostic loss")
                            self.last_stats["sparse"]["diagnostic"] = check
                elif name == "consensus_fit":
                    proposal = _consensus(votes, path, self.last_stats)
                    if proposal is not None:
                        assert response._size((body, proposal)) <= cap * n
                        pair = losses(channel.apply(decoded, proposal, kinds))
                        self.last_stats["vote_losses"] = pair
                        if _checkpoint(a, b, [pair]) is not None:
                            code, (c, d) = proposal, pair
                            self.last_stats["rescued"] = True
                if self.cross_step:
                    self.base_code = None if index is None else path[index]
                    proposal = _cross_step(a, b, path, scores, lambda q: losses(channel.apply(decoded, q, kinds)),
                                           self.last_stats)
                    if proposal is not None:
                        code, (c, d) = proposal
                        assert response._size((body, code)) <= cap * n
            accept = c < a and d < b
            if accept and policy in SHRINK:
                self.last_stats.update(full_fit=c, full_check=d)
                code, scale, (c, d) = _select(policy, code, decoded, losses, (a, b), (c, d),
                                              model, kv, info["input_ids"])
                self.last_stats.update(scale=scale)
                assert response._size((body, code)) <= cap * n
            self.last_stats.update(accepted=accept, fit=True, old_fit=a, old_check=b, new_fit=c, new_check=d)
            if accept and name in SECOND and n - 65 >= 16 * 24:
                extra = [(ids, read(kv, ids)) for ids in _probes(info["input_ids"], SECOND[name])]
                proposal = _stable(_fit, model, decoded, extra[:1], kinds, None, start=code)
                prior = channel.apply(decoded, code, kinds)
                updated = channel.apply(decoded, proposal, kinds)
                before = [mean_loss(prior, [p]) for p in extra]
                after = [mean_loss(updated, [p]) for p in extra]
                primary = losses(updated)
                if not all(map(math.isfinite, (*before, *after, *primary))):
                    raise ValueError("nonfinite refinement loss")
                take = (after[0] < before[0] and after[1] < before[1]
                        and _retains((a, b), (c, d), primary))
                self.last_stats.update(refined=take, extra_before=before, extra_after=after, primary_trial=primary,
                                       initial_sha256=hashlib.sha256(code.numpy().tobytes()).hexdigest())
                if take:
                    assert response._size((body, proposal)) == response._size((body, code))
                    code = proposal
            if accept and centered is not None:
                chosen = channel.apply(decoded, code, kinds, centered=centered)
                changed = [(a != b).any(dim=(0, 1, 3)) for (_, a), (_, b) in zip(decoded, chosen, strict=True)]
                self.last_stats["changed_v"] = int(torch.stack(changed).any(0).sum())
            if accept and laplacian is not None:
                path_filter.measure(decoded, code, laplacian, self.last_stats)
            elif accept and name in ("aligned_pair", "zero_sum"):
                self.last_stats["max_key_mean"] = float(channel.offsets(code[:, 0]).mean(-1).abs().max())
            if accept and stable:
                self.last_stats.update(sent_sha256=hashlib.sha256(code.numpy().tobytes()).hexdigest())
            if gate is not None and accept:
                return gate.packet(decoded, body, code, cap * n, self.last_stats)
            if name in ("aligned_pair", "trellis_side", "gradient_response"):
                packet = self._inner(body, code if accept else None)
                if paired is not None:
                    return paired.packet(packet, decoded, cap * n, self.last_stats)
                if self.spatial:
                    ids, teacher = fit[0]

                    def fit_loss(cache):
                        logits = distill._log_probs(model, cache, ids, track_cache=True)[0]
                        return _loss(teacher, _read(logits, ids))

                    return spatial_gate.refine(packet, decoded, path, _stable, fit_loss, losses,
                                               cap * n, self.last_stats)
                if self.post_repair is not None:
                    current = channel.apply(decoded, packet[1], kinds)
                    return self._repair(kv, current, queries, packet, cap * n, context)
                if sources is None:
                    return packet
                current = channel.apply(decoded, packet[1], kinds)
                return gradient_response.repair(kv, current, sources[0], packet, cap * n, self.last_stats)
            if name in ("support_k", "value_key", "depth_key", "ternary_v", "route_var", *omitted_side.PROFILES, "row_kl"):
                packet = body, code if accept else None
                current = channel.apply(decoded, packet[1], kinds)
                if name == "row_kl":
                    return row_kl.repair(kv, current, queries, packet, cap * n, self.last_stats)
                if name in omitted_side.PROFILES:
                    if name == "pooled_values":
                        from notes.lag_pq import pooled_values
                        first = omitted_side.repair(self.frozen_ops, self.side, kv, current, self._inner(*packet),
                                                    cap * n, self.last_stats)
                        return pooled_values.refit(self.frozen_ops, self.side, kv, current, first, self.last_stats)
                    if name == "residual_byte":
                        from notes.lag_pq import residual_byte
                        first = omitted_side.repair(self.frozen_ops, self.side, kv, current, self._inner(*packet),
                                                    cap * n, self.last_stats)
                        return residual_byte.extend(self.frozen_ops, self.side, kv, current, first, cap * n,
                                                    self.last_stats)
                    if name in ("disjoint_side", "centered_readout"):
                        return omitted_side.repair(self.frozen_ops, self.side, kv, current, self._inner(*packet),
                                                   cap * n, self.last_stats, disjoint=name == "disjoint_side",
                                                   readout_queries=queries if name == "centered_readout" else None)
                    first = omitted_side.repair(self.frozen_ops, self.side, kv, current, packet, cap * n,
                                                self.last_stats, ternary=name == "ternary_side", paired=name == "paired_side")
                    if name in ("omitted_side", "fractional_carry", "intact_boundary", "source_credit", "flank_side", "consensus_fit", "energy_key", "joint_output", "zero_innovation", "greedy_regret", "rank_transfer", "key_envelope", "sparse_fit"):
                        buf = io.BytesIO()
                        torch.save(first, buf)
                        self.last_stats.update(first_wire=buf.tell(), first_sha256=hashlib.sha256(buf.getbuffer()).hexdigest())
                    if name == "key_envelope":
                        from notes.lag_pq import key_envelope
                        return key_envelope.extend(self, model, kv, current, first, cap * n)
                    if name == "rank_transfer":
                        from notes.lag_pq import rank_transfer
                        return rank_transfer.extend(self, model, current, first, fit, held, mean_loss, cap * n)
                    if name in ("energy_key", "joint_output", "zero_innovation"):
                        if len(first) == 3:
                            omitted_side.apply(self.frozen_ops, self.side, current, body[1][0], first[2])
                        if name == "zero_innovation":
                            return zero_innovation.extend(self, received, kv, current, first, cap * n, self.last_stats)
                        if name == "joint_output":
                            weights = (layer.self_attn.o_proj.weight for layer in model.model.layers)
                            return joint_output.extend(kv, current, queries, weights, first, cap * n, self.last_stats)
                        return energy_key.extend(kv, current, first, cap * n, self.last_stats)
                    if name == "flank_side" and len(first) == 3:
                        return flank.extend(self.frozen_ops, self.side, kv, current, first, cap * n,
                                            info["input_ids"][0].tolist(), self.last_stats)
                    return first
                if name == "route_var":
                    return route_var.repair(kv, current, queries, packet, cap * n, self.last_stats)
                if name == "ternary_v":
                    return ternary.repair(kv, current, queries, packet, cap * n, self.last_stats)
                if name == "value_key":
                    return value_key.repair(self.frozen_ops, kv, current, queries, packet, cap * n, self.last_stats)
                if name == "depth_key":
                    return depth_key.repair(self.frozen_ops, kv, current, queries, packet, cap * n, self.last_stats)
                return support.repair(kv, current, queries, packet, cap * n, self.last_stats)
            if name in DISTANT:
                packet = body, code if accept else None
                current = channel.apply(decoded, packet[1], kinds)
                labels = body[0][3][0] if name == "shared_v" else None
                return distant.repair(kv, current, queries, packet, cap * n, self.last_stats, labels,
                                      axis=name == "axis_k")
            if factors is not None:
                packet = body, code if accept else None, factors
                assert response._size(packet) <= cap * n
                return packet
            if accept and name in radial.PROFILES:
                kind = radial.PROFILES[name]
                current = channel.apply(decoded, code, kinds)
                factors = radial.fit(kv, current, kind)
                if response._size((body, code, factors)) <= cap * n:
                    adjusted = radial.apply(current, factors, kind)
                    before = radial.error(kv, current, kind)
                    after = radial.error(kv, adjusted, kind)
                    u, v = losses(adjusted)
                    if not all(map(math.isfinite, (before, after, u, v))):
                        raise ValueError("nonfinite radial loss")
                    take = after < before and u < a and v < b
                    self.last_stats.update(radial=take, error_before=before, error_after=after,
                                           radial_fit=u, radial_check=v)
                    if take:
                        return body, code, factors
            return body, code if accept else None

        def _repair(self, kv, current, queries, packet, limit, context):
            if self.post_repair is causal_query:
                return causal_query.repair(kv, current, queries, packet, limit, self.last_stats, model, context)
            if self.post_repair is paired_secant:
                return _stable(paired_secant.repair, kv, current, packet, limit, self.last_stats, model, *context)
            if self.post_repair in (shared_adapter, crossfit_values):
                return self.post_repair.repair(kv, current, queries, packet, limit, self.last_stats, context)
            if self.post_repair is layer_zero_key:
                return layer_zero_key.repair(self.frozen_ops, self.blocks[0], kv, current, packet, limit, self.last_stats)
            if self.post_repair is pair_detail:
                return pair_detail.repair(self.frozen_ops, kv, current, queries, packet, limit, self.last_stats)
            if self.post_repair in (depth_path, joint_selection):
                return self.post_repair.repair(kv, current, queries, packet, limit, self.last_stats, model)
            if self.post_repair in (continuation_mass, query_basis):
                return self.post_repair.repair(kv, current, queries, packet, limit, self.last_stats)
            return self.post_repair.repair(kv, current, packet, limit, self.last_stats)

        def _inner(self, body, code):
            buf = io.BytesIO()
            torch.save((body, code), buf)
            if (self.binary_v or self.novelty_v) and self.last_stats["factor_rank"]:
                assert buf.tell() <= self.last_stats["reserved_size"] <= cap * body[0][0]
                assert not self.last_stats["over_budget"]
            if self.co_read and self.last_stats["cr_used"]:
                assert buf.tell() <= self.last_stats["cr_reserved"] <= cap * body[0][0]
            if self.dq_v and self.last_stats["dq_used"]:
                assert buf.tell() <= self.last_stats["dq_reserved"] <= cap * body[0][0]
            if self.mixed_side and self.last_stats["binary_groups"]:
                assert buf.tell() <= self.last_stats["reserved_size"] <= cap * body[0][0]
            self.last_stats.update(inner_bytes=buf.tell(), inner_sha256=hashlib.sha256(buf.getbuffer()).hexdigest())
            if self.spatial:
                self.last_stats["spatial_sha256"] = self.last_stats["inner_sha256"]
            return body, code

        def decompress(self, packet):
            if self.paired_gain:
                return paired_value_gain.decode(packet, super().decompress)
            if self.post_repair in (query_basis, causal_query, paired_secant, depth_path, joint_selection, layer_zero_key, pair_detail) and (not isinstance(packet, tuple) or len(packet) not in (2, 3)):
                raise ValueError("invalid repair packet layout")
            if self.spatial and len(packet) == 3:
                body, code, bits = packet
                return spatial_gate.apply(super().decompress(body), body, code, bits)
            if name == "gate_contrast" and len(packet) == 3:
                body, code, bits = packet
                if code is None:
                    raise ValueError("gate flags without gains")
                decoded = super().decompress(body)
                gate = gate_contrast.Gate(decoded)
                gate.restore(bits)
                result = channel.apply(decoded, code, kinds, gate=gate)
                gate.validate(decoded, code)
                return result
            if self.post_repair in (shared_adapter, crossfit_values):
                if len(packet) not in (2, 3):
                    raise ValueError("invalid shared adapter packet")
                cache, context = shared_adapter.read(self, parent.decompress, packet[0])
                self.feature_sha256 = context[2]
                cache = channel.apply(cache, packet[1], kinds)
                if len(packet) == 3 and self.post_repair is crossfit_values:
                    cache, self.map_sha256 = crossfit_values.apply(cache, packet[2], context)
                    return cache
                return shared_adapter.apply(cache, packet[2], context) if len(packet) == 3 else cache
            if self.post_repair is layer_zero_key and len(packet) == 3:
                return layer_zero_key.apply(self.frozen_ops, self.blocks[0], self.decompress(packet[:2]), packet[0], packet[2])
            if self.post_repair is pair_detail and len(packet) == 3:
                return pair_detail.apply(self.frozen_ops, self.decompress(packet[:2]), packet[0], packet[2])
            if self.post_repair is lexical_v0 and len(packet) == 3:
                return lexical_v0.apply(self.decompress(packet[:2]), packet[0], packet[2])
            if self.post_repair is not None and len(packet) == 3:
                return self.post_repair.apply(self.decompress(packet[:2]), packet[2])
            if name == "gradient_response" and len(packet) == 3:
                return gradient_response.apply(self.decompress(packet[:2]), packet[2])
            if name == "zero_innovation" and len(packet) == 4:
                cache, received = zero_innovation.read(self, Recall.decompress, packet[:3])
                return zero_innovation.apply(self, received, cache, packet[0][0], packet[3])
            if name == "joint_output" and len(packet) == 4:
                return joint_output.apply(self.decompress(packet[:3]), packet[3])
            if name == "energy_key" and len(packet) == 4:
                return energy_key.apply(self.decompress(packet[:3]), packet[3])
            if name == "flank_side" and len(packet) == 4:
                cache = self.decompress(packet[:3])
                return omitted_side.apply(self.frozen_ops, self.side, cache, packet[0][1][0], packet[3],
                                          previous=packet[2][0])
            if name in ("support_k", "value_key", "depth_key", "ternary_v", "route_var", *omitted_side.PROFILES, "row_kl") and len(packet) == 3:
                body, code, patch = packet
                cache = channel.apply(super().decompress(body), code, kinds)
                if name == "ternary_v":
                    return ternary.apply(cache, patch)
                if name == "row_kl":
                    return signs.apply(cache, patch, distant_keys=True)
                if name in omitted_side.PROFILES:
                    if name == "key_envelope" and isinstance(patch, tuple) and len(patch) == 4:
                        from notes.lag_pq import key_envelope
                        return key_envelope.apply(self.frozen_ops, self.side, cache, body[1][0], patch)
                    if name == "rank_transfer" and isinstance(patch, tuple) and len(patch) == 4:
                        from notes.lag_pq import rank_transfer
                        return rank_transfer.apply(self.frozen_ops, self.side, cache, body[1][0], patch)
                    if name == "residual_byte" and isinstance(patch, tuple) and len(patch) == 5:
                        from notes.lag_pq import residual_byte
                        return residual_byte.apply(self.frozen_ops, self.side, cache, body[1][0], patch)
                    return omitted_side.apply(self.frozen_ops, self.side, cache, body[1][0], patch,
                                              ternary=name == "ternary_side", paired=name == "paired_side",
                                              disjoint=name == "disjoint_side")
                if name == "route_var":
                    return route_var.apply(cache, patch)
                if name == "value_key":
                    return value_key.apply(self.frozen_ops, cache, patch)
                if name == "depth_key":
                    return depth_key.apply(self.frozen_ops, cache, patch)
                return support.apply(cache, patch)
            if name in DISTANT and len(packet) == 3:
                body, code, patch = packet
                cache = channel.apply(super().decompress(body), code, kinds)
                if name == "shared_v":
                    return distant.apply_values(cache, patch, body[0][3][0])
                return signs.apply(cache, patch, distant_keys=True, axis=name == "axis_k")
            if name in subspace.PROFILES and len(packet) == 3:
                body, code, factors = packet
                cache = subspace.apply(super().decompress(body), factors, subspace.PROFILES[name])
                return channel.apply(cache, code, kinds)
            if name in radial.PROFILES and len(packet) == 3:
                body, code, factors = packet
                if code is None:
                    raise ValueError("radial packet without joint correction")
                cache = channel.apply(super().decompress(body), code, kinds)
                return radial.apply(cache, factors, radial.PROFILES[name])
            body, code = packet
            decoded = super().decompress(body)
            centered = None
            if name == "center_v" and code is not None:
                centered = channel.centered_values(decoded, *body[0][3][1:3])
            if self.filter_values and isinstance(code, torch.Tensor) and code.ndim == 1:
                return channel.apply(decoded, code, kinds, laplacian=path_filter.directions(decoded))
            return channel.apply(decoded, code, kinds, rotary, centered)

    return Recall


def check_block_fit(model, kv, ids):
    n = ids.size(1)
    mask = _block_mask(n, ids.device)
    assert mask[..., :-64].all()
    for i, row in enumerate(mask[0, 0, :, -64:].tolist()):
        assert [j for j, seen in enumerate(row) if seen] == list(range(i - i % 8, i + 1))
    tokens, _ = _probes(ids)
    plain, _ = distill._logits(model, kv, tokens)
    isolated, _ = distill._logits(model, kv, tokens, attention_mask=mask)
    assert torch.isfinite(isolated).all() and torch.equal(plain[:, :8], isolated[:, :8])
    changed = tokens.clone()
    changed[:, 4] = (changed[:, 4] + 1) % model.config.vocab_size
    trial, _ = distill._logits(model, kv, changed, attention_mask=mask)
    assert torch.equal(trial[:, :4], isolated[:, :4]) and torch.equal(trial[:, 8:], isolated[:, 8:])
    assert not torch.equal(trial[:, 5:8], isolated[:, 5:8])
    control, _ = distill._logits(model, kv, changed)
    assert not torch.equal(control[:, 8:], plain[:, 8:])
    return float((plain.float() - isolated.float()).abs().max())


def check_gap_fit(model, kv, ids):
    n = ids.size(1)
    assert n == kv[0][0].size(2) == 256
    assert _gap_positions(192, 256, ids.device) is None
    assert _gap_positions(193, 256, ids.device) is None
    assert _gap_positions(193, 257, ids.device).tolist() == [list(range(193, 257))]
    shifted = _gap_positions(n, model.config.max_position_embeddings, ids.device)
    assert shifted.tolist() == [list(range(n, n + 64))]
    original = shifted - 64
    tokens, _ = _probes(ids)
    baseline, _ = distill._logits(model, kv, tokens)
    explicit, _ = distill._logits(model, kv, tokens, position_ids=original)
    assert torch.equal(baseline, explicit)
    moved, _ = distill._logits(model, kv, tokens, position_ids=shifted)
    assert torch.isfinite(moved).all() and not torch.equal(baseline, moved)
    physical = torch.arange(n, device=ids.device) <= original[..., None]
    masked, _ = distill._logits(model, kv, tokens, position_ids=shifted, attention_mask=physical[:, None])
    assert torch.equal(moved, masked)
    changed = tokens.clone()
    changed[:, 32:] = (changed[:, 32:] + 1) % model.config.vocab_size
    for positions, reference in ((original, baseline), (shifted, moved)):
        actual, _ = distill._logits(model, kv, changed, position_ids=positions)
        assert torch.equal(reference[:, :32], actual[:, :32])
        assert not torch.equal(reference[:, 32:], actual[:, 32:])
    return float((moved.float() - baseline.float()).abs().max())


def check_cue_fit():
    stats = {}
    for n in (193, 225, 238):
        ids = torch.arange(n, device="cuda")[None]
        assert torch.equal(_cue_fit(ids, stats), _probes(ids)[0])
        assert stats == dict(cue_before=0, cue_after=0, cue_moved=0)
    ids = torch.arange(225, device="cuda")[None]
    ids[0, 25:29] = ids.new_tensor([65541, 6, 7, 8])
    fit = _cue_fit(ids, stats)
    assert stats == dict(cue_before=0, cue_after=2, cue_moved=2)
    assert torch.equal(fit[0, :16], torch.cat((ids[0, 2:10], ids[0, 22:30])))
    ids[0, 11:21] = ids[0, 1:11] + 100
    ids[0, 15:19] = ids[0, 5:9]
    ids[0, -64:-60] = ids[0, 25:29]
    assert torch.equal(_cue_fit(ids, stats), fit)
    ids[0, 25] = 5
    assert torch.equal(_cue_fit(ids, stats), _probes(ids)[0])
    assert stats == dict(cue_before=0, cue_after=0, cue_moved=0)


def check_greedy_regret():
    teacher = torch.tensor([[[.2, .8], [.49, .51]], [[.5, .5], [.8, .2]]], device="cuda").log()
    ties = torch.zeros_like(teacher)
    high, zero = _regret(teacher, ties)
    assert abs(high - .31) < 1e-6 and zero == 0
    assert _regret(teacher, teacher) == [0., 0.]
    assert _regret(teacher, -teacher)[1] > .29
    scores = [(1., 1.), (2., 2.), (3., 2.), (2., 2.), (4., 0.), (3., 3.)]
    rows = [[.5, .2], [.1, .3], [.5, .2], [.5, .2], [0., 0.], [.2, .1]]
    assert _override(4., 4., scores, 0, rows) == 5
    rows[5] = rows[0]
    assert _override(4., 4., scores, 0, rows) == 0
    rows[1:4] = [[.1, .1]] * 3
    scores[5] = (.5, .5)
    assert _override(4., 4., scores, _checkpoint(4., 4., scores), rows) == 1
    scores[5] = (3., 3.)
    assert _override(2., 2., scores, 0, rows) == 0
    assert _override(1., 1., scores, None, rows) is None


def check_consensus():
    votes = {}
    for step in range(6):
        sign = torch.tensor([1, -1, 0, 1, -1, 1, -1, 0] if step == 0 else
                            [1, -1, 1, -1, 1, int(step > 1), -int(step > 2), 0], device="cuda")
        _vote(votes, sign.float())
    path = [channel.pack(torch.zeros(8))] * 6
    stats = {}
    code = _consensus(votes, path, stats)
    expected = channel.STEP * torch.tensor([-1, 1, 0, 0, 0, -1, 0, 0])
    assert torch.equal(channel.offsets(code), expected) and stats["vote_count"] == 3
    assert _consensus(votes, [code, *path[1:]], stats) is None and stats["vote_duplicate"]
    votes["count"].zero_()
    assert _consensus(votes, path, stats) is None and stats["vote_count"] == 0


@torch.enable_grad()
def check_minimax():
    for left, right, expected in (
            ([2, -1], [-1, 1], [2/3, 1]), ([0, 2], [1, 0], [1, 1]), ([1, 0], [0, 2], [1, 1]),
            ([1, -2], [1, -2], [1, -1]), ([0, 0], [0, 0], [0, 0]),
            ([2, -4], [-1, 2], [0, 0]), ([0, 0], [1, -2], [1, -1]),
            ([2, 2, -1], [-1, -1, 1], [1/3, 1/3, 1])):
        g, h = torch.tensor([left, right], dtype=torch.float32, device="cuda")
        stats = []
        d = _minimax(g, h, stats)
        torch.testing.assert_close(d, g.new_tensor(expected))
        agree = torch.where(g.sign() == h.sign(), g.sign(), 0.)
        assert stats[0]["gain"] + 1e-9 >= max(stats[0]["pooled"], float(torch.minimum(g @ agree, h @ agree)))
    try:
        _minimax(g * torch.nan, h, [])
    except ValueError:
        pass
    else:
        raise AssertionError("accepted nonfinite split gradient")
    x = torch.zeros(8, 4, device="cuda", requires_grad=True)
    target = torch.ones_like(x)
    for i in range(2):
        grad, = torch.autograd.grad(_loss(target[i::2], x[i::2]), x)
        assert (grad[i::2] == -1/8).all() and not grad[1-i::2].any()


def check_zero_sum():
    g = torch.ones(2, 2, 8, 128, device="cuda")
    g[0, 0, 0, :4] = g.new_tensor([3., -4., -2., 2.])
    g[1, 0, 1] = torch.arange(128, device=g.device).flip(0)
    g[1, 1, 0, :2] = g.new_tensor([0., -1.])
    d = _zero_sum(g)
    assert torch.equal(d[:, 1], g[:, 1].sign())
    assert torch.equal(d[0, 0, 0, :4], g.new_tensor([1., -1., -1., 1.]))
    assert not d[0, 0, 0, 4:].any() and not d[1, 0, 0].any()
    k = g[:, 0]
    assert (d[:, 0].sum(-1) == 0).all()
    median = k.sort().values[..., 63:64]
    assert torch.equal((d[:, 0] * k).sum(-1), (k - median).abs().sum(-1))
    k[0, 0].fill_(1.)
    k[0, 0, 0] = 2.
    assert _zero_sum(g)[0, 0, 0, 1] == -1
    x = g.new_tensor([1/64, -1/128, -1/128, 0.])
    assert x.sum() == 0 and channel.offsets(channel.pack(x)).sum() > 0


@torch.enable_grad()
def check_round_fit():
    x = torch.tensor([.04, -.04, .009, -.009, .071, -.071, .16, -.16], device="cuda")
    code = channel.pack(x)
    gaps = []
    point = _round_fit(x, code, gaps)
    assert torch.equal(point, channel.offsets(code.cuda())) and gaps[0] > 0
    torch.testing.assert_close(point, x.new_tensor([.04, -.04, 0., 0., .08, -.08, .14, -.14]))
    grad, = torch.autograd.grad((point - .005).square().sum(), point)
    assert grad[2] < 0 and x[2] > .005
    x.sub_(.01 * grad.sign())
    torch.testing.assert_close(x[2], x.new_tensor(.019))


@torch.enable_grad()
def check_span_huber():
    target = torch.tensor([[0., -1., 0., -1.], [4., 0., 0., 0.], [3., 3., 3., 3.]], device="cuda")
    student = torch.zeros_like(target, requires_grad=True)
    history = []
    loss = _span_huber(target, student, history)
    assert history == [[0., 4., 9.]]
    torch.testing.assert_close(loss, target.new_tensor(2 * (math.sqrt(5) + math.sqrt(10) - 2) / 3))
    grad, = torch.autograd.grad(loss, student)
    scale = target.new_tensor([1., math.sqrt(5), math.sqrt(10)])[:, None]
    torch.testing.assert_close(grad, -target.clamp_min(0) / (6 * scale))
    tiny = torch.full_like(target, 1e-5)
    assert _span_huber(tiny, student, history) > 0
    assert _span_huber(-target.abs(), student, history) == 0


@torch.enable_grad()
def check_margin():
    ids = torch.zeros(8, 8, device="cuda", dtype=torch.long)
    ids[2, 4], ids[3, 4] = 1, 2
    scores = torch.zeros(1, 64, 3, device="cuda")
    scores[0, 3] = scores.new_tensor([5, 1, 3])
    teacher = _read(scores, ids, "span_margin")
    assert teacher[1, 0, 0] == 2 and (teacher[1] != 0).sum() == 1
    trial = torch.zeros_like(scores, requires_grad=True)
    student = _read(trial, ids, "span_margin")
    loss = _loss(teacher, student, "span_margin")
    assert loss == 4 and _loss(teacher, student, "margin_copy") == 4 + 25 / 32
    grad, = torch.autograd.grad(loss, trial)
    assert grad[0, 3, 0] == -4 and grad[0, 3, 1:].sum() == 4
    ids.zero_()
    empty = _read(trial, ids, "span_margin")
    loss = _loss(teacher * 0, empty, "span_margin")
    grad, = torch.autograd.grad(loss, trial)
    assert loss == 0 and not grad.any()


def check_surprise():
    ids = torch.zeros(1, 81, device="cuda", dtype=torch.long)
    ids[0, 41] = 1
    logits = torch.zeros(1, 80, 2, device="cuda")
    assert not _surprise(logits, ids, 0).any()
    logits[0, 40, 0] = 5
    point = _surprise(logits, ids, 0)
    span = _surprise(logits, ids, 2)
    assert point.sum() == 1 and point[40]
    assert span.sum() == 5 and span[38:43].all()
    logits.zero_()
    logits[0, 0, 1] = 5
    edge = _surprise(logits, ids, 2)
    assert edge.sum() == 3 and edge[:3].all()
    order = torch.arange(32767, dtype=torch.int16).flip(0)
    flags = (order == 32766) | (order == 0)
    restored, mask = codec._unflag(torch.where(flags, ~order, order))
    assert torch.equal(restored, order) and torch.equal(mask, flags)
    for bad in (order.int(), ~order):
        try:
            codec._unflag(bad)
        except ValueError:
            continue
        raise AssertionError("accepted invalid signed order")


def check():
    channel.check()
    keys = torch.zeros(80, dtype=torch.int16)
    for mode in INFORMATION:
        assert not codec._priority(keys, mode).any()
        varied = keys.clone()
        varied[40] = -1
        flags = codec._priority(varied, mode)
        assert 0 < flags.sum() <= 10 and flags[40]
        (_, levels), weights = _plan(list(range(80)), [80], "cuda", flags, 2 * BASE_STEP)
        original = torch.arange(240, device="cuda").float().view(80, 3)
        z = original * weights
        _rotate(z, levels)
        _rotate(z, reversed(levels))
        torch.testing.assert_close(z / weights, original, atol=1e-4, rtol=1e-5)
    roots, plan = _tree([1, 2, 0, 3], [3, 1], "cuda")
    x = torch.arange(16, dtype=torch.float32, device="cuda").reshape(4, 4)
    for weight in ROOT.values():
        z = x.clone()
        _rotate(z, plan)
        z[roots] *= weight
        z[:, 2:] -= z[:, :2] * .5
        z[roots] /= weight
        _rotate(z, reversed(plan))
        z[:, 2:] += z[:, :2] * .5
        torch.testing.assert_close(z, x, atol=1e-5, rtol=1e-5)
    packed = torch.zeros(32, 96, dtype=torch.uint8), torch.zeros(4, 384, dtype=torch.float16)
    gain = torch.ones(32, 4)
    wire = side.marginal(packed, gain, 32)
    reserve = torch.zeros(36, 2, 8, 64, dtype=torch.uint8)
    limit = response._size(((33, wire), reserve))
    assert _refill(33, packed, gain, wire, limit - 1) is wire
    expanded = _refill(33, packed, gain, wire, limit + 1024)
    assert len(expanded[1]) > len(wire[1]) and response._size(((33, expanded), reserve)) <= limit + 1024
    assert torch.equal(wire[0] & expanded[0], wire[0])
    assert _checkpoint(2., 4., [(1., 3.), (1., 2.), (1., 2.), (2., 0.)]) == 1
    assert _checkpoint(0., 4., [(0., 1.)]) is None
    assert _checkpoint(3., 3., [(1., 3.), (3., 1.)]) is None
    assert _retains((4., 8.), (2., 4.), (3., 6.))
    assert not _retains((4., 8.), (2., 4.), (2., 6.1))
    q = torch.tensor([-.08, -.04, .04, .08])
    for scale in (.25, .5, 1.):
        shrunk = channel.pack(channel.offsets(channel.pack(q)) * scale)
        assert torch.equal(shrunk, channel.pack(q * scale))
    for n in (193, 355):
        a, b = _probes(torch.arange(n, device="cuda")[None])
        ids = torch.stack((a.view(8, 8), b.view(8, 8)), 1).reshape(16, 8)
        assert ids[0, 0] == 1 and ids[-1, -1] < n - 64
        assert (ids.diff(dim=1) == 1).all() and (ids[1:, 0] > ids[:-1, -1]).all()
    for n in (449, 502):
        positions = torch.arange(n, device="cuda")[None]
        spans = torch.stack([torch.stack(_probes(positions, j)) for j in range(3)])
        spans = spans.reshape(3, 2, 8, 8).permute(2, 1, 0, 3).reshape(16, 24)
        assert spans[0, 0] == 1 and spans[-1, -1] == n - 65
        assert (spans.flatten().diff() > 0).all()
        assert (spans.reshape(-1, 8).diff(dim=1) == 1).all()
    ids = torch.arange(64, device="cuda")[None]
    logits = torch.eye(64, device="cuda").roll(1, 1)[None]
    pred = _read(logits, ids)
    assert pred.shape == (8, 4) and (pred == 1).all()
    assert _loss(pred, pred * 2) == 0 and _loss(pred, pred * 0) == 1
