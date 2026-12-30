"""K-first product codes on the prediction errors of two 18-layer blocks."""
from collections import Counter
import math

import torch

from notes.lag_pq import anchor, attention, feedback, lag_contrast, moments, novelty, pairing, pq, predictor, probe, rates, side, v_factor, value
from notes.latent_residual.conditional import layout
from solutions.latent_residual import BASE_STEP, _plan, _rotate


def labels(ids):
    # Only the low 16 bits are transmitted. Collisions share a predictor.
    return ids.to(device="cpu", dtype=torch.int16)


def dictionary(ids, x):
    # Sixteen leading coordinates per K/V block give a 64-dimensional feature.
    features = torch.cat([part[:, :16] for part in x.split((1024, 512, 1024, 512), 1)], 1)
    ix = labels(ids).cuda().long() & 65535
    table = x.new_zeros(65536, 64).index_add_(0, ix, features - features.mean(0))
    table /= torch.bincount(ix, minlength=65536)[:, None] + 1
    scale = table.abs().amax(0).clamp_min(1e-6) / 127
    return (table / scale).round().to(torch.int8).cpu(), scale.cpu()


def design(keys, embedding):
    table, scale = embedding
    h = table.cuda()[keys.cuda().long() & 65535].float() * scale.cuda()
    past = [torch.cat((torch.zeros_like(h[:lag]), h[:-lag])) for lag in (1, 2, 4, 8)]
    return torch.cat([h, *past, h.new_ones(len(h), 1)], 1)


def fit(ids, x, embedding):
    a = design(labels(ids), embedding)
    gram = a.T @ a
    gram.diagonal()[:-1].add_(gram.diagonal()[:-1].mean() * 0.05)
    return torch.linalg.solve(gram, a.T @ x).half().cpu()


def _priority(keys, mode):
    if mode is None:
        return None
    ids = keys.tolist()
    if mode == "rare_step":
        counts = Counter(ids)
        info = [math.log(len(ids) / counts[k]) for k in ids]
    elif mode == "transition_step":
        counts = Counter(ids[:-1])
        pairs = Counter(zip(ids, ids[1:]))
        info = [0.] + [math.log(counts[a] / pairs[a, b]) for a, b in zip(ids, ids[1:])]
    else:
        raise ValueError("unknown information weight")
    score = []
    for i in range(len(ids)):
        window = info[max(i - 4, 0):i + 5]
        score.append(round(math.fsum(window) / len(window), 10))
    cutoff = sorted(score, reverse=True)[len(ids) // 8]
    return torch.tensor([s > cutoff for s in score], dtype=torch.bool)


def _unflag(order):
    if (not isinstance(order, torch.Tensor) or order.device.type != "cpu"
            or order.dtype != torch.int16 or order.ndim != 1):
        raise ValueError("invalid signed permutation")
    flags = order < 0
    if flags.sum() > len(order) // 16:
        raise ValueError("too many priority positions")
    return torch.where(flags, ~order, order), flags


def center(codes, h, plan, scales=None):
    result = []
    for (k, v, cross), pred in zip(codes, h.split(1536, 1), strict=True):
        k = k - pred[:, :1024]
        v = v - pred[:, 1024:]
        if scales is not None:
            k.mul_(scales)
            v.mul_(scales)
        _rotate(k, plan)
        _rotate(v, plan)
        result.append((k, v, cross))
    return result


def factory(frozen, *, fp32=False, full_side=False, only=None, rate=None, reference=None, float_side=False,
            value_model=None, layout_mode=None, innovation=None):
    if innovation is not None and (rate != "calibrated" or
                                   innovation not in ("calibrated", *rates.VALUE_FITS, *rates.VALUE_RANS,
                                                      *rates.LEVELS, *rates.BANDS)):
        raise ValueError("invalid V innovation profile")
    if layout_mode is not None and (rate != "calibrated" or layout_mode not in pairing.PROFILES):
        raise ValueError("pairing requires the calibrated decoder")
    learned = rate in value.WIDTH or rate in predictor.PROFILES
    if learned and value_model is None:
        raise ValueError("missing value predictor")
    if float_side and not (fp32 and full_side):
        raise ValueError("floating side coefficients require the full FP32 control")
    anchored = rate in ("anchor", "coupled") or rate in moments.KINDS or learned
    if anchored and reference is None:
        raise ValueError("missing fixed first-position reference")
    if rate and ((rate not in rates.PROFILES and rate not in rates.CORRECTIONS) or fp32 or full_side or only):
        raise ValueError("invalid rate profile")
    if only is not None and (fp32 or only not in ("k", "v")):
        raise ValueError("expected mixed K or V quantization")

    class Codec(frozen.Frozen):
        frozen_ops = frozen
        received = None
        root_weight = 1.
        information = None
        signed_order = False
        far_kind = None
        key_plane = False
        deadzone_v = False
        co_read = False
        dq_v = False
        v_pair = False
        binary_v = False
        novelty_v = False
        walsh_v = False
        sparse_lift = False
        prefix_split = False
        key_swap = False
        two_symbol = False
        conditional_key = False
        nested_key = False
        gram_gain = False
        reflect_k = False
        suffix_pair = False
        aligned_mode = None
        angle_pair = False
        four_detail = False
        root_pair = False
        lag_mix = False
        joint_mask = False
        predictor_flip = False
        masked_table = False
        mixed_side = False
        quartet_match = False
        conditional_grid = False
        key_pulses = False
        exchange_k = False
        shared_side = False

        def __init__(self, params):
            super().__init__(None, None)
            self.embedding, self.regression, self.books = params
            self.cross = [pred @ uv.T if pred is not None else None
                          for _, _, _, _, _, uv, pred in self.blocks]

        def symbols(self, archive):
            n, _, _, (keys, order, sizes, ids, scales) = archive
            if self.angle_pair:
                if not isinstance(order, tuple) or len(order) != 2:
                    raise ValueError("missing detail angles")
                order, angles = order
                if (not isinstance(order, torch.Tensor) or order.device.type != "cpu"
                        or order.dtype != torch.int16 or order.shape != (n - 1,)):
                    raise ValueError("invalid detail permutation")
            if not (2 <= n <= 32768 and keys.shape == (n - 1,) and keys.dtype == torch.int16
                    and len(order) == len(keys) and (rate or len(ids) == len(keys))):
                raise ValueError("invalid lag packet")
            if self.signed_order:
                order, flags = _unflag(order)
            else:
                flags = _priority(keys, self.information)
            (roots, plan), weights = _plan(order.tolist(), sizes.tolist(), "cuda", flags, 2 * BASE_STEP)
            if rate:
                extended = self.binary_v or self.novelty_v
                if extended and (not isinstance(scales, tuple) or len(scales) not in (4, 5)):
                    raise ValueError("invalid V factor stream")
                extra = scales[:4] if extended else scales
                z = rates.decode(ids, extra, self.books, n - 1, weighted_values=self.far_kind == 1,
                                 dq_v=self.dq_v, v_pair=self.v_pair, walsh_v=self.walsh_v, sparse_lift=self.sparse_lift,
                                 reflect_k=self.reflect_k, conditional_grid=self.conditional_grid, key_pulses=self.key_pulses, exchange_k=self.exchange_k)
                if self.binary_v and len(scales) == 5:
                    v_factor.apply(z, scales[4], scales[0])
            elif fp32:
                if ids.shape != (n - 1, 3072) or ids.dtype != torch.float32 or scales is not None:
                    raise ValueError("invalid FP32 control")
                z = ids.cuda()
            elif only:
                z = pq.decode_mixed(ids, scales, self.books, only)
            else:
                z = pq.decode(ids, scales, self.books)
            if self.root_weight != 1.:
                z[roots] /= self.root_weight
            if self.aligned_mode:
                extra = pairing.aligned(plan, self.aligned_mode)
                if self.angle_pair:
                    extra = pairing.angle_plan(extra, angles)
                if self.four_detail:
                    extra.extend(pairing.four_details(plan))
                if self.root_pair:
                    extra.extend(pairing.root_level(order, sizes, roots))
                if self.lag_mix:
                    contrast, _ = lag_contrast.plan(order, sizes, plan, extra)
                    extra.extend(contrast)
                plan.extend(extra)
                if self.novelty_v and len(scales) == 5:
                    novelty.apply(z, scales[4], scales[0], order, sizes, plan)
            if self.received is not None:
                self.received.append((z.clone(), plan))
            _rotate(z, reversed(plan))
            if weights is not None:
                z.div_(weights)
            h = design(keys, self.embedding) @ self.regression.cuda().float()
            # Base adds K @ pred in the full V space. Undo its projected
            # contribution from the K centroid, already included in h_V.
            for part, cross in zip(h.split(1536, 1), self.cross, strict=True):
                if cross is not None:
                    part[:, 1024:] -= part[:, :1024] @ cross
            return (z + h).T

        def unpack(self, extra):
            n, wire, layout = extra
            if float_side:
                if wire.shape != (n - 1, 384) or wire.dtype != torch.float32:
                    raise ValueError("invalid floating side coordinates")
                return wire.cuda()
            if full_side:
                return super().unpack(wire)
            if self.mixed_side and len(wire) != 3:
                from notes.lag_pq import mixed_side
                return mixed_side.unpack(wire, n, super().unpack)
            return side.unpack(wire, n, super().unpack, independent=rate in rates.INDEPENDENT, layout=layout)

        def _restore(self, packet):
            base, wire = packet
            if anchored:
                n, step, first, data = base
                base = n, step, anchor.unpack(first, reference), data
            layout = base[3][1:3] if self.shared_side else None
            return super().decompress((base, (base[0], wire, layout)))

        def decompress(self, packet):
            if rate in predictor.PROFILES:
                return predictor.decode(self, value_model, rate, packet)
            if rate in value.WIDTH:
                body, code = packet
                return value.apply(frozen, self.blocks, value_model, rate, self._restore(body), body[0][3][0], code)
            if rate in moments.KINDS:
                body, table = packet
                return moments.apply(frozen, rate, self._restore(body), table)
            if rate in rates.PROBES:
                body, gains = packet
                return probe.apply(self._restore(body), gains)
            return self._restore(packet)

        def _side_wire(self, base, packed, gain, budget, projected, restored):
            return side.marginal(packed, gain, budget)

        def compress(self, kv, queries, info, *, key_gain=None):
            n = kv[0][0].shape[2]
            ids = info["input_ids"][0, 1:]
            if len(ids) != n - 1 or not 2 <= n <= 32768:
                raise ValueError("expected 2..32768 prefix positions")
            keys = labels(ids)
            order, sizes = layout(ids, 1)
            if self.suffix_pair:
                order, suffix_stats = pairing.suffix_order(ids, order, sizes)
            h = design(keys, self.embedding) @ self.regression.cuda().float()
            original = self.analyze(kv)
            if layout_mode:
                order, sizes = pairing.arrange(layout_mode, original, h, order, sizes)
            flags = info["precision_mask"] if self.signed_order else _priority(keys, self.information)
            (roots, plan), weights = _plan(order.tolist(), sizes.tolist(), "cuda", flags, 2 * BASE_STEP)
            if self.signed_order:
                order = torch.where(flags, ~order, order)
            extra = pairing.aligned(plan, self.aligned_mode) if self.aligned_mode else []
            fours = pairing.four_details(plan) if self.four_detail else []
            paired = pairing.root_level(order, sizes, roots) if self.root_pair else []
            if self.lag_mix:
                paired, lag_stats = lag_contrast.plan(order, sizes, plan, extra)
            if self.angle_pair:
                codes = center(original, h, plan, weights)
                parts = [part for k, v, _ in codes for part in (k, v)]
                angles, angle_stats = pairing.select_angles(extra, parts)
                rotation = pairing.angle_plan(extra, angles)
                for part in parts:
                    _rotate(part, rotation)
                order = order, angles
            else:
                codes = center(original, h, plan + extra + fours + paired, weights)
            del original
            sink = torch.stack([t[0, :, 0] for pair in kv for t in pair]).cpu()
            first = anchor.pack(sink, reference) if anchored else sink
            first_bytes = first.numel() * first.element_size()
            self.last_stats = {"first_bytes": first_bytes, "edits": 0, "extra_bytes": 0}
            if self.suffix_pair:
                self.last_stats.update(suffix_stats)
            if rate == "calibrated":
                self.last_stats.update(pairing.energy(codes, roots, plan))
            if self.aligned_mode:
                self.last_stats.update(aligned_rotations=sum(len(level[0]) for level in extra))
            if self.lag_mix:
                self.last_stats.update(lag_stats)
            if self.angle_pair:
                self.last_stats.update(angle_bytes=angles.nbytes, **angle_stats)
            if self.four_detail:
                self.last_stats.update(four_rotations=sum(len(level[0]) for level in fours))
            if self.root_pair:
                self.last_stats.update(root_count=len(roots), root_pairs=0, root_sum=0., root_diff=0.)
                if paired:
                    i, j, _, _ = paired[0]
                    indices = torch.stack((i, j))
                    energy = sum(z[indices].square().sum((1, 2))
                                 for k, v, _ in codes for z in (k, v))
                    self.last_stats.update(root_pairs=len(i), root_sum=float(energy[0]), root_diff=float(energy[1]))
            if flags is not None:
                self.last_stats.update(protected=int(flags.sum()))
            if self.root_weight != 1.:
                for k, v, _ in codes:
                    k[roots] *= self.root_weight
                    v[roots] *= self.root_weight
                self.last_stats.update(root_weight=self.root_weight, roots=len(roots))
            budget = None
            if rate:
                saved = sink.numel() * sink.element_size() - first_bytes
                gain = None
                if self.far_kind is not None:
                    gain = rates.far_weights(kv, queries, self.blocks, self.far_kind, self.last_stats)
                data, budget = rates.encode(codes, self.blocks, queries, self.books, rate, saved=saved,
                                            innovation=innovation, deadzone=self.deadzone_v, v_pair=self.v_pair,
                                            prefix_split=self.prefix_split, key_swap=self.key_swap, two_symbol=self.two_symbol,
                                            conditional_key=self.conditional_key, nested_key=self.nested_key,
                                            co_context=((first, keys, order, sizes), kv, plan + extra) if self.co_read else None,
                                            dq_header=(first, keys, order, sizes) if self.dq_v else None,
                                            quartets=(order, sizes) if self.quartet_match else None,
                                            conditional_grid=self.conditional_grid, key_pulses=self.key_pulses, exchange_k=self.exchange_k,
                                            gram_gain=self.gram_gain, walsh_v=self.walsh_v, sparse_lift=self.sparse_lift, reflect_k=self.reflect_k,
                                            key_gain=gain if self.far_kind == 0 and not self.key_plane else key_gain,
                                            plane_gain=gain if self.key_plane else None,
                                            value_gain=gain if self.far_kind == 1 else None,
                                            factor_header=(first, keys, order, sizes) if self.binary_v or self.novelty_v else None,
                                            contrast_plan=plan + extra if self.novelty_v else None,
                                            stats=self.last_stats if innovation else None)
            elif fp32:
                values = [part for k, v, cross in codes
                          for part in (k, v - k @ cross if cross is not None else v)]
                data = torch.cat(values, 1).cpu(), None
            elif only:
                data = pq.encode_mixed(codes, self.books, only)
            else:
                data = pq.encode(codes, self.books)
            base = n, 1., sink, (keys, order, sizes, *data)
            approx = frozen.Base.decompress(self, base)
            cos, sin = frozen.rope_cos_sin(n, 128, "cuda")
            if rate in ("feedback", "coupled"):
                errors = feedback.residuals(frozen, (kv, approx), self.blocks, (cos, sin))
                data, budget, stats = feedback.refine(data, budget, errors, plan)
                self.last_stats.update(stats)
                if stats["edits"]:
                    del approx
                    base = n, 1., sink, (keys, order, sizes, *data)
                    approx = frozen.Base.decompress(self, base)
            if anchored:
                base = n, 1., first, base[3]
            residual = []
            for idx, mu, analysis, _ in self.side:
                layer, kind, head = idx // 16, (idx // 8) % 2, idx % 8
                delta = kv[layer][kind][0, head, 1:].float() - approx[layer][kind][0, head, 1:].float()
                if kind == 0:
                    delta = frozen.rope(delta[:, None], cos[1:], sin[1:], inverse=True)[:, 0]
                residual.append((delta - mu) @ analysis)
            x = torch.cat(residual, 1)
            packed = x.cpu() if float_side else super().pack(x)
            if rate in rates.INDEPENDENT:
                restored = super().unpack(packed)
                gain = side.projected_gain(x, restored)
                if rate in rates.ATTENTION:
                    benefit = attention.scores((kv, approx, queries), self.side, restored, (frozen.rope, cos, sin))
                    gain = attention.blend(gain, benefit, rates.ATTENTION[rate])
                wire = self._side_wire(base, packed, gain, budget, x, restored)
                if self.mixed_side:
                    from notes.lag_pq import mixed_side
                    wire = mixed_side.select(self, base, wire, packed, x, restored, gain, benefit, rates.ATTENTION[rate],
                                             (kv, approx, queries), (frozen.rope, cos, sin), rates.PROFILES[rate][0] * n)
                if self.predictor_flip:
                    from notes.lag_pq import predictor_flip
                    wire = predictor_flip.select(self, value_model, base, wire, packed, gain, kv)
                if self.joint_mask:
                    from notes.lag_pq import joint_mask
                    wire = joint_mask.select(self, base, wire, packed, restored, kv, approx,
                                             (frozen.rope, cos[1:], sin[1:]))
                if self.masked_table:
                    from notes.lag_pq import masked_table
                    wire = masked_table.refit(self, base, wire, kv, approx, cos[1:], sin[1:])
                if rate in predictor.PROFILES:
                    del approx
                    return predictor.encode(frozen, self, value_model, rate, kv, (base, wire))
                if rate in value.WIDTH:
                    del approx
                    return value.encode(frozen, self, value_model, rate, kv, base, wire, packed, gain, budget)
                if rate in moments.KINDS:
                    del approx
                    return moments.encode(frozen, self, rate, kv, queries, base, wire, packed, gain, budget)
                self.last_stats["side_groups"] = len(wire[1])
                return base, wire
            body = base, packed if full_side else side.pack(packed, n, projected=x, budget=budget)
            if rate in rates.PROBES:
                del approx
                return body, probe.fit(kv, self._restore(body), queries)
            return body

    return Codec
