import hashlib
import io
import math

import torch

from notes.closed_loop.diagnose import fingerprint
from notes.lag_pq import attention, entropy, pairing, response
from solutions.latent_residual import _rotate, _tree


def _support(codec, packet):
    n, step, _, (_, order, sizes, ids, extra) = packet[0][0]
    if (step != 1 or codec.root_weight != 1 or codec.signed_order or codec.information is not None
            or codec.aligned_mode != "aligned_pair" or codec.far_kind is not None or n <= 65):
        raise ValueError("expected unweighted aligned V support")
    _, plan = _tree(order.tolist(), sizes.tolist(), "cuda")
    plan.extend(pairing.aligned(plan, codec.aligned_mode))
    v = entropy.decode(ids, extra[0], n - 1, width=1024)
    return plan, (v != 0).split(512, 1)


def _project(x):
    x[-64:] = 0
    x[:-64] -= x[:-64].mean(0)
    return x


def _adjoint(error, plan, sigma, basis):
    z = (_project(error.clone()) * sigma) @ basis.T
    _rotate(z, plan)
    return z


def _direction(mask, positive, plan, sigma, basis):
    z = torch.zeros_like(mask, dtype=torch.float32)
    z[mask] = torch.where(positive, 1., -1.)
    _rotate(z, reversed(plan))
    return _project((z @ basis) * sigma)


def _pack(scales, signs):
    bits = torch.cat(signs).byte()
    padded = torch.nn.functional.pad(bits, (0, -len(bits) % 8))
    shifts = torch.arange(8, device=bits.device, dtype=torch.uint8)
    data = (padded.view(-1, 8) << shifts).sum(1).byte().cpu()
    return torch.cat((torch.tensor(scales, dtype=torch.float32).view(torch.uint8), data))


def _unpack(code, masks):
    if (not isinstance(code, torch.Tensor) or code.device.type != "cpu" or code.dtype != torch.uint8
            or code.ndim != 1 or len(code) < 9 or not code.is_contiguous() or code.storage_offset()):
        raise ValueError("invalid active V stream")
    scales = code[:8].view(torch.float32)
    if not torch.isfinite(scales).all() or scales.signbit().any() or not scales.any():
        raise ValueError("invalid active V scales")
    counts = [int(mask.sum()) if a else 0 for mask, a in zip(masks, scales, strict=True)]
    total = sum(counts)
    if (any(a and not count for a, count in zip(scales, counts, strict=True))
            or len(code) != 8 + (total + 7) // 8 or (total % 8 and int(code[-1]) >> (total % 8))):
        raise ValueError("inconsistent active V support or padding")
    shifts = torch.arange(8, device="cuda", dtype=torch.uint8)
    bits = ((code[8:].cuda()[:, None] >> shifts) & 1).bool().flatten()[:total]
    return scales.tolist(), bits.split(counts)


def _write(layers, update):
    middle = update[:-64].view(-1, 18, 8, 128)
    for (_, v), delta in zip(layers, middle.unbind(1), strict=True):
        if v.dtype != torch.bfloat16:
            raise ValueError("expected BF16 V")
        old = v[0, :, 1:-64]
        old.copy_(old.float() + delta.transpose(0, 1))


def _fit(codec, kv, base, queries, i, plan, mask):
    sigma, basis = codec.blocks[i][4:6]
    features = codec.frozen_ops.features
    old = features(base, i, 1, None)
    target = features(kv, i, 1, None)
    error = target - old
    adj = _adjoint(error, plan, sigma, basis)[mask]
    signs = adj >= 0
    direction = _direction(mask, signs, plan, sigma, basis)
    dot = (error * direction).sum(dtype=torch.float64)
    norm = direction.square().sum(dtype=torch.float64)
    mass = adj.abs().sum(dtype=torch.float64)
    torch.testing.assert_close(dot, mass, rtol=2e-4, atol=1e-5)
    alpha = float((dot / norm).float()) if norm > 0 and dot > 0 else 0.
    layers = slice(18 * i, 18 * (i + 1))
    before = attention.measure(kv[layers], base[layers], queries[layers])
    _write(base[layers], direction * alpha)
    after = attention.measure(kv[layers], base[layers], queries[layers])
    actual = features(base, i, 1, None)
    drift = (actual[:-64] - old[:-64]).mean(0).abs().amax()
    sse = [float((target[:-64] - x[:-64]).square().sum(dtype=torch.float64)) for x in (old, actual)]
    if not all(map(math.isfinite, [alpha, float(dot), float(norm), float(drift), *sse, *before.values(), *after.values()])):
        raise ValueError("nonfinite active V fit")
    gain = sse[0] - sse[1] if alpha > 0 and after["fit_nmse"] < before["fit_nmse"] else 0.
    metrics = dict(count=len(adj), alpha=alpha, dot=float(dot), l1=float(mass), norm=float(norm),
                   sse=sse, before=before, after=after, drift=float(drift), gain=max(0., gain))
    return metrics, signs


def _choose(packet, metrics, signs, limit, stats):
    best, score = packet, 0.
    sizes = {}
    stats.update(active_mask=0, active_sizes=sizes, active_blocks=metrics)
    for mask in (1, 2, 3):
        use = [i for i in range(2) if mask & (1 << i)]
        if any(metrics[i]["gain"] <= 0 for i in use):
            continue
        scales = [m["alpha"] if i in use else 0. for i, m in enumerate(metrics)]
        code = _pack(scales, [signs[i] for i in use])
        trial = (*packet, code)
        sizes[str(mask)] = size = response._size(trial)
        gain = sum(metrics[i]["gain"] for i in use)
        if size <= limit and gain > score:
            best, score = trial, gain
            stats.update(active_mask=mask, active_bytes=len(code),
                         active_code=hashlib.sha256(code.numpy()).hexdigest())
    return best


def factory(aligned, cap):
    class ActiveV(aligned):
        @torch.no_grad()
        def compress(self, kv, queries, info):
            packet = super().compress(kv, queries, info)
            n = kv[0][0].size(2)
            if n <= 65:
                self.last_stats["active_mask"] = 0
                return packet
            stats = self.last_stats
            buf = io.BytesIO()
            torch.save(packet, buf)
            assert buf.tell() == stats["inner_bytes"] <= cap * n
            assert hashlib.sha256(buf.getbuffer()).hexdigest() == stats["inner_sha256"]
            buf.seek(0)
            base = super().decompress(torch.load(buf, weights_only=True))
            plan, masks = _support(self, packet)
            metrics, signs = zip(*(_fit(self, kv, base, queries, i, plan, mask)
                                   for i, mask in enumerate(masks)))
            assert sum(m["count"] for m in metrics) == stats["v_nonzero"]
            wire = _choose(packet, metrics, signs, cap * n, stats)
            buf = io.BytesIO()
            torch.save(wire, buf)
            assert buf.tell() <= cap * n
            stats["active_sha256"] = hashlib.sha256(buf.getbuffer()).hexdigest()
            return wire

        def decompress(self, packet):
            if len(packet) == 2:
                return super().decompress(packet)
            if len(packet) != 3 or response._size(packet) > cap * packet[0][0][0]:
                raise ValueError("invalid active V packet")
            base = super().decompress(packet[:2])
            plan, masks = _support(self, packet)
            scales, signs = _unpack(packet[2], masks)
            for i, alpha in enumerate(scales):
                if not alpha:
                    continue
                direction = _direction(masks[i], signs[i], plan, *self.blocks[i][4:6])
                layers = base[18*i:18*(i+1)]
                _write(layers, direction * alpha)
                if not torch.stack([v.isfinite().all() for _, v in layers]).all():
                    raise ValueError("nonfinite active V reconstruction")
            return base

    return ActiveV


def protected(base, restored, mask):
    changed = [False, False]
    for i, ((k, v), (key, value)) in enumerate(zip(base, restored, strict=True)):
        assert torch.equal(k, key) and torch.equal(v[:, :, :1], value[:, :, :1])
        assert torch.equal(v[:, :, -64:], value[:, :, -64:])
        changed[i // 18] |= not torch.equal(v, value)
    assert mask == int(changed[0]) + 2 * int(changed[1])


def verify(kv, before, after, stats):
    protected(before, after, stats["active_mask"])
    for i, m in enumerate(stats["active_blocks"]):
        sl = slice(18*i, 18*(i+1))
        for j, cache in enumerate((before, after)):
            errors = [(x[:, :, 1:-64].float() - y[:, :, 1:-64].float()).square().sum(dtype=torch.float64)
                      for (_, x), (_, y) in zip(kv[sl], cache[sl], strict=True)]
            expected = m["sse"][j if stats["active_mask"] & (1 << i) else 0]
            assert math.isclose(float(sum(errors)), expected, rel_tol=1e-10)


def replay(directory, decoder, record):
    packet = torch.load(directory / "wire.pt", weights_only=True)
    base = decoder.decompress(packet[:2])
    result = decoder.decompress(packet)
    mask = sum(1 << i for i, a in enumerate(packet[2][:8].view(torch.float32)) if a)
    protected(base, result, mask)
    digest = fingerprint(result)
    assert digest == (directory / "expected").read_text()
    record("active_replay", sample="active", match=True, sha256=digest, previous=fingerprint(base))


def check():
    _, plan = _tree([0, 2, 1, 3, *range(4, 71)], [2, 2, 3, 64], "cuda")
    extra = pairing.aligned(plan, "aligned_pair")
    assert extra
    plan.extend(extra)
    x = torch.arange(71 * 4, device="cuda").view(71, 4).float().sin()
    sigma = x.new_tensor([.1, .5, 1., 2.])
    basis = x[1:4]
    mask = x[:, :3] > 0
    adj = _adjoint(x, plan, sigma, basis)[mask]
    direction = _direction(mask, adj >= 0, plan, sigma, basis)
    torch.testing.assert_close((x * direction).sum(), adj.abs().sum(), rtol=1e-5, atol=1e-5)
    assert not direction[-64:].any() and direction[:-64].mean(0).abs().max() < 1e-6
    empty = torch.zeros_like(mask)
    assert not _direction(empty, adj[:0] >= 0, plan, sigma, basis).any()
    bits = [mask[:1].flatten(), mask[1:3].flatten()]
    counts = [torch.ones_like(b) for b in bits]
    code = _pack([1., .5], bits)
    scales, restored = _unpack(code, counts)
    assert scales == [1., .5] and all(torch.equal(a, b) for a, b in zip(bits, restored, strict=True))
    bad = code.clone()
    bad[-1] |= 128
    for invalid in (code[:-1], torch.cat((code, code[-1:])), bad, _pack([0., 0.], bits),
                    _pack([-1., .5], bits), _pack([math.nan, .5], bits), _pack([math.inf, .5], bits)):
        try:
            _unpack(invalid, counts)
        except ValueError:
            continue
        raise AssertionError("accepted malformed signs")
    packet = (torch.ones(4), None)
    metrics = [dict(alpha=1., gain=1.), dict(alpha=.5, gain=2.)]
    stats = {}
    limit = response._size((*packet, code))
    assert _choose(packet, metrics, bits, 0, stats) is packet
    assert torch.equal(_choose(packet, metrics, bits, limit, stats)[2], code)
    metrics[0]["gain"] = 0.
    single = _choose(packet, metrics, bits, limit, stats)[2]
    scales, restored = _unpack(single, counts)
    assert scales == [0., .5] and not len(restored[0]) and torch.equal(restored[1], bits[1])
    metrics[1]["gain"] = 0.
    assert _choose(packet, metrics, bits, limit, stats) is packet
