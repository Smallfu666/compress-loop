"""Fit a common middle-key shift to prefix conflicts with live continuations."""

import hashlib
import io
import math

import torch

from notes.closed_loop.diagnose import fingerprint
from notes.lag_pq import distill, response, signs


def _match(ids):
    spans = ids.reshape(8, 8).tolist()

    def eligible(i, j):
        return spans[i][:7] != spans[j][:7] and spans[i][7] != spans[j][7]

    def match(left):
        if not left:
            return 0, ()
        first, *others = left
        choices = []
        for j in others:
            cost, pairs = match([i for i in others if i != j])
            choices.append((cost - eligible(first, j), ((first, j), *pairs)))
        return min(choices)

    _, pairs = match(range(8))
    rows, targets = [], []
    for i, j in pairs:
        if eligible(i, j):
            for a, b in ((i, j), (j, i)):
                rows.extend((*spans[a][:7], spans[b][7]))
                targets.append((spans[a][7], spans[b][7]))
    return ids.new_tensor([rows * 2]), ids.new_tensor(targets).reshape(-1, 2)


def _margin(logp, targets):
    scores = logp[0, logp.size(1) // 2 + 6::8].gather(1, targets)
    return scores[:, 0] - scores[:, 1]


def _read(model, cache, view):
    ids, targets = view
    logp, _ = distill._log_probs(model, cache, ids, track_cache=True)
    return _margin(logp, targets)


def _weights(margin):
    if not margin.isfinite().all():
        raise ValueError("nonfinite competition margin")
    w = margin.double().sigmoid() * (-margin.double()).sigmoid()
    mass = float(w.sum())
    return (w / mass if mass else w), mass


def _shift(cache, delta):
    result = []
    for (k, v), d in zip(cache, delta, strict=True):
        mid = (k[:, :, 1:-64].float() + d[:, None]).to(k.dtype)
        result.append((torch.cat((k[:, :, :1], mid, k[:, :, -64:]), 2), v))
    return result


def _encode(base, queries, grad, audit):
    if not grad.isfinite().all():
        raise ValueError("nonfinite competition gradient")
    direction = torch.where(grad > 0, -1., 1.)
    norms, peaks = [], []
    for (k, _), q, d in zip(base, queries, direction, strict=True):
        if q.shape != (1, 32, k.size(2), 128):
            raise ValueError("expected full prefix queries")
        norms.append(k[0, :, 1:-64].float().square().mean((1, 2)).sqrt())
        dots = q.reshape(8, -1, 128).float() @ d.unsqueeze(2)
        peaks.append(dots.abs().amax((1, 2)))
    rms, peak = torch.stack(norms), torch.stack(peaks)
    if not (rms.isfinite() & peak.isfinite()).all():
        raise ValueError("nonfinite competition radius")
    bound = math.log(2) * math.sqrt(128) / peak.clamp_min(1e-30)
    scale = torch.minimum(.02 * rms, bound).masked_fill(~grad.ne(0).any(-1), 0).half().float()
    code = signs.pack((direction * scale[..., None]).reshape(-1, 128))
    audit.update(heads=int(scale.count_nonzero()), limited=int(((bound < .02 * rms) & (scale > 0)).sum()),
                 max_shift=float(scale.max()), max_logit=float((peak * scale).max() / math.sqrt(128)))
    return code


def _unpack(code):
    if not isinstance(code, torch.Tensor) or code.shape != (288, 18):
        raise ValueError("invalid live shift shape")
    return signs.unpack(code).view(36, 8, 128)


def _loss(model, cache, view, teacher, weights):
    loss = (weights * (_read(model, cache, view) - teacher).double().square()).sum()
    if not loss.isfinite():
        raise ValueError("nonfinite competition loss")
    return loss


@torch.enable_grad()
def _gradient(model, base, spec):
    point = torch.zeros((36, 8, 128), device=base[0][0].device, requires_grad=True)
    loss = _loss(model, _shift(base, point), *spec)
    grad, = torch.autograd.grad(loss, point)
    return float(loss.detach()), grad


def _proposal(model, kv, base, views, queries, audit, stable):
    n = kv[0][0].size(2)
    audit.update(rows=[len(t) for _, t in views], max_position=model.config.max_position_embeddings)
    if not all(audit["rows"]) or any(n - 64 + ids.size(1) > audit["max_position"] for ids, _ in views):
        return
    specs = []
    audit.update(mass=[], ess=[], negative=[])
    for view in views:
        teacher = _read(model, kv, view)
        weights, mass = _weights(teacher)
        audit["mass"].append(mass)
        audit["ess"].append(float(1 / weights.square().sum()) if mass else 0.)
        audit["negative"].append(int((teacher < 0).sum()))
        specs.append((view, teacher, weights))
    if not all(audit["mass"]):
        return
    first, grad = stable(_gradient, model, base, specs[0])
    before = [first, float(_loss(model, base, *specs[1]))]
    code = _encode(base, queries, grad, audit)
    delta = _unpack(code)
    trial = _shift(base, delta)
    changed = torch.stack([(x != y).sum() for (x, _), (y, _) in zip(base, trial, strict=True)])
    if not torch.stack([k.isfinite().all() for k, _ in trial]).all():
        raise ValueError("nonfinite shifted keys")
    after = [float(_loss(model, trial, *spec)) for spec in specs]
    audit.update(before=before, after=after, changed=int(changed.sum()),
                 code=hashlib.sha256(code.numpy()).hexdigest())
    return code


def factory(aligned, cap, model, probes, stable):
    class LiveShift(aligned):
        query_window = 0

        @torch.inference_mode(False)
        @torch.no_grad()
        def compress(self, kv, queries, info):
            # Keep the parent's rate allocation on its original query window.
            packet = super().compress(kv, [q[:, :, -64:].clone() for q in queries], info)
            n = kv[0][0].size(2)
            stats = self.last_stats
            stats.update(active_mask=0, live={})
            if n < 193:
                return packet
            stream = io.BytesIO()
            torch.save(packet, stream)
            assert stream.tell() == stats["inner_bytes"] <= cap * n
            assert hashlib.sha256(stream.getbuffer()).hexdigest() == stats["inner_sha256"]
            stats["active_sha256"] = stats["inner_sha256"]
            stream.seek(0)
            base = super().decompress(torch.load(stream, weights_only=True))
            views = [_match(ids) for ids in probes(info["input_ids"])]
            audit = stats["live"]
            code = _proposal(model, kv, base, views, queries, audit, stable)
            if code is None:
                return packet
            trial = (*packet, code)
            out = io.BytesIO()
            torch.save(trial, out)
            audit["bytes"] = out.tell()
            if (out.tell() <= cap * n and audit["changed"] and
                    all(a < b for a, b in zip(audit["after"], audit["before"], strict=True))):
                stats.update(active_mask=1, active_sha256=hashlib.sha256(out.getbuffer()).hexdigest())
                return trial
            return packet

        def decompress(self, packet):
            if len(packet) == 2:
                return super().decompress(packet)
            if len(packet) != 3 or packet[0][0][0] < 193 or response._size(packet) > cap * packet[0][0][0]:
                raise ValueError("invalid live shift packet")
            delta = _unpack(packet[2])
            if not delta.any():
                raise ValueError("empty live shift")
            result = _shift(super().decompress(packet[:2]), delta)
            if not torch.stack([k.isfinite().all() for k, _ in result]).all():
                raise ValueError("nonfinite live shift")
            return result

    return LiveShift


def protected(base, restored, active):
    changed = False
    for (k, v), (key, val) in zip(base, restored, strict=True):
        assert torch.equal(v, val) and torch.equal(k[:, :, :1], key[:, :, :1])
        assert torch.equal(k[:, :, -64:], key[:, :, -64:])
        changed |= not torch.equal(k, key)
    assert changed == bool(active)


def verify(kv, before, after, stats):
    protected(before, after, stats["active_mask"])


def replay(directory, decoder, record):
    packet = torch.load(directory / "wire.pt", weights_only=True)
    base = decoder.decompress(packet[:2])
    actual = decoder.decompress(packet)
    protected(base, actual, True)
    delta = _unpack(packet[2])
    for (old, _), (new, _), d in zip(base, actual, delta, strict=True):
        assert torch.equal(new[:, :, 1:-64], (old[:, :, 1:-64].float() + d[:, None]).bfloat16())
    digest = fingerprint(actual)
    assert digest == (directory / "expected").read_text()
    record("active_replay", sample="active", match=True, sha256=digest, previous=fingerprint(base))


def check():
    spans = torch.arange(64, device="cuda").view(8, 8)
    live, targets = _match(spans)
    assert live.shape == (1, 128) and torch.equal(live[:, :64], live[:, 64:])
    assert targets.tolist() == [[i * 8 + 7, (i ^ 1) * 8 + 7] for i in range(8)]
    assert torch.equal(live[0, 7:64:8], targets[:, 1]) and not _match(spans * 0)[0].numel()
    spans[:, -1] = spans[:, 0] // 32
    assert len(_match(spans)[1]) == 8
    scores = torch.zeros(1, 128, 64, device="cuda")
    scores[0, 70, 15] = 3
    scores[0, 71, 7] = 9
    assert _margin(scores, targets).tolist() == [-3.] + [0.] * 7
    assert not _weights(scores.new_tensor([1e5]))[1]
    k = torch.ones(1, 8, 193, 128, dtype=torch.bfloat16, device="cuda")
    base = [(k, k)] * 36
    q = torch.zeros(1, 32, 193, 128, device="cuda")
    g = torch.zeros(36, 8, 128, device="cuda")
    g[0, 0, 0] = 1
    code = _encode(base, [q] * 36, g, {})
    delta = _unpack(code)
    assert -delta[0, 0, 0] == delta[0, 0, 1] == g.new_tensor(.02).half().float()
    assert delta.count_nonzero() == 128
    protected(base, _shift(base, delta), True)
    for invalid in (code[:-1], code.int(), signs.pack(g.flatten(0, 1)).fill_(255)):
        try:
            _unpack(invalid)
        except ValueError:
            continue
        raise AssertionError("accepted malformed live shift")
