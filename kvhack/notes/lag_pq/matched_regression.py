"""Fit an input map for the frozen #285 synthesis basis on #351 reconstructions."""
import hashlib
import io
import time

import torch

import harness
from notes.context_ar2.run import record
from notes.lag_pq import codec, predictor, run, value


def _subspace(t):
    h = t @ t.T
    eigen, vectors = torch.linalg.eigh(h)
    if not torch.isfinite(eigen).all() or not torch.isfinite(vectors).all():
        raise ValueError("nonfinite synthesis eigensystem")
    keep = eigen > eigen[-1].clamp_min(0) * 1e-4
    return h, eigen[keep], vectors[:, keep]


def _solve(xx, xy, n, prior, subspace):
    h, eigen, v = subspace
    if not all(torch.isfinite(a).all() for a in (xx, xy, prior, h)):
        raise ValueError("nonfinite regression input")
    if not len(eigen):
        return prior.clone(), 0.
    g = xx / n
    rhs = (xy / n - g @ prior @ h) @ v
    g.diagonal().add_(.1)
    update = (torch.cholesky_solve(rhs, torch.linalg.cholesky(g)) / eigen) @ v.T
    residual = g @ update @ h @ v - rhs
    relative = float(residual.norm() / rhs.norm().clamp_min(1e-12))
    if not relative < 1e-7 or not torch.isfinite(update).all():
        raise ValueError("inconsistent projected normal equations")
    return prior + update, relative


def check():
    def matrix(rows):
        return torch.tensor(rows, device="cuda", dtype=torch.float64)

    d = matrix([[1, 1, 1], [2, 2, 1], [-1, -1, 1], [0, 0, 1]])
    t = matrix([[1, 2, 0], [0, 1, 0], [0, 0, 0]])
    a = matrix([[2, 1, 4], [1, 0, -1], [2, 1, 3]])
    y = matrix([[2, 0, 6], [3, -2, 0], [-1, 6, 1], [2, 1, 7]])

    def refit(target, basis):
        return _solve(d.T @ d, d.T @ (target @ basis.T), len(d), a, _subspace(basis))[0]

    # Independent least squares on the two observable output coordinates.
    ridge = torch.eye(3, device=d.device, dtype=d.dtype) * (.1 * len(d))**.5
    design = torch.cat((d, ridge))
    desired = torch.cat((y[:, :2], ridge @ a @ t[:, :2]))
    expected = torch.linalg.lstsq(design, desired).solution
    result = refit(y, t)
    torch.testing.assert_close(result @ t[:, :2], expected)
    torch.testing.assert_close(result[:, 2], a[:, 2])
    torch.testing.assert_close(refit(d @ a @ t, t), a)
    torch.testing.assert_close(refit(y, t * 0), a)
    t[2, 2] = 1e-4
    torch.testing.assert_close(refit(y, t), result)
    record("regression_checks", passed=True)


def _body(encoder, kv, queries, ids):
    packet = encoder.compress(kv, queries, {"input_ids": ids[None]})
    buf = io.BytesIO()
    torch.save(packet, buf)
    return packet, hashlib.sha256(buf.getbuffer()).hexdigest()


def _stats(frozen, encoder, source, body, original, t, subspace):
    decoded = encoder._restore(body)
    x = predictor.features(encoder, decoded)
    mean, scale = original[:2]
    d = torch.cat(((x - mean) / scale, x.new_ones(len(x), 1)), 1).double()
    y = value.error(frozen, encoder.blocks, source, decoded)
    if not torch.isfinite(y).all() or not torch.isfinite(d).all():
        raise ValueError("nonfinite reconstructed training data")
    projected = y.double() @ t.T
    _, eigen, v = subspace
    energy = (projected @ v / eigen.sqrt()).square().sum()
    return d.T @ d, d.T @ projected, len(d), float(energy), float(y.square().sum(dtype=torch.float64))


def _freeze(original, target, a):
    original_asset = torch.load(original, weights_only=True, map_location="cpu")
    updated = torch.load(original, weights_only=True, map_location="cpu")
    if a.shape != (3073, 192) or a.dtype != torch.float16 or not torch.isfinite(a).all():
        raise ValueError("invalid replacement map")
    assert not torch.equal(original_asset[2], a)
    updated[2].copy_(a)
    target.parent.mkdir(mode=0o700, exist_ok=False)
    torch.save(updated, target)
    if target.stat().st_size != 8507117:
        raise ValueError("unexpected serialized predictor size")
    loaded = torch.load(target, weights_only=True, map_location="cpu")
    for old, new in zip((*original_asset[:3], *original_asset[3], original_asset[4]),
                        (*loaded[:3], *loaded[3], loaded[4]), strict=True):
        assert (new.dtype, new.shape, new.stride(), new.storage_offset(), new.untyped_storage().nbytes()) == (
            old.dtype, old.shape, old.stride(), old.storage_offset(), old.untyped_storage().nbytes())
        expected = a if old is original_asset[2] else old
        assert torch.equal(new.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))
    target.chmod(0o400)
    return predictor.load(loaded)


def _diagnose(frozen, encoder, source, body, models, window, digest):
    before = encoder._restore(body)
    x = predictor.features(encoder, before)
    prior = predictor._predict(models["original"], x) * models["original"][-1]
    for name, model in models.items():
        restored = before if model is None else predictor.decode(encoder, model, "calibrated", body)
        predicted = torch.zeros_like(prior) if model is None else predictor._predict(model, x) * model[-1]
        def errors(raw):
            diff = value.error(frozen, encoder.blocks, source, restored, raw=raw)
            return [float(part.square().mean()) for part in diff.split(18432, 1)]
        record("validation", window=window, fit=name, body=digest, normalized=errors(False),
               physical=errors(True), drift=float((predicted - prior).square().mean()))
        del restored, predicted


def fit(frozen, model, chunks, params, reference, original, target):
    check()
    started = time.monotonic()
    prior = predictor.load(torch.load(original, weights_only=True, map_location="cpu"))
    t = (prior[3].double().view(192, 288, 128) * prior[4].double()).flatten(1)
    subspace = _subspace(t)
    assert len(subspace[1]) > 0
    anchor = codec.factory(frozen, rate="anchor", reference=reference)(torch.load(params, weights_only=True))
    aligned = codec.factory(frozen, rate="calibrated", reference=reference, value_model=prior,
                            innovation="band_repack")(torch.load(params, weights_only=True))
    aligned.aligned_mode = "aligned_pair"
    totals = {}
    for label, ids in zip("AB", chunks[:2], strict=True):
        assert len(ids) == 8192
        kv = run.prefill(model, ids)
        queries = [harness.ST["queries"][i] for i in range(len(kv))]
        hashes = {}
        for name, encoder in (("anchor", anchor), ("matched", aligned)):
            body, hashes[name] = _body(encoder, kv, queries, ids)
            stats = _stats(frozen, encoder, kv, body, prior, t, subspace)
            if name in totals:
                stats = tuple(a + b for a, b in zip(totals[name], stats, strict=True))
            totals[name] = stats
            del body
        assert hashes["anchor"] != hashes["matched"] and aligned.last_stats["aligned_rotations"] > 0
        record("training", window=label, rows=len(ids)-1, **hashes)
        del kv, queries
    models = {"none": None, "original": prior}
    for name, (xx, xy, n, energy, total) in totals.items():
        assert n == 16382
        a, residual = _solve(xx, xy, n, prior[2].double(), subspace)
        a = a.half().cpu()
        assert torch.isfinite(a).all()
        if name == "anchor":
            models[name] = (*prior[:2], a.cuda().float(), *prior[3:])
        else:
            models[name] = _freeze(original, target, a)
        record("regression", fit=name, n=n, rank=len(subspace[1]), ceiling=energy/total,
               residual=residual, changed=int((a != prior[2].half().cpu()).sum()))
    record("fit_time", seconds=time.monotonic()-started)
    for label, ids in zip("CD", chunks[2:], strict=True):
        kv = run.prefill(model, ids)
        queries = [harness.ST["queries"][i] for i in range(len(kv))]
        body, digest = _body(aligned, kv, queries, ids)
        _diagnose(frozen, aligned, kv, body, models, label, digest)
        del kv, queries, body
    return digest
