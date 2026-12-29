"""One shared continuation-KL update in the physical V metric of #351."""
import hashlib
import math
import time

import torch

import harness
from notes.context_ar2.run import record
from notes.lag_pq import codec, distill, matched_regression, matched_run, predictor, run


def _basis(basis, gain, scale):
    return (basis.double().view(len(basis), *scale.shape) * gain.double() * scale.double()).flatten(1)


def _rows(values):
    # Layer, head, channel order in value.add, excluding only the exact sink.
    return torch.cat(values, dim=1)[0, :, 1:].transpose(0, 1).flatten(1)


def _energy(f, m, h):
    return ((m @ f) * (f @ h)).sum()


def _step(a, m, g, b):
    h, eigen, v = matched_regression._subspace(b)
    assert len(eigen) and all(torch.isfinite(t).all() for t in (a, m, g))
    ridge = m.clone()
    ridge.diagonal().add_(.1)
    d = -(torch.cholesky_solve(g @ v, torch.linalg.cholesky(ridge)) / eigen) @ v.T
    assert torch.isfinite(d).all() and (g * d).sum() < 0
    base = _energy(a, m, h)
    alpha = .05 * math.sqrt(float(base / _energy(d, m, h)))
    for halves in range(5):
        packed = (a + alpha * d).half()
        delta = packed.double() - a
        energy = _energy(delta, m, h)
        dot = (g * delta).sum()
        if 0 < energy <= .05**2 * base and dot < 0 and torch.isfinite(packed).all():
            return packed, dict(rank=len(eigen), halves=halves, alpha=alpha, dot=float(dot),
                                radius=math.sqrt(float(energy / base)), changed=int((delta != 0).sum()))
        alpha *= .5
    raise ValueError("no nonzero FP16 descent step within the physical RMS limit")


def check():
    def matrix(rows):
        return torch.tensor(rows, device="cuda", dtype=torch.float64)

    x = matrix([[1, 2, 1], [-2, 1, 1], [0, -1, 1]])
    a = matrix([[.5, .25, 0], [.25, 0, .5], [0, -.5, 1]])
    b = _basis(matrix([[1, 2, 0, 0], [0, 1, 0, 1], [0, 0, 0, 0]]),
               matrix([[.5], [2]])[None], matrix([[1, 3], [4, .25]]))
    torch.testing.assert_close(b, matrix([[.5, 3, 0, 0], [0, 1.5, 0, .5], [0, 0, 0, 0]]))
    sink = matrix([[2, -1, 3, 1]])
    target = matrix([[0, 1, 2, 3]]).log_softmax(-1)
    def loss(f):
        return distill._kl(target, torch.cat((sink, x @ f @ b)).log_softmax(-1))
    grad = (torch.cat((sink, x @ a @ b)).softmax(-1) - target.exp()) / 4
    layers = [t.T[None, :, :, None] for t in grad.chunk(2, 1)]
    torch.testing.assert_close(_rows(layers), grad[1:])
    g = x.T @ (_rows(layers) @ b.T)
    m = x.T @ x / len(x)
    packed, stats = _step(a, m, g, b)
    delta = packed.double() - a
    assert stats["rank"] == 2 and not delta[:, 2].any()
    torch.testing.assert_close((loss(a + 1e-4 * delta) - loss(a - 1e-4 * delta)) / 2e-4,
                               (g * delta).sum(), atol=1e-9, rtol=1e-7)
    dense = (x @ delta @ b).square().sum() / len(x)
    torch.testing.assert_close(_energy(delta, m, b @ b.T), dense)
    assert 0 < dense <= .05**2 * (x @ a @ b).square().sum() / len(x)
    record("kl_checks", passed=True)


def _logp(model, kv, suffix, grad=False):
    n = kv[0][0].size(2)
    assert len(kv) == 36 and suffix.shape == (64,) and harness.ST["mode"] == "prefill"
    # distill removes 64 rows before populating the cache. None of the padding is visible.
    padded = [tuple(torch.cat((t, torch.zeros_like(t[:, :, :64])), 2) for t in pair) for pair in kv]
    i = torch.arange(64, device=suffix.device)
    mask = torch.ones(1, 1, 64, n + 64, dtype=torch.bool, device=suffix.device)
    mask[..., n:] = i <= i[:, None]
    logp, values = distill._log_probs(model, padded, suffix[None], grad=grad, writes=[],
                                      position_ids=n + i[None], attention_mask=mask)
    assert logp.shape[:2] == (1, 64) and torch.isfinite(logp).all()
    assert all(v.shape == (1, 8, n, 128) and torch.equal(v, pair[1])
               for v, pair in zip(values, kv, strict=True))
    return logp, values


def _prefix(model, encoder, ids):
    kv = run.prefill(model, ids)
    queries = [harness.ST["queries"][i] for i in range(len(kv))]
    body, digest = matched_regression._body(encoder, kv, queries, ids)
    assert body[0][0] == len(ids) and encoder.last_stats["aligned_rotations"] > 0
    return kv, body, digest


def _sample(model, encoder, prior, ids, b, train):
    kv, body, digest = _prefix(model, encoder, ids[:-64])
    x = predictor.features(encoder, encoder._restore(body))
    x = torch.cat(((x - prior[0]) / prior[1], x.new_ones(len(x), 1)), 1).double()
    assert x.shape == (len(ids) - 65, 3073) and torch.isfinite(x).all()
    teacher, _ = _logp(model, kv, ids[-64:])
    before = predictor.decode(encoder, prior, "calibrated", body)
    g = None
    with torch.set_grad_enabled(train):
        student, values = _logp(model, before, ids[-64:], grad=train)
        loss = distill._kl(teacher, student)
        if train:
            assert loss.requires_grad and all(v.requires_grad for v in values)
            gradients = torch.autograd.grad(loss, values)
            g = x.T @ (_rows(gradients).double() @ b.T)
            assert torch.isfinite(g).all() and g.norm() > 0
    return (body, digest, x, teacher, _rows([v for _, v in before]), float(loss.detach())), g


def fit(frozen, model, chunks, params, reference, original, target):
    check()
    started = time.monotonic()
    assert not torch.is_inference_mode_enabled() and [len(t) for t in chunks] == [8192, 8192, 8192, 4096]
    trainable = [p for p in model.parameters() if p.requires_grad]
    model.requires_grad_(False)
    prior = matched_run.checked(original, matched_run.ORIGINAL)
    prior = predictor.load(prior)
    encoder = codec.factory(frozen, rate="calibrated", reference=reference, value_model=prior,
                            innovation="band_repack")(matched_run.checked(params, matched_run.PARAMS))
    encoder.aligned_mode = "aligned_pair"
    scale = torch.cat([block[4].reshape(-1, 128) for block in encoder.blocks])
    b = _basis(prior[3], prior[4], scale)
    a = prior[2].double()
    samples = {}
    gradients = []
    for label, ids in zip("AB", chunks[:2], strict=True):
        sample, g = _sample(model, encoder, prior, ids, b, True)
        samples[label] = sample
        gradients.append(g)
        record("training", window=label, rows=len(sample[2]), body=sample[1], grad=float(g.norm()))
    n = sum(len(s[2]) for s in samples.values())
    assert n == 16254 and all(p.grad is None for p in model.parameters())
    m = sum(s[2].T @ s[2] for s in samples.values()) / n
    packed, stats = _step(a, m, sum(gradients) / 2, b)
    updated = matched_regression._freeze(original, target, packed.cpu())
    record("kl_step", n=n, sha256=hashlib.sha256(target.read_bytes()).hexdigest(), **stats)
    record("fit_time", seconds=time.monotonic() - started)
    for label, ids in zip("ABCD", chunks, strict=True):
        if label in samples:
            sample = samples.pop(label)
        else:
            sample, _ = _sample(model, encoder, prior, ids, b, False)
        body, digest, x, teacher, before, old = sample
        after = predictor.decode(encoder, updated, "calibrated", body)
        new = float(distill._kl(teacher, _logp(model, after, ids[-64:])[0]))
        change = _rows([v for _, v in after]).float() - before.float()
        rms = change.square().mean(1).sqrt().sort().values
        physical = x @ (updated[2].double() - a) @ b
        assert torch.isfinite(rms).all() and rms[-1] > 0 and math.isfinite(old + new)
        record("continuation", window=label, prefix=len(ids)-64, suffix=64, body=digest, before=old, after=new,
               p99=float(rms[math.ceil(.99 * len(rms))-1]), maximum=float(rms[-1]),
               energy=float(physical.square().sum()), base=float((x @ a @ b).square().sum()))
    for p in trainable:
        p.requires_grad_(True)
    # The ordinary #351 replay diagnostic uses all of D, separately from D's held suffix.
    return _prefix(model, encoder, chunks[3])[2]


if __name__ == "__main__":
    matched_run.main("kl_predictor", fit)
