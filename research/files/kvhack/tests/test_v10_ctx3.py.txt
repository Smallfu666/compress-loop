import hashlib

import pytest
import torch

from test_v10_ctx2 import ctx_flags
from test_v10_pack2 import check_cache
from test_v10_pred import D, H, L, case, compress, fit_pred, probe, serialize, standalone_roundtrip, v10


def test_one_pass_c28_archive(case, tmp_path):
    paths, packed, _, _ = case
    weights = tmp_path / "previous.pt"
    fit_pred.main([*paths, "--layers", "previous", "--ctx-scale", "--out", str(weights)])
    bundle = torch.load(weights, weights_only=True)
    pred = bundle["variants"]["previous"]
    for key, w in pred["weights"].items():
        w.zero_()
        w[0] = 1
        w[-1] = 0.25
        pred["ctx_scale"][key].fill_(0.5)
    torch.save(bundle, weights)
    n = 132
    signs = (torch.arange(n)[:, None] + torch.arange(D)) % 2 * 2 - 1
    v = signs.expand(1, H, n, D).bfloat16().clone()
    v[:, :, :4] = 0
    kv = [(torch.zeros_like(v), v) for _ in range(L)]
    scores = {l: (torch.arange(n) * L * H + l * H + torch.arange(H)[:, None]).float() for l in range(L)}
    for extra in ([], ["KVH_CTX_PASSES=1"]):
        mod = packed("previous", ["--pred", str(weights), "--pred-previous-layer"], ctx_flags(16, 2) + extra)
        blob = compress(mod.KVCompressor(None, None), kv, scores)["pack2"]
        # Captured from c28 with previous-layer, 16 prediction buckets and two scale buckets.
        assert hashlib.sha256(blob.numpy().tobytes()).hexdigest() == (
            "166d799134752adfaf43116ca4ebebc9d6abb3af71a2db8fd743c165a22452e7")


@pytest.mark.parametrize("passes", [2, 3])
@pytest.mark.parametrize("previous", [False, True])
def test_temporal_packed_processes(case, tmp_path, passes, previous):
    paths, packed, (kv, scores, _), _ = case
    base, fitted = tmp_path / "base.pt", tmp_path / "temporal.pt"
    layers = ["--layers", "previous" if previous else "independent"]
    fit_pred.main([*paths, *layers, "--ctx-scale", "--out", str(base)])
    fit_pred.main([*paths, *layers, "--ctx-temporal", "linear", "--temporal-from", str(base), "--out", str(fitted)])
    args = ["--pred", str(fitted)] + (["--pred-previous-layer"] if previous else [])
    flags = ctx_flags(16, 2) if previous else ctx_flags(8, 1)
    mod = packed("temporal", args, [*flags, f"KVH_CTX_PASSES={passes}"])
    archive, decoded = standalone_roundtrip(tmp_path / "temporal", kv, scores)
    assert mod._unpack2_blob(archive["pack2"])["ctx_passes"] == passes
    assets = torch.load(tmp_path / "temporal/assets.pt", weights_only=True)
    w = assets["pred"]["ctx_temporal"]
    assert w.shape == (L, 2, H, passes - 1, 2, D) and w.dtype == torch.float16
    plain = packed("plain", []).KVCompressor(None, None)
    check_cache(plain.decompress(compress(plain, kv, scores)), decoded)
    single = packed("single", args, flags).KVCompressor(None, None)
    assert "ctx_temporal" not in single.pred
    with pytest.raises(ValueError, match="pass count"):
        single.decompress(archive)
    with pytest.raises(ValueError, match="pass count"):
        mod.KVCompressor(None, None).decompress(compress(single, kv, scores))


def test_temporal_fixed_tables_and_short_lists(case, tmp_path):
    paths, packed, (kv, scores, _), _ = case
    base, fixed, temporal = (tmp_path / f"{name}.pt" for name in ("base", "fixed", "temporal"))
    fit_pred.main([*paths, "--layers", "independent", "--out", str(base)])
    fit_pred.main([*paths, "--ctx-from", str(base), "--out", str(fixed)])
    with pytest.raises(SystemExit, match="temporal passes require"):
        packed("missing", ["--pred", str(fixed)], ["KVH_PRED=ctx", "KVH_CTX_PASSES=3"])
    fit_pred.main([*paths, "--layers", "independent", "--ctx-temporal", "linear",
                   "--temporal-from", str(fixed), "--out", str(temporal)])
    for settings in (["KVH_STEP_K=1.600049", "KVH_TAILSTEP=.49996"],
                     ["KVH_RND=.3", "KVH_SHRINK=auto", "KVH_TIERS=.3:.8:1.4", "KVH_ROWNORM=1",
                      "KVH_NORM_K=row", "KVH_NORM_V=head"]):
        plain = packed("plain", [], settings).KVCompressor(None, None)
        flags = [*settings, "KVH_PRED=ctx", "KVH_CTX_PASSES=3", "KVH_CTX_TABLES=fixed", "KVH_PACK2=1"]
        mod = packed("fixed", ["--pred", str(temporal)], flags)
        codec = mod.KVCompressor(None, None)
        for n in (3, 5, 6, 7, 8, 9, 257):
            sample = [(k[:, :, :n], v[:, :, :n]) for k, v in kv]
            seen = {l: s[:, :n] for l, s in scores.items()}
            archive = compress(codec, sample, seen)
            stream = mod._unpack2_blob(archive["pack2"])["rans"]
            assert stream is None or "freq" not in stream
            check_cache(plain.decompress(compress(plain, sample, seen)), codec.decompress(archive))


@pytest.mark.parametrize("passes,visits", [(2, [[0, 2, 4, 6], [1, 3, 5, 7]]),
                                          (3, [[0, 4], [2, 6], [1, 3, 5, 7]])])
def test_pass_queue_contexts(passes, visits, monkeypatch):
    monkeypatch.setattr(v10, "CTX_SCALE_BUCKETS", 2)
    monkeypatch.setattr(v10, "CTX_BUCKETS", 16)
    src, key = (0, 1, 0), (0, 0, 0)
    pos = torch.tensor([1, 3, 9, 16, 21, 22, 23, 24])
    cols = torch.tensor([0, 1])
    w = torch.tensor([[1, 0], [0, 1], [0, 0], [0, 0]], dtype=torch.double)
    scale = torch.tensor([[1., 0.], [0., 0.]], dtype=torch.double)
    pred = dict(order="VK", previous=False, cols={src: cols, key: cols}, weights={key: w}, ctx_scale={key: scale})
    state = v10.PredState(25, pred)
    state.remember(src, pos[::2], torch.tensor([[1., -1.]]).expand(4, 2))
    temporal = torch.zeros(1, 2, 1, 2, 2, 2, dtype=torch.double)
    temporal[0, 0, 0, 0] = torch.tensor([[0.5, 1.], [0.25, 0.75]])
    temporal[0, 0, 0, 1] = torch.tensor([[1., 0.25], [0.5, 1.]])
    codec = object.__new__(v10.KVCompressor)
    codec.ctx_passes, codec._pred = passes, dict(ctx_temporal=temporal)
    step = torch.tensor([2.] * 5 + [0.5] * 3)
    rec = dict(rows=pos, body=torch.arange(8) < 5, stepr=step, spans=[(0, 5, 8)],
               gb=torch.tensor([[2, 3]]), gt=torch.tensor([[1, 0]]))
    symbols = torch.tensor([[1, 4], [8, -5], [0, 7], [-3, -4], [2, -1], [-2, 0], [1, 3], [9, -3]]).short()
    live = torch.ones_like(symbols, dtype=torch.bool)
    live[:5, 1] = False
    expected = symbols.masked_fill(~live, 0).float() * step[:, None]

    class OracleQueues:
        def __init__(self):
            self.calls = 0

        def take(self, ids):
            rows = visits[self.calls]
            gap = 0 if self.calls == 0 else (2 if passes == 3 and self.calls == 1 else 1)
            self.calls += 1
            want = []
            for row in rows:
                for col in range(2):
                    if not live[row, col]:
                        continue
                    present = row % 2 == 0
                    p = (1., -1.)[col] if present else 0.
                    active = present
                    if gap and row + gap < len(pos):
                        a, b = temporal[0, 0, 0, gap - 1, :, col].tolist()
                        mean = (expected[row - gap, col].item() + expected[row + gap, col].item()) / 2
                        p, active = a * mean + b * p, True
                    u = max(-3, min(3, round(2 * p / step[row].item()))) + 4 if active else 0
                    spread = ((2, 3) if row < 5 else (1, 0))[col]
                    want.append(16 * spread + 2 * u + int(present and col == 0))
            assert ids.tolist() == want
            return symbols[rows][live[rows]]

    queues = OracleQueues()
    decoded, _ = codec._ctx_rows(state, 0, 0, rec, live, None, queues=queues)
    assert queues.calls == passes
    assert torch.equal(decoded, expected)


def temporal_sample(seed, n):
    generator = torch.Generator().manual_seed(seed)
    trig = v10.rope_cos_sin(n, D, "cpu")
    pos = torch.arange(n)
    knots = torch.randn(n // 16 + 2, H, D, generator=generator)
    smooth = torch.lerp(knots[pos // 16], knots[pos // 16 + 1], (pos % 16)[:, None, None] / 16)
    shared = torch.randn(n, 1, D, generator=generator)
    kv, scores = [], {}
    for l in range(L):
        v = smooth + 0.4 * shared + 0.5 * torch.randn(n, H, D, generator=generator)
        k = 0.6 * v + 0.65 * smooth + 0.5 * torch.randn(n, H, D, generator=generator)
        kv.append(tuple(t.transpose(0, 1)[None].bfloat16() for t in (v10.rope(k, *trig), v)))
        scores[l] = torch.randn(H, n, generator=generator)
    return kv, scores


def test_temporal_synthetic_grid(case, tmp_path, monkeypatch):
    paths, packed, _, var = case
    basis, _ = probe.vq.basis_from_store(paths[1], "cpu")
    selector = probe.KVzapSelection(torch.load(paths[3], weights_only=True))
    training = []
    for seed in range(6):
        kv, selector.seen = temporal_sample(seed, 1024)
        training.append(probe.selected_coefficients(kv, selector, basis))
    monkeypatch.setattr(probe, "collect_wikitext", lambda *args: (training, var, "", ""))
    base = tmp_path / "base.pt"
    fit_pred.main([*paths, "--out", str(base)])
    plain = packed("plain", []).KVCompressor(None, None)
    samples = []
    for n in (4096, 8192, 16384):
        kv, scores = temporal_sample(2910 + n, n)
        samples.append((kv, scores, plain.decompress(compress(plain, kv, scores))))
    totals = {}
    for method, passes_grid in [("base", [1]), ("blend", [2, 3]), ("linear", [2, 3])]:
        weights = base
        if method != "base":
            weights = tmp_path / f"{method}.pt"
            fit_pred.main([*paths, "--temporal-from", str(base), "--ctx-temporal", method, "--out", str(weights)])
        for previous in (False, True):
            args = ["--pred", str(weights)] + (["--pred-previous-layer"] if previous else [])
            for passes in passes_grid:
                flags = [*ctx_flags(8, 1), f"KVH_CTX_PASSES={passes}"]
                codec = packed("grid", args, flags).KVCompressor(None, None)
                sizes = []
                for kv, scores, expected in samples:
                    obj = compress(codec, kv, scores)
                    check_cache(expected, codec.decompress(obj))
                    sizes.append(len(serialize(obj)))
                totals[method, previous, passes] = sum(sizes)
                print(f"c29 grid {method} previous={previous} passes={passes} bytes={sizes} total={sum(sizes)}")
    pooled = {m: sum(totals[m, prev, p] for prev in (False, True) for p in (2, 3)) for m in ("blend", "linear")}
    best = min(pooled, key=pooled.get)
    print(f"c29 grid fit selection: {best}, pooled bytes={pooled}")
    for previous in (False, True):
        assert totals[best, previous, 3] < totals["base", previous, 1]
