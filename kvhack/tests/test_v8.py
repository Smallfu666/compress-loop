"""CPU contract tests for solutions/v8.py: python -m unittest discover -s kvhack/tests.

No GPU here: the model is a small randomly initialised Qwen3 (head_dim 128, as the codec assumes) and the scorer
reads a synthetic assets.pt with the same layout as the real one, so nothing in this file needs a download. The
two tests that need the real nvidia/KVzap-linear-Qwen3-8B weights (solutions/assets.pt, built by
tools/make_kvzap_assets.py) skip when that file is absent.
"""
import importlib.util
import io
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import DynamicCache, Qwen3Config, Qwen3ForCausalLM

HERE = Path(__file__).resolve().parents[1]
SOL = HERE / "solutions"
N = 200  # context tokens
BASE_ENV = {"KVH_TIERS": "0.20:3/2", "KVH_SCOPE": "layer", "KVH_SELECT": "tiers", "KVH_POOL": "1",
            "KVH_THR": "-4", "KVH_SW": "128", "KVH_CHUNK": "64"}


class NoCuda:
    """v7 allocates its Hadamard matrix on a GPU unconditionally; there is none in this test."""

    def __enter__(self):
        self.orig = torch.Tensor.cuda
        torch.Tensor.cuda = lambda self, *a, **k: self
        return self

    def __exit__(self, *exc):
        torch.Tensor.cuda = self.orig


def load(name, **env):
    """Import a solution module with a fresh environment: both read their constants at import."""
    return load_env(name, BASE_ENV, **env)


def load_env(name, base, **env):
    saved = {k: os.environ.pop(k) for k in list(os.environ) if k.startswith("KVH_")}
    os.environ.update(base)
    os.environ.update({k: str(v) for k, v in env.items()})
    try:
        modname = f"kvhack_{name}_{abs(hash((name, tuple(sorted(env.items())))))}"
        return load_path(SOL / f"{name}.py", modname)
    finally:
        for k in [k for k in os.environ if k.startswith("KVH_")]:
            del os.environ[k]
        os.environ.update(saved)


def load_path(path, modname="kvhack_module"):
    spec = importlib.util.spec_from_file_location(modname, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_assets(path, layers=2, heads=2, dim=512, seed=0):
    gen = torch.Generator().manual_seed(seed)
    w = torch.randn(layers, heads, dim, generator=gen) / dim ** 0.5
    b = torch.randn(layers, heads, generator=gen) * 0.5
    torch.save({"w": w, "b": b}, path)
    return w, b


def build():
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=256, hidden_size=512, intermediate_size=1024, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=128, max_position_embeddings=4096,
                      tie_word_embeddings=True)
    cfg._attn_implementation = "eager"
    model = Qwen3ForCausalLM(cfg).eval()
    gen = torch.Generator().manual_seed(0)
    ids = torch.randint(8, 255, (1, N), generator=gen)
    kv, hidden = prefill(model, ids)
    return model, ids, kv, hidden


def prefill(model, ids):
    """Prefill `ids`; return the cache and the attention input of every layer, as observe_prefill receives it."""
    got = {}
    hooks = [layer.self_attn.register_forward_pre_hook(
        lambda mod, a, k, i=i: got.__setitem__(i, k["hidden_states"].clone()), with_kwargs=True)
        for i, layer in enumerate(model.model.layers)]
    try:
        with torch.no_grad():
            cache = DynamicCache()
            model(input_ids=ids, past_key_values=cache, use_cache=True)
    finally:
        for h in hooks:
            h.remove()
    return [(layer.keys, layer.values) for layer in cache.layers], [got[i] for i in range(len(got))]


def save_bytes(obj):
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


def tensors(obj):
    if torch.is_tensor(obj):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from tensors(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from tensors(v)


class V8Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.ids, cls.kv, cls.hidden = build()
        cls.tmp = tempfile.mkdtemp()
        cls.assets = os.path.join(cls.tmp, "assets.pt")
        cls.w, cls.b = write_assets(cls.assets)
        cls.real = SOL / "assets.pt"

    def kv_copy(self, kv=None, n=None):
        kv = self.kv if kv is None else kv
        return [(k[:, :, :n].clone(), v[:, :, :n].clone()) for k, v in kv]

    def compressor(self, **env):
        return load("v8", KVH_ASSETS=self.assets, **env).KVCompressor(self.model, None)

    def observe(self, comp, hidden=None):
        for i, h in enumerate(self.hidden if hidden is None else hidden):
            comp.observe_prefill(i, h, None, None, None)

    def compress(self, comp, kv=None):
        return save_bytes(comp.compress(self.kv_copy(kv), None, {"input_ids": self.ids}))

    def test_same_scores_give_v7_bytes(self):
        torch.manual_seed(1)
        fake = torch.randn(len(self.kv), self.kv[0][0].shape[1], N)
        seven = load("v7")
        with NoCuda():
            c7 = seven.KVCompressor(self.model, None)
            c7.recon_scores = lambda kv, info: fake.clone()
            b7 = self.compress(c7)
        c8 = self.compressor()
        c8.zap_scores = lambda kv: fake.clone()
        b8 = self.compress(c8)
        self.assertGreater(len(b7), 1000)
        self.assertEqual(b7, b8)
        # and the reader agrees: same length, same mask, same values
        with NoCuda():
            out7 = seven.KVCompressor(self.model, None).decompress(torch.load(io.BytesIO(b7), weights_only=False))
        out8 = load("v8", KVH_ASSETS=self.assets).KVCompressor(self.model, None).decompress(
            torch.load(io.BytesIO(b8), weights_only=False))
        for (k7, v7, m7), (k8, v8, m8) in zip(out7, out8):
            self.assertTrue(torch.equal(k7, k8) and torch.equal(v7, v8) and torch.equal(m7, m8))
            self.assertEqual(k8.shape[2], N)  # v7's full length, not the kept count

    def test_scores_match_the_upstream_linear(self):
        # kvpress/presses/kvzap_press.py:80-83 casts layers[i] to the hidden dtype and applies it to the attention
        # layer's hidden states, transposed to [batch, kv_heads, seq].
        comp = self.compressor()
        self.observe(comp)
        kv = self.kv_copy()
        S = comp.zap_scores(kv)
        self.assertEqual(tuple(S.shape), (len(kv), 2, N))
        lin = torch.nn.Linear(512, 2)
        lin.weight.data, lin.bias.data = self.w[0], self.b[0]
        for li in range(len(kv)):
            lin.weight.data, lin.bias.data = self.w[li], self.b[li]
            ref = lin(self.hidden[li].float()).transpose(1, 2)[0]
            self.assertTrue(torch.allclose(S[li], ref, rtol=1e-6, atol=1e-6), li)
        # the judge's hidden states are bf16 and upstream runs the linear in that dtype, so the score is the bf16
        # one: the stored value must be exactly what nn.Linear in bf16 returns, widened to float32
        h16 = (self.hidden[0] / self.hidden[0].pow(2).mean(-1, keepdim=True).sqrt()).bfloat16()
        comp.observe_prefill(0, h16, None, None, None)
        lin16 = torch.nn.Linear(512, 2).to(torch.bfloat16)
        lin16.weight.data, lin16.bias.data = self.w[0].bfloat16(), self.b[0].bfloat16()
        ref16 = lin16(h16).transpose(1, 2)[0].float()
        self.assertTrue(torch.equal(comp.seen[0], ref16))
        self.assertTrue(torch.equal(comp.seen[0], comp.seen[0].bfloat16().float()))  # not a float32 matmul
        self.assertGreater(float(ref16.std()), 1e-3)

    def test_scores_do_not_depend_on_the_other_tokens(self):
        comp = self.compressor()
        self.observe(comp)
        full = comp.zap_scores(self.kv_copy())
        part = self.compressor()
        part.observe_prefill(0, self.hidden[0][:, :50], None, None, None)
        self.assertTrue(torch.allclose(full[0][:, :50], part.seen[0], atol=1e-6))

    def test_second_item_does_not_see_the_first(self):
        comp = self.compressor()
        self.observe(comp)
        a = self.compress(comp)
        self.assertEqual(comp.seen, {})  # compress drops the prefill it scored
        # a compress() with no fresh prefill must say so instead of reusing the first item's scores
        with self.assertRaisesRegex(RuntimeError, "observe_prefill"):
            comp.compress(self.kv_copy(), None, {"input_ids": self.ids})
        # item 2 is shorter and has its own hidden states
        n = 120
        torch.manual_seed(2)
        hidden = [torch.randn(1, n, 512) for _ in self.kv]
        self.observe(comp, hidden)
        b = self.compress(comp, self.kv_copy(n=n))
        fresh = self.compressor()
        self.observe(fresh, hidden)
        self.assertEqual(b, self.compress(fresh, self.kv_copy(n=n)))
        self.assertNotEqual(len(a), len(b))
        # a stale layer count or length is an error, not a silently wrong artifact
        self.observe(comp, hidden)
        with self.assertRaisesRegex(RuntimeError, "kv_heads, tokens"):
            comp.compress(self.kv_copy(), None, {"input_ids": self.ids})

    def test_missing_assets_is_a_clear_error(self):
        missing = os.path.join(self.tmp, "nope.pt")
        with self.assertRaisesRegex(FileNotFoundError, "make_kvzap_assets.py"):
            load("v8", KVH_ASSETS=missing).KVCompressor(self.model, None)
        # the default is assets.pt next to the solution, which is where the judge unpacks both files
        self.assertEqual(load("v8").asset_path(), str(SOL / "assets.pt"))
        bad = os.path.join(self.tmp, "bad.pt")
        for w, b in ((torch.zeros(2, 2, 7), torch.zeros(2, 2, 1)), (torch.zeros(2, 2), torch.zeros(2, 2))):
            torch.save({"w": w, "b": b}, bad)
            with self.assertRaisesRegex(ValueError, "layers, kv_heads, hidden"):
                load("v8", KVH_ASSETS=bad).KVCompressor(self.model, None)
        # an assets file for another model says which dimension is wrong
        other = os.path.join(self.tmp, "other.pt")
        write_assets(other, dim=256)
        with self.assertRaisesRegex(ValueError, "hidden size 256"):
            self.observe(load("v8", KVH_ASSETS=other).KVCompressor(self.model, None))
        with self.assertRaisesRegex(ValueError, "cannot score layer 2"):
            comp = self.compressor()
            comp.observe_prefill(2, self.hidden[0], None, None, None)

    def test_roundtrip_in_both_modes(self):
        L, H = len(self.kv), self.kv[0][0].shape[1]
        for select in ("tiers", "threshold"):
            mod = load("v8", KVH_ASSETS=self.assets, KVH_SELECT=select, KVH_THR="0")
            comp = mod.KVCompressor(self.model, None)
            self.observe(comp)
            blob = self.compress(comp)
            obj = torch.load(io.BytesIO(blob), weights_only=False)
            self.assertTrue(all(torch.isfinite(t.float()).all() for t in tensors(obj)), select)
            # no model at all: decompress must not need one
            out = mod.KVCompressor(None, None).decompress(obj)
            kept = 0
            floor = mod.SINK + mod.TAIL if select == "tiers" else min(N, mod.SW)
            for k, v, mask in out:
                self.assertEqual((k.shape, k.shape[2], k.dtype), (v.shape, N, torch.bfloat16), select)
                self.assertEqual((mask.dtype, tuple(mask.shape)), (torch.bool, (1, H, N)), select)
                self.assertTrue(torch.isfinite(k).all() and torch.isfinite(v).all(), select)
                self.assertGreaterEqual(int(mask.sum(-1).min()), floor, select)
                kept += int(mask.sum())
            if select == "tiers":
                self.assertEqual(kept, round(sum(f for f, _ in mod.TIERS) * L * H * N))
            else:
                self.assertLess(kept, L * H * N)  # a threshold of 0 does drop slots
                self.assertGreaterEqual(kept, L * H * mod.SW)

    def test_threshold_mode_keeps_the_upstream_rule(self):
        # DMSPress evicts slots with score < threshold but never the last sliding_window_size tokens, and protects
        # nothing else (kvpress/presses/dms_press.py:63,99-106); there is no upstream tier split, so all kept slots
        # use tier 0. The reference below is built from the raw scores only, not from what compress() stores.
        L, H = len(self.kv), self.kv[0][0].shape[1]
        mod = load("v8", KVH_ASSETS=self.assets, KVH_SELECT="threshold", KVH_THR="-1.5", KVH_SW="32",
                   KVH_TIERS="0.25:3/2,0.5:2/1")
        i = torch.arange(N)
        raw = (-10 * (i - N / 2).abs() / (N / 2)).expand(L, H, N).clone()  # 0 in the middle, -10 at both ends
        keep = (raw >= -1.5)
        keep[:, :, N - 32:] = True
        self.assertTrue(bool(keep[0, 0, 100]))  # the threshold keeps a slot outside the window
        self.assertFalse(bool(keep[0, 0, 140]))  # neither rule keeps the middle of the second half
        self.assertFalse(bool(keep[0, 0, 0]))  # a low-scoring sink is evicted: upstream protects no sink
        comp = mod.KVCompressor(self.model, None)
        comp.zap_scores = lambda kv: raw.clone()
        obj = torch.load(io.BytesIO(self.compress(comp)), weights_only=False)
        out = mod.KVCompressor(None, None).decompress(obj)
        for li in range(L):
            cnt = [obj["layers"][li][j + 1]["cnt"] for j in range(len(mod.TIERS))]
            self.assertTrue(torch.equal(cnt[0].long(), keep[li].sum(-1)), li)
            self.assertEqual(int(cnt[1].sum()), 0)  # the second tier is empty in threshold mode
            # the artifact packs the kept slots at the front of each head and the mask marks that prefix
            self.assertTrue(torch.equal(out[li][2][0].sum(-1), keep[li].sum(-1)), li)
        # an empty tier still round-trips to finite values
        self.assertTrue(all(torch.isfinite(k).all() for k, v, m in out))

    def test_compress_leaves_no_hooks_and_no_model_weights(self):
        comp = self.compressor()
        self.observe(comp)
        self.compress(comp)
        for m in self.model.modules():
            for name in ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks"):
                self.assertFalse(getattr(m, name), f"{type(m).__name__}.{name}")
        weights = {id(p) for p in self.model.parameters()}
        self.assertFalse([k for k, v in vars(comp).items() if id(v) in weights])
        self.assertNotIn("model", vars(comp))

    def test_bad_switch_values_are_rejected(self):
        for env, word in (({"KVH_SELECT": "ratio"}, "KVH_SELECT"), ({"KVH_SCOPE": "model"}, "KVH_SCOPE"),
                          ({"KVH_POOL": "2"}, "KVH_POOL")):
            with self.assertRaisesRegex(ValueError, word):
                load("v8", KVH_ASSETS=self.assets, **env)

    def test_defaults_are_the_global_budget(self):
        mod = load_env("v8", {}, KVH_ASSETS=self.assets)  # no KVH_* at all: the module's own defaults
        self.assertEqual((mod.SCOPE, mod.POOL, mod.SELECT), ("global", 1, "tiers"))
        self.assertEqual(mod.TIERS, [(0.125, (3, 2))])

    def test_global_scope_keeps_the_forced_slots_per_head(self):
        L, H, n = len(self.kv), self.kv[0][0].shape[1], N
        # a fraction below the forced floor: the whole global budget is the sinks and the tail, so every
        # (layer, head) keeps them even though layer 0 holds all of the mass
        mod = load("v8", KVH_ASSETS=self.assets, KVH_SCOPE="global", KVH_TIERS="0.001:3/2")
        fake = torch.zeros(L, H, n)
        fake[0] = 1e3
        comp = mod.KVCompressor(self.model, None)
        comp.zap_scores = lambda kv: fake.clone()
        obj = torch.load(io.BytesIO(self.compress(comp)), weights_only=False)
        out = mod.KVCompressor(None, None).decompress(obj)
        for li in range(L):
            self.assertTrue(torch.equal(obj["layers"][li][1]["cnt"].long(),
                                        torch.full((H,), mod.SINK + mod.TAIL)), li)
            self.assertTrue(torch.equal(out[li][2][0].sum(-1), torch.full((H,), mod.SINK + mod.TAIL)), li)
        S = fake.clone()
        S[:, :, :mod.SINK] = float("inf")
        S[:, :, n - mod.TAIL:] = float("inf")
        sel = mod.KVCompressor(None, None).selection(S, n)[0]
        self.assertTrue(bool(sel[:, :, :mod.SINK].all()) and bool(sel[:, :, n - mod.TAIL:].all()))
        self.assertTrue(torch.equal(sel.sum(-1), torch.full((L, H), mod.SINK + mod.TAIL)))

    def test_baked_file_and_assets_initialize(self):
        # a submission is two files: the baked compress.py and the assets.pt next to it
        out = os.path.join(self.tmp, "sub")
        os.makedirs(out, exist_ok=True)
        baked = os.path.join(out, "compress.py")
        subprocess.run([sys.executable, str(HERE / "tools" / "bake.py"), str(SOL / "v8.py"), baked,
                        "KVH_TIERS=0.125:3/2"], check=True, capture_output=True)
        with self.assertRaises(FileNotFoundError):
            load_path(baked).KVCompressor(None, None)  # the code alone cannot score
        shutil.copy(self.assets, os.path.join(out, "assets.pt"))
        mod = load_path(baked)
        a, b = mod.KVCompressor(None, None), mod.KVCompressor(None, None)
        self.assertTrue(torch.equal(a.w, b.w) and torch.equal(a.b, b.b))  # __init__ is deterministic
        self.assertEqual((mod.SCOPE, mod.SELECT, mod.TIERS), ("global", "tiers", [(0.125, (3, 2))]))

    @unittest.skipUnless((SOL / "assets.pt").exists(), "run tools/make_kvzap_assets.py to test the real weights")
    def test_real_assets_are_the_pinned_kvzap_linear(self):
        mod = load_env("v8", {}, KVH_ASSETS=self.real)  # the shipped defaults, not the test environment
        self.assertEqual((mod.SCOPE, mod.POOL, mod.TIERS), ("global", 1, [(0.125, (3, 2))]))
        comp = mod.KVCompressor(None, None)
        self.assertEqual(tuple(comp.w.shape), (36, 8, 4096))  # 36 layers, 8 kv heads, Qwen3-8B hidden
        self.assertEqual(tuple(comp.b.shape), (36, 8))
        a = torch.load(self.real, map_location="cpu", weights_only=True)
        self.assertEqual(a["source"], "nvidia/KVzap-linear-Qwen3-8B@bfb0a917")
        self.assertEqual(a["sha256"], "5644c68015805da08fea883a39da0ca4ef0102f6e62f0e2ea3fb76b3ad2a36d3")
        # the real weights on bf16 hidden states with the scale a layernorm leaves, against nn.Linear in bf16
        torch.manual_seed(3)
        n = 512
        h = torch.randn(1, n, 4096)
        h = (h / h.pow(2).mean(-1, keepdim=True).sqrt()).bfloat16()
        for li in range(36):
            comp.observe_prefill(li, h, None, None, None)
        z = torch.zeros(1, 8, n, 128, dtype=torch.bfloat16)
        S = comp.zap_scores([(z, z)] * 36)
        ref = torch.empty(36, 8, n)
        for li in range(36):
            lin = torch.nn.Linear(4096, 8).to(torch.bfloat16)
            lin.weight.data, lin.bias.data = a["w"][li].bfloat16(), a["b"][li].bfloat16()
            ref[li] = lin(h).transpose(1, 2)[0].float()
        self.assertTrue(torch.equal(S, ref))
        self.assertGreater(float(ref.detach().std()), 1e-3)  # the comparison is not two constants
        # the scope of the default config: one budget for the whole model, ranked with topk instead of
        # argsort + scatter, and no tie on the boundary so the kept set is determined
        S[:, :, :mod.SINK] = float("inf")
        S[:, :, n - mod.TAIL:] = float("inf")
        sel = comp.selection(S, n)[0]
        flat = S.reshape(-1)
        k = mod.tier_edges(flat.numel(), n)[1]
        kth = flat.topk(k).values[-1]
        self.assertEqual(int(sel.sum()), k)
        # every slot above the k-th value is kept and none below it, so the kept set is a valid top-k even
        # though bf16 scores tie in blocks at the boundary
        above = flat.view_as(sel) > kth
        self.assertTrue(bool(sel[above].all()) and not bool(sel[flat.view_as(sel) < kth].any()))
        self.assertLess(int((flat == kth).sum()), k)
        # one global budget lands unevenly on the layers; a per-layer budget would give every layer the same count
        self.assertGreater(len({int(c) for c in sel.sum(-1).sum(-1)}), 1)


if __name__ == "__main__":
    unittest.main()
