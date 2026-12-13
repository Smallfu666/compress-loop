"""CPU contract tests for solutions/v6.py: python -m unittest discover -s kvhack/tests.

No GPU here, so the model is a small randomly initialised Qwen3 (head_dim 128, as the codec assumes) and the
tokenizer is Qwen3-0.6B's when it is already cached, else a stub with the same two methods. Everything runs in
float32 so the score reference is exact to fp32 rounding.
"""
import importlib.util
import io
import os
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer, DynamicCache, Qwen3Config, Qwen3ForCausalLM

HERE = Path(__file__).resolve().parents[1]
SOL = HERE / "solutions"
N = 200  # context tokens: four 64-token replay chunks
BASE_ENV = {"KVH_TIERS": "0.20:3/2", "KVH_SCOPE": "layer", "KVH_SCORE": "kvzip", "KVH_ANCHOR": "0",
            "KVH_CHUNK": "64"}


class StubTok:
    """The two tokenizer methods v6 uses, when the real tokenizer is not cached."""

    eos_token_id = 1
    im_start = 7

    def __len__(self):
        return 512

    def convert_tokens_to_ids(self, token):
        return self.im_start if token == "<|im_start|>" else 1

    def __call__(self, text, add_special_tokens=False):
        h = sum(map(ord, text))
        return SimpleNamespace(input_ids=[(h + 37 * i) % 500 + 8 for i in range(11)])


class NoCuda:
    """v5 allocates its Hadamard matrix on a GPU unconditionally; there is none in this test."""

    def __enter__(self):
        self.orig = torch.Tensor.cuda
        torch.Tensor.cuda = lambda self, *a, **k: self
        return self

    def __exit__(self, *exc):
        torch.Tensor.cuda = self.orig


def load(name, **env):
    """Import a solution module with a fresh environment: v5 and v6 read their constants at import."""
    saved = {k: os.environ.pop(k) for k in list(os.environ) if k.startswith("KVH_")}
    os.environ.update(BASE_ENV)
    os.environ.update({k: str(v) for k, v in env.items()})
    try:
        modname = f"kvhack_{name}_{abs(hash((name, tuple(sorted(env.items())))))}"
        spec = importlib.util.spec_from_file_location(modname, SOL / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        for k in [k for k in os.environ if k.startswith("KVH_")]:
            del os.environ[k]
        os.environ.update(saved)


def build():
    try:
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True)
    except OSError:
        tok = StubTok()
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=len(tok), hidden_size=512, intermediate_size=1024, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=128, max_position_embeddings=4096,
                      tie_word_embeddings=True)
    cfg._attn_implementation = "eager"  # the reference reads the model's own attention probabilities
    model = Qwen3ForCausalLM(cfg).eval()
    gen = torch.Generator().manual_seed(0)
    ids = torch.randint(8, len(tok) - 1, (1, N), generator=gen)
    ids[0, 0] = tok.convert_tokens_to_ids("<|im_start|>")
    with torch.no_grad():
        cache = DynamicCache()
        model(input_ids=ids, past_key_values=cache, use_cache=True)
    return tok, model, ids, [(l.keys, l.values) for l in cache.layers]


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


class V6Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok, cls.model, cls.ids, cls.kv = build()

    def kv_copy(self):
        return [(k.clone(), v.clone()) for k, v in self.kv]

    def compress(self, mod):
        comp = mod.KVCompressor(self.model, self.tok)
        return comp, save_bytes(comp.compress(self.kv_copy(), None, {"input_ids": self.ids}))

    @torch.no_grad()
    def reference(self, comp, plus, chunk):
        """KVPress's formula from the model's own attention probabilities of the same replay pass.

        p is the softmax over the cache plus the causal repeat tokens, so the denominator is the one v6 uses.
        KVzip+ divides each query row by ||h_j|| and multiplies each key column by ||W_O v_i|| before the max.
        """
        n = self.kv[0][0].shape[2]
        body = self.ids[:, 3:]
        head = comp.repeat_prompt("cpu")
        H = self.kv[0][0].shape[1]
        L = len(self.kv)
        S = torch.zeros(L, H, n)
        norm, wov = {}, {}
        for li, (k, v) in enumerate(self.kv):
            w = self.model.model.layers[li].self_attn.o_proj.weight
            g = w.shape[1] // (H * 128)
            wov[li] = torch.einsum("j h g i, h t i -> h g t j", w.view(w.shape[0], H, g, 128).float(),
                                   v[0].float()).norm(dim=-1)

        def grab(mod, args, kwargs):
            norm[mod.layer_idx] = kwargs["hidden_states"][0].float().norm(dim=-1)

        hooks = [layer.self_attn.register_forward_pre_hook(grab, with_kwargs=True) for layer in self.model.model.layers]
        try:
            for a in range(0, body.shape[1], chunk):
                x = torch.cat([head, body[:, a:a + chunk]], 1)
                cache = DynamicCache()
                for i, (k, v) in enumerate(self.kv):
                    cache.update(k, v, i)
                out = self.model.model(input_ids=x, position_ids=torch.arange(n, n + x.shape[1])[None],
                                       past_key_values=cache, use_cache=True, output_attentions=True)
                for li, p in enumerate(out.attentions):
                    g = p.shape[1] // H
                    p = p[0][:, :, :n].float().view(H, g, -1, n)
                    if plus:
                        p = p / norm[li][None, None, :, None] * wov[li][:, :, None, :]
                    S[li] = torch.maximum(S[li], p.amax(2).amax(1))
                del cache
        finally:
            for h in hooks:
                h.remove()
        return S

    def test_switches_off_reproduces_v5_bytes(self):
        v5 = load("v5")
        with NoCuda():
            comp5 = v5.KVCompressor(self.model, self.tok)
        five = save_bytes(comp5.compress(self.kv_copy(), None, {"input_ids": self.ids}))
        six = self.compress(load("v6"))[1]
        self.assertGreater(len(five), 1000)
        self.assertEqual(five, six)

    def test_scores_match_the_kvpress_formula(self):
        got = {}
        for score, plus in (("kvzip", False), ("kvzip+", True)):
            mod = load("v6", KVH_SCORE=score, KVH_CHUNK=4096)  # one chunk: the reference needs no anchor
            comp = mod.KVCompressor(self.model, self.tok)
            got[score] = comp.recon_scores(self.kv_copy(), {"input_ids": self.ids})
            ref = self.reference(comp, plus, mod.CHUNK)
            self.assertLess(float((got[score] - ref).abs().max()), 1e-3, score)
            self.assertGreater(float(ref.std()), 1e-4, score)
        # the normalisation has to change the ranking, not just scale every score by one constant
        diff = (got["kvzip+"] - got["kvzip"]).abs()
        self.assertGreater(float(diff.max()), 1e-4)
        self.assertGreater(float((diff > 1e-4).float().mean()), 0.1)

    def test_roundtrip_in_every_scope(self):
        n = self.kv[0][0].shape[2]
        L, H = len(self.kv), self.kv[0][0].shape[1]
        for scope in ("head", "layer", "global"):
            mod = load("v6", KVH_SCOPE=scope)
            comp, blob = self.compress(mod)
            out = mod.KVCompressor(self.model, self.tok).decompress(torch.load(io.BytesIO(blob), weights_only=False))
            self.assertEqual(len(out), L, scope)
            kept = 0
            for k, v, mask in out:
                self.assertEqual(k.shape, v.shape, scope)
                self.assertEqual((k.shape[0], k.shape[3]), (1, 128), scope)
                self.assertTrue(1 <= k.shape[2] <= n, scope)
                self.assertTrue(torch.isfinite(k).all() and torch.isfinite(v).all(), scope)
                self.assertEqual((mask.dtype, tuple(mask.shape)), (torch.bool, (1, H, k.shape[2])), scope)
                # sinks and the tail are forced into the first tier, so no head can lose them
                self.assertGreaterEqual(int(mask.sum(-1).min()), mod.SINK + mod.TAIL, scope)
                kept += int(mask.sum())
            # every scope keeps the same number of slots, only their distribution over layers and heads changes
            self.assertEqual(kept, round(sum(f for f, _ in mod.TIERS) * L * H * n), scope)

    def test_compress_leaves_no_hooks(self):
        comp = load("v6").KVCompressor(self.model, self.tok)
        comp.compress(self.kv_copy(), None, {"input_ids": self.ids})
        for m in self.model.modules():
            for name in ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks"):
                self.assertFalse(getattr(m, name), f"{type(m).__name__}.{name}")

    def test_anchor_is_the_previous_chunk_tail(self):
        body = self.ids[:, 3:]
        head = load("v6").KVCompressor(self.model, self.tok).repeat_prompt("cpu")
        seen = []

        def grab(mod, args, kwargs):
            seen.append(kwargs["input_ids"].reshape(-1).clone())

        h = self.model.model.register_forward_pre_hook(grab, with_kwargs=True)
        try:
            comp = load("v6", KVH_ANCHOR=1).KVCompressor(self.model, self.tok)
            comp.recon_scores(self.kv_copy(), {"input_ids": self.ids})
        finally:
            h.remove()
        self.assertEqual(len(seen), 4)
        k = head.shape[1]
        self.assertEqual(seen[0].tolist(), torch.cat([head, body[:, :64]], 1)[0].tolist())
        for i, ids in enumerate(seen[1:], start=1):
            self.assertEqual(ids[:k].tolist(), head[0].tolist())
            self.assertEqual(ids[k:k + 8].tolist(), body[0, i * 64 - 8:i * 64].tolist())
            self.assertEqual(ids[k + 8:].tolist(), body[0, i * 64:(i + 1) * 64].tolist())

    def test_anchor_needs_a_second_chunk(self):
        one = load("v6", KVH_CHUNK=4096)
        on = load("v6", KVH_CHUNK=4096, KVH_ANCHOR=1)
        a = one.KVCompressor(self.model, self.tok).recon_scores(self.kv_copy(), {"input_ids": self.ids})
        b = on.KVCompressor(self.model, self.tok).recon_scores(self.kv_copy(), {"input_ids": self.ids})
        self.assertTrue(torch.equal(a, b))
        c = load("v6", KVH_ANCHOR=1).KVCompressor(self.model, self.tok).recon_scores(
            self.kv_copy(), {"input_ids": self.ids})
        self.assertGreater(float((a - c).abs().max()), 1e-4)

    def test_scope_moves_bytes_less_than_one_percent(self):
        v5 = load("v5")
        with NoCuda():
            five = save_bytes(v5.KVCompressor(self.model, self.tok).compress(
                self.kv_copy(), None, {"input_ids": self.ids}))
        for scope in ("global", "head"):
            six = self.compress(load("v6", KVH_SCOPE=scope))[1]
            self.assertLess(abs(len(six) - len(five)) / len(five), 0.01, scope)

    def test_empty_tier_stores_no_nan(self):
        mod = load("v6", KVH_TIERS="0.001:8,0.002:4")  # the forced sinks fill tier 0, tier 1 gets no slot
        comp, blob = self.compress(mod)
        obj = torch.load(io.BytesIO(blob), weights_only=False)
        for t in tensors(obj):
            self.assertTrue(torch.isfinite(t.float()).all())
        out = mod.KVCompressor(self.model, self.tok).decompress(obj)
        self.assertTrue(all(torch.isfinite(k).all() for k, v, m in out))

    def test_tier_edges(self):
        mod = load("v6", KVH_TIERS="0.20:3/2")
        edges = mod.tier_edges(400, 200)
        self.assertEqual(edges[0], 0)
        self.assertGreaterEqual(edges[1], mod.SINK + mod.TAIL)  # forced sink and tail slots fit in tier 0
        self.assertEqual(edges, sorted(edges))
        self.assertEqual(edges[-1], round(0.20 * 400))
        self.assertEqual(load("v6", KVH_TIERS="1.0:3/2").tier_edges(400, 200)[-1], 400)
        self.assertEqual(load("v6", KVH_TIERS="0.001:8").tier_edges(400, 200)[-1],
                         (mod.SINK + mod.TAIL) * 400 // 200)

    def test_bad_switch_values_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "KVH_SCORE"):
            load("v6", KVH_SCORE="kvzip++")
        with self.assertRaisesRegex(ValueError, "KVH_SCOPE"):
            load("v6", KVH_SCOPE="model")
        with self.assertRaisesRegex(ValueError, "KVH_POOL"):
            load("v6", KVH_POOL=2)


if __name__ == "__main__":
    unittest.main()
