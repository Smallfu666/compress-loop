"""CPU contracts for reconstruction-credit aggregation in solutions/v8_credit.py."""
import io
import unittest

import torch
from transformers import DynamicCache

from test_v6 import NoCuda, build, load, save_bytes, tensors


class V8CreditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok, cls.model, cls.ids, cls.kv = build()

    def kv_copy(self):
        return [(k.clone(), v.clone()) for k, v in self.kv]

    def compress(self, mod):
        with NoCuda():
            comp = mod.KVCompressor(self.model, self.tok)
            return comp, save_bytes(comp.compress(self.kv_copy(), None, {"input_ids": self.ids}))

    @torch.no_grad()
    def reference(self, chunk):
        """Attention probabilities from the model itself, aggregated outside the candidate."""
        n = self.kv[0][0].shape[2]
        H = self.kv[0][0].shape[1]
        body = self.ids[:, 3:]
        with NoCuda():
            comp = load("v8_credit", KVH_CHUNK=chunk).KVCompressor(self.model, self.tok)
        head = comp.repeat_prompt("cpu")
        max_credit = torch.zeros(len(self.kv), H, n)
        sum_credit = torch.zeros_like(max_credit)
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
                max_credit[li] = torch.maximum(max_credit[li], p.amax(2).amax(1))
                body_queries = p[:, :, head.shape[1]:, :]
                sum_credit[li] += body_queries.sum((1, 2))
            del cache
        return {"max": max_credit, "sum": sum_credit}

    def test_default_reproduces_v5_bytes(self):
        five = load("v5")
        eight = load("v8_credit", KVH_RECON_AGG="max")
        with NoCuda():
            old = save_bytes(five.KVCompressor(self.model, self.tok).compress(
                self.kv_copy(), None, {"input_ids": self.ids}))
        new = self.compress(eight)[1]
        self.assertGreater(len(old), 1000)
        self.assertEqual(old, new)

    def test_multiple_chunk_aggregates_match_model_attention(self):
        chunk = 64
        got = {}
        for mode in ("max", "sum"):
            mod = load("v8_credit", KVH_RECON_AGG=mode, KVH_CHUNK=chunk, KVH_QSUB=3)
            with NoCuda():
                comp = mod.KVCompressor(self.model, self.tok)
            got[mode] = comp.recon_scores(self.kv_copy(), {"input_ids": self.ids})
        # Check candidate hooks before output_attentions installs the reference's own capture hooks.
        for layer in self.model.model.layers:
            self.assertFalse(layer.self_attn._forward_pre_hooks)
        expected = self.reference(chunk)
        for mode in ("max", "sum"):
            self.assertLess(float((got[mode] - expected[mode]).abs().max()), 0.02, mode)
            self.assertLess(float((got[mode] - expected[mode]).abs().max() /
                                  expected[mode].abs().max().clamp_min(1e-12)), 1e-3, mode)
        self.assertGreater(float((got["sum"] - got["max"]).abs().max()), 1e-3)
        self.assertTrue(bool((got["sum"] + 1e-5 >= got["max"]).all()))

    def test_sum_is_invariant_to_query_subbatch_size(self):
        scores = []
        for qsub in (3, 1024):
            mod = load("v8_credit", KVH_RECON_AGG="sum", KVH_CHUNK=64, KVH_QSUB=qsub)
            with NoCuda():
                comp = mod.KVCompressor(self.model, self.tok)
            scores.append(comp.recon_scores(self.kv_copy(), {"input_ids": self.ids}))
        self.assertTrue(torch.allclose(scores[0], scores[1], atol=1e-4, rtol=1e-5))

    def test_sum_roundtrip_is_finite_and_preserves_total_counts(self):
        outs = {}
        for mode in ("max", "sum"):
            mod = load("v8_credit", KVH_RECON_AGG=mode)
            comp, blob = self.compress(mod)
            obj = torch.load(io.BytesIO(blob), weights_only=False)
            for value in tensors(obj):
                self.assertTrue(torch.isfinite(value.float()).all(), mode)
            with NoCuda():
                outs[mode] = mod.KVCompressor(self.model, self.tok).decompress(obj)
        for (k0, v0, m0), (k1, v1, m1) in zip(outs["max"], outs["sum"]):
            # Aggregates may redistribute a layer's fixed budget across heads, changing packed sequence length.
            self.assertEqual(int(m0.sum()), int(m1.sum()))
            self.assertTrue(torch.isfinite(k1).all() and torch.isfinite(v1).all())

    def test_bad_switch_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "KVH_RECON_AGG"):
            load("v8_credit", KVH_RECON_AGG="logsumexp")


if __name__ == "__main__":
    unittest.main()
