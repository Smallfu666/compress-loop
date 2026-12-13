"""CPU contracts for soft eviction in solutions/v7_merge.py."""
import io
import unittest

import torch

from test_v6 import NoCuda, build, load, save_bytes, tensors


def manual_merge(x, selected, scores, weight_mode):
    """Independent loop implementation; ties go to the lower-position anchor."""
    out = x.clone()
    for h in range(x.shape[0]):
        anchors = selected[h].nonzero().flatten().tolist()
        groups = {a: [] for a in anchors}
        for t in range(x.shape[1]):
            a = min(anchors, key=lambda u: (abs(t - u), u))
            groups[a].append(t)
        for a, members in groups.items():
            idx = torch.tensor(members)
            if weight_mode == "uniform":
                w = torch.ones(len(members))
            else:
                all_w = scores[h].float().clamp_min(0)
                floor = all_w.mean().clamp_min(1e-12) * 1e-3
                w = torch.maximum(all_w[idx], floor)
            out[h, a] = (x[h, idx].float() * w[:, None]).sum(0) / w.sum()
    return out


class V7MergeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok, cls.model, cls.ids, cls.kv = build()

    def kv_copy(self):
        return [(k.clone(), v.clone()) for k, v in self.kv]

    def compress(self, mod):
        with NoCuda():
            comp = mod.KVCompressor(self.model, self.tok)
            return comp, save_bytes(comp.compress(self.kv_copy(), None, {"input_ids": self.ids}))

    def test_off_reproduces_v5_bytes(self):
        five = load("v5")
        seven = load("v7_merge", KVH_MERGE="off")
        with NoCuda():
            old = save_bytes(five.KVCompressor(self.model, self.tok).compress(
                self.kv_copy(), None, {"input_ids": self.ids}))
        new = self.compress(seven)[1]
        self.assertGreater(len(old), 1000)
        self.assertEqual(old, new)

    def test_nearest_uniform_merge_matches_independent_loops(self):
        torch.manual_seed(5)
        k, v = torch.randn(2, 9, 128), torch.randn(2, 9, 128)
        selected = torch.zeros(2, 9, dtype=torch.bool)
        selected[0, [0, 4, 6]] = True
        selected[1, [1, 4, 8]] = True
        scores = torch.rand(2, 9)
        mod = load("v7_merge")
        got_k, got_v = mod.merge_nearest(k, v, selected, scores, "kv", "uniform")
        self.assertTrue(torch.allclose(got_k, manual_merge(k, selected, scores, "uniform"), atol=1e-5))
        self.assertTrue(torch.allclose(got_v, manual_merge(v, selected, scores, "uniform"), atol=1e-5))
        # Position 2 is equidistant from anchors 0 and 4 in head 0 and must merge left.
        expected_left = k[0, [0, 1, 2]].mean(0)
        self.assertTrue(torch.allclose(got_k[0, 0], expected_left, atol=1e-5))

    def test_score_weighted_merge_and_zero_groups(self):
        torch.manual_seed(6)
        k, v = torch.randn(1, 7, 128), torch.randn(1, 7, 128)
        selected = torch.tensor([[True, False, False, True, False, False, True]])
        scores = torch.tensor([[1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0]])
        mod = load("v7_merge")
        got_k, got_v = mod.merge_nearest(k, v, selected, scores, "kv", "score")
        self.assertTrue(torch.allclose(got_k, manual_merge(k, selected, scores, "score"), atol=1e-5))
        self.assertTrue(torch.allclose(got_v, manual_merge(v, selected, scores, "score"), atol=1e-5))
        zeros = torch.zeros_like(scores)
        zero_k, zero_v = mod.merge_nearest(k, v, selected, zeros, "kv", "score")
        self.assertTrue(torch.isfinite(zero_k).all() and torch.isfinite(zero_v).all())
        self.assertTrue(torch.allclose(zero_v, manual_merge(v, selected, zeros, "uniform"), atol=1e-5))

    def test_value_only_leaves_keys_untouched(self):
        torch.manual_seed(7)
        k, v = torch.randn(1, 6, 128), torch.randn(1, 6, 128)
        selected = torch.tensor([[True, False, True, False, True, False]])
        scores = torch.rand(1, 6)
        mod = load("v7_merge")
        got_k, got_v = mod.merge_nearest(k, v, selected, scores, "v", "score")
        self.assertIs(got_k, k)
        self.assertTrue(torch.equal(got_k, k))
        self.assertTrue(torch.allclose(got_v, manual_merge(v, selected, scores, "score"), atol=1e-5))

    def test_roundtrip_preserves_layout_and_is_finite(self):
        outs = {}
        for mode in ("off", "v", "kv"):
            mod = load("v7_merge", KVH_MERGE=mode)
            comp, blob = self.compress(mod)
            obj = torch.load(io.BytesIO(blob), weights_only=False)
            for value in tensors(obj):
                self.assertTrue(torch.isfinite(value.float()).all(), mode)
            with NoCuda():
                out = mod.KVCompressor(self.model, self.tok).decompress(obj)
            outs[mode] = out
            for k, v, mask in out:
                self.assertEqual(k.shape, v.shape, mode)
                self.assertTrue(torch.isfinite(k).all() and torch.isfinite(v).all(), mode)
                self.assertEqual(mask.dtype, torch.bool, mode)
        for (k0, v0, m0), (kv, vv, mv), (kk, vk, mk) in zip(outs["off"], outs["v"], outs["kv"]):
            self.assertTrue(torch.equal(m0, mv) and torch.equal(m0, mk))
            self.assertTrue(torch.equal(k0, kv))  # V-only cannot perturb the quantized keys
            self.assertFalse(torch.equal(v0, vv))
            self.assertFalse(torch.equal(v0, vk))
        for m in self.model.modules():
            for name in ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks"):
                self.assertFalse(getattr(m, name), f"{type(m).__name__}.{name}")

    def test_bad_switches_are_rejected(self):
        for env, word in (({"KVH_MERGE": "add"}, "KVH_MERGE"),
                          ({"KVH_MERGE_WEIGHT": "median"}, "KVH_MERGE_WEIGHT")):
            with self.assertRaisesRegex(ValueError, word):
                load("v7_merge", **env)


if __name__ == "__main__":
    unittest.main()
