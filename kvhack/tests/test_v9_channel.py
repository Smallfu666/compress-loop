"""CPU contracts for per-head channel-mixed K precision in solutions/v9_channel.py."""
import io
import unittest

import torch

from test_v6 import NoCuda, build, load, save_bytes, tensors


class V9ChannelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok, cls.model, cls.ids, cls.kv = build()

    def kv_copy(self):
        return [(k.clone(), v.clone()) for k, v in self.kv]

    def compress(self, mod):
        comp = mod.KVCompressor(self.model, self.tok)
        return comp, save_bytes(comp.compress(self.kv_copy(), None, {"input_ids": self.ids}))

    def unload(self, mod, blob):
        obj = torch.load(io.BytesIO(blob), weights_only=False)
        return mod.KVCompressor(self.model, self.tok).decompress(obj)

    def test_off_reproduces_v6_bytes(self):
        six = load("v6")
        nine = load("v9_channel", KVH_CHANNEL="off")
        self.assertEqual(self.compress(six)[1], self.compress(nine)[1])

    def test_profile_is_computed_in_the_actual_quantization_coordinates(self):
        mod = load("v9_channel", KVH_CHANNEL="rms")
        with NoCuda():
            comp = mod.KVCompressor(self.model, self.tok)
            raw = self.kv[0][0][0].float()
            centered = raw - raw.mean(1, keepdim=True)
            expected = mod.channel_order(centered @ comp.H, "rms")
        obj = torch.load(io.BytesIO(self.compress(mod)[1]), weights_only=False)
        actual = obj["layers"][0][1]["k"]["order"]
        self.assertTrue(torch.equal(actual, expected.to(torch.int16)))
        original_order = mod.channel_order(raw, "rms")
        self.assertFalse(torch.equal(actual, original_order.to(torch.int16)))

    def test_artifact_profile_is_self_describing_and_validated(self):
        mod = load("v9_channel", KVH_CHANNEL="rms")
        blob = self.compress(mod)[1]
        obj = torch.load(io.BytesIO(blob), weights_only=False)
        self.assertEqual(obj["channel_profile"]["mode"], "rms")
        self.assertEqual(obj["channel_profile"]["split"], [16, 112])
        bad = load("v9_channel", KVH_CHANNEL="rms-shuffle")
        with self.assertRaisesRegex(ValueError, "channel_profile"):
            bad.KVCompressor(self.model, self.tok).decompress(obj)
        missing = dict(obj)
        del missing["channel_profile"]
        with self.assertRaisesRegex(ValueError, "channel_profile"):
            mod.KVCompressor(self.model, self.tok).decompress(missing)

    def test_bad_channel_contract_indices_and_counts_are_rejected(self):
        torch.manual_seed(32)
        x = torch.randn(2, 5, 128)
        flat = torch.cat([x[0, :3], x[1, :2]], 0)
        mod = load("v9_channel", KVH_CHANNEL="rms")
        order = mod.channel_order(x, "rms")
        d = mod.channel_quant_rows(flat, order, torch.tensor([0, 0, 0, 1, 1]))
        d["order"] = order.to(torch.int16)
        with self.assertRaisesRegex(ValueError, "counts"):
            mod.dequant_selected(d, 3, 5, torch.tensor([3, 1]), "cpu")
        duplicate = dict(d)
        duplicate["order"] = order.clone()
        duplicate["order"][0, [0, 1]] = duplicate["order"][0, [1, 0]]
        duplicate["order"][0, 1] = duplicate["order"][0, 0]
        with self.assertRaisesRegex(ValueError, "permutation"):
            mod.dequant_selected(duplicate, 3, 5, torch.tensor([3, 2]), "cpu")
    def test_profile_uses_top_16_rms_channels_and_shuffle_is_permutation(self):
        torch.manual_seed(30)
        x = torch.randn(2, 7, 128)
        got = load("v9_channel").channel_order(x, "rms")
        expected = x.pow(2).mean(1).argsort(-1, descending=True)
        self.assertTrue(torch.equal(got, expected))
        shuffled = load("v9_channel").channel_order(x, "rms-shuffle")
        self.assertEqual(tuple(shuffled.shape), (2, 128))
        self.assertTrue(torch.equal(shuffled.sort(-1).values, expected.new_tensor(list(range(128)))[None].expand_as(expected)))
        self.assertFalse(torch.equal(shuffled, expected))
        # Groups are explicitly the top 16 and remaining 112 positions, not arbitrary widths.
        self.assertEqual(int(load("v9_channel").channel_order(x, "rms").shape[1] - 16), 112)

    def test_group_roundtrip_preserves_flattened_selected_rows(self):
        torch.manual_seed(31)
        x = torch.randn(2, 5, 128)
        # Input rows are grouped by head, matching sel.nonzero(as_tuple=True) in compress().
        heads = torch.tensor([0, 0, 0, 1, 1])
        counts = torch.tensor([3, 2])
        flat = torch.cat([x[0, :3], x[1, :2]], 0)
        for mode in ("rms", "rms-shuffle"):
            mod = load("v9_channel", KVH_CHANNEL=mode)
            order = mod.channel_order(x, mode)
            d = mod.channel_quant_rows(flat, order, heads)
            d["order"] = order.to(torch.int16)
            out = mod.dequant_selected(d, 3, 5, counts, "cpu")
            self.assertEqual(out.shape, flat.shape)
            self.assertTrue(torch.isfinite(out).all())
            correlation = torch.corrcoef(torch.stack([flat.flatten(), out.flatten()]))[0, 1]
            self.assertGreater(float(correlation), 0.85, mode)

    def test_selection_counts_masks_and_v_are_unchanged_by_k_profile(self):
        base = self.compress(load("v6"))[1]
        reference = self.unload(load("v6"), base)
        for mode in ("off", "rms", "rms-shuffle"):
            mod = load("v9_channel", KVH_CHANNEL=mode)
            blob = self.compress(mod)[1]
            obj = torch.load(io.BytesIO(blob), weights_only=False)
            for value in tensors(obj):
                self.assertTrue(torch.isfinite(value.float()).all(), mode)
            out = self.unload(mod, blob)
            for (rk, rv, rm), (k, v, m) in zip(reference, out):
                self.assertTrue(torch.equal(rm, m), mode)
                self.assertEqual(int(rm.sum()), int(m.sum()), mode)
                self.assertTrue(torch.equal(rv, v), mode)
                self.assertTrue(torch.isfinite(k).all() and torch.isfinite(v).all(), mode)
        rms_k = self.unload(load("v9_channel", KVH_CHANNEL="rms"), self.compress(load("v9_channel", KVH_CHANNEL="rms"))[1])
        self.assertFalse(torch.equal(reference[0][0], rms_k[0][0]))

    def test_all_scopes_keep_the_total_but_allow_ragged_heads(self):
        for scope in ("head", "layer", "global"):
            for mode in ("rms", "rms-shuffle"):
                mod = load("v9_channel", KVH_SCOPE=scope, KVH_CHANNEL=mode)
                out = self.unload(mod, self.compress(mod)[1])
                n = self.kv[0][0].shape[2]
                total = round(sum(f for f, _ in mod.TIERS) * len(self.kv) * self.kv[0][0].shape[1] * n)
                self.assertEqual(sum(int(m.sum()) for k, v, m in out), total, (scope, mode))
                for k, v, mask in out:
                    self.assertLessEqual(k.shape[2], n, (scope, mode))
                    self.assertEqual(int(mask.sum()), int(mask[0].sum().item()), (scope, mode))

    def test_lzma_wrapped_sign_plane_roundtrip(self):
        # A repeated sign is the case where raw LZMA wins and its dictionary wrapper is exercised.
        for name in ("v6", "v9_channel"):
            mod = load(name, KVH_ENT="lzma", KVH_CHANNEL="off")
            q = torch.full((4096,), 4, dtype=torch.uint8)
            packed = mod.encode_codes(q, 3)
            self.assertIsInstance(packed[0], dict, name)
            unpacked = mod.decode_codes(packed, 3, q.numel(), "cpu")
            self.assertTrue(torch.equal(unpacked, q), name)

    def test_bad_channel_configurations_are_rejected(self):
        for env, word in (({"KVH_CHANNEL": "variance"}, "KVH_CHANNEL"),
                          ({"KVH_CHANNEL": "rms", "KVH_ENT": "lzma"}, "ENT=huff"),
                          ({"KVH_CHANNEL": "rms", "KVH_RMS8": 1}, "RMS8"),
                          ({"KVH_CHANNEL": "rms", "KVH_TIERS": "0.125:4/2"}, "K3/V2"),
                          ({"KVH_CHANNEL": "rms", "KVH_TIERS": "0.05:3/2,0.075:3/2"}, "one K3/V2")):
            with self.assertRaisesRegex(ValueError, word):
                load("v9_channel", **env)


if __name__ == "__main__":
    unittest.main()
