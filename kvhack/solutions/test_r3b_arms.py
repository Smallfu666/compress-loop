"""CPU unit tests for the r3b gate arms (test-first; run from kvhack/):

    cd kvhack && python solutions/test_r3b_arms.py

Synthetic data only; no model, no artifacts. Pins the gate's fidelity contract: the arm codec is
the real tcoder path in v10's own symbol order, steps are consumed at their serialized precision,
ragged/dropped cases decode like the parent, all three arms share one byte contract, and arm A's
decode is bit-exact against the unmodified v10.decompress on a v10-schema archive.
"""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import r3b_arms as g  # noqa: E402  (fails before implementation: test-first)

try:
    import v10
except ImportError:
    v10 = None

L, H, D = 3, 4, 16  # small synthetic geometry: ragged heads fit in one layer
NSINK, NTAIL, KEEP = 2, 5, 0.35
STEP_K, STEP_V, TAILSTEP = 1.6, 1.5, 0.5


def synth_assets(seed=0):
    gen = torch.Generator().manual_seed(seed)
    basis = torch.stack([torch.stack([torch.linalg.qr(torch.randn(H, D, D, generator=gen))[0]
                                      for _ in range(2)]) for _ in range(L)])
    var = torch.rand(L, 2, H, D, generator=gen) * 3 + 0.2
    return dict(basis=basis, var=var)


def synth_capture(seed=0, n=60, l=L, assets=None, ragged=None):
    gen = torch.Generator().manual_seed(seed)
    assets = assets or synth_assets(seed + 100)
    ragged = ragged or (0,) * H
    K_sel, V_dec, rows_l, head_l, counts_l, mask_l = [], [], [], [], [], []
    mu, s, sink_k, sink_v, sig = [], [], [], [], []
    nbody = n - NSINK
    for li in range(l):
        mask = torch.zeros(H, nbody, dtype=torch.bool)
        for h in range(H):
            take = max(int(KEEP * nbody) - ragged[h], 0)
            idx = torch.randperm(nbody, generator=gen)[:take].sort().values
            mask[h, idx] = True
        mask[:, -min(NTAIL, nbody):] = True  # forced tail, as the parent does
        head, rows = mask.nonzero(as_tuple=True)  # nonzero of [H, nbody]: (head, position)
        counts = mask.sum(1)
        R = int(counts.sum())
        K_sel.append((torch.randn(R, D, generator=gen) * 2).bfloat16())
        V_dec.append((torch.randn(R, D, generator=gen) * 2).bfloat16())
        rows_l.append(rows.int())
        head_l.append(head.short())
        counts_l.append(counts.long())
        mask_l.append(mask)
        mu.append(torch.stack([torch.randn(H, D, generator=gen), torch.randn(H, D, generator=gen)]).half())
        s.append(torch.stack([torch.rand(H, generator=gen) + 0.5,
                              torch.rand(H, generator=gen) + 0.5]).half())
        sk = torch.randn(NSINK * H, D, generator=gen)
        sv = torch.randn(NSINK * H, D, generator=gen)
        sink_k.append(g.sink_quant(sk @ g.hadamard(D)))
        sink_v.append(g.sink_quant(sv @ g.hadamard(D)))
        a = torch.randn(D, D, generator=gen)
        sig.append(torch.stack([(a @ a.T / (D * D)).float() for _ in range(H)]))
    return dict(schema=1, kind="r3b-capture", split="fit", index=0, heads=H, dim=D,
                n=n, nsink=NSINK, ntail=min(NTAIL, n - NSINK), keep=KEEP,
                step_k=STEP_K, step_v=STEP_V, tailstep=TAILSTEP,
                K_sel=K_sel, V_dec=V_dec, rows=rows_l, head=head_l, counts=counts_l,
                mask=torch.stack(mask_l), mu=torch.stack(mu), s=torch.stack(s),
                sink_k=sink_k, sink_v=sink_v, sigma_q=torch.stack(sig),
                ids=torch.randint(1000, 5000, (n + 128,), generator=gen),
                cont=128, source="synthetic", _assets=assets)


def rebuild_layer(cap, l):
    """Make layer l's row blocks consistent with its mask again (for hand-built edge cases)."""
    old_head = cap["head"][l]
    sel = old_head != 2  # drop head 2's rows from every block, keep the others' order
    cap["counts"][l] = cap["mask"][l].sum(1).long()
    cap["K_sel"][l] = cap["K_sel"][l][sel].clone()
    cap["V_dec"][l] = cap["V_dec"][l][sel].clone()
    cap["rows"][l] = cap["rows"][l][sel].int().clone()
    cap["head"][l] = old_head[sel].short().clone()


class TestGroupRule(unittest.TestCase):
    def test_group_index_matches_v10_for_scalar_steps(self):
        if v10 is None:
            self.skipTest("v10 not importable")
        gen = torch.Generator().manual_seed(1)
        var = torch.rand(H, D, generator=gen) * 100  # v10's _groups takes variances
        bare = object.__new__(v10.KVCompressor)
        cb, gb, ct, gt = v10.KVCompressor._groups(bare, var, 1.6, 0.8, 0)
        for h in range(H):
            coded, grp = g.group_index(var[h].clamp_min(1e-24).sqrt(), 1.6)  # ours takes spreads
            self.assertTrue(torch.equal(coded, cb[h]))
            self.assertTrue(torch.equal(grp, gb[h].long()))
            coded_t, grp_t = g.group_index(var[h].clamp_min(1e-24).sqrt(), 0.8)
            self.assertTrue(torch.equal(coded_t, ct[h]))
            self.assertTrue(torch.equal(grp_t, gt[h].long()))

    def test_group_index_accepts_per_column_steps(self):
        var = torch.ones(H, D) * 4
        st = torch.linspace(0.4, 40.0, D)
        coded, grp = g.group_index(var, st)
        self.assertTrue(bool(coded.any()) and bool((~coded).any()))


class TestArms(unittest.TestCase):
    def test_arm_steps_use_serialized_precision(self):
        cap = synth_capture()
        ast = g.arm_steps("A", cap, None)
        self.assertEqual(ast["kind"], "A")
        self.assertEqual(ast["header"].tolist(), [round(1.6e4), round(1.5e4), round(0.5e4)])
        # the working matrix is the header decoded in float32, exactly like v10's _read_steps
        self.assertEqual(float(ast["matrix"][0, 0, 0]), torch.tensor(1.6, dtype=torch.float32))
        self.assertEqual(float(ast["matrix_tail"][0, 0, 0]),
                         torch.tensor(1.6, dtype=torch.float32) * torch.tensor(0.5, dtype=torch.float32))
        hst = g.arm_steps("H", cap, torch.full((L, H), 1.23456789))
        self.assertEqual(hst["matrix"].dtype, torch.float32)
        self.assertEqual(float(hst["matrix"][0, 0, 0]), float(torch.tensor(1.23456789).half()))
        self.assertEqual(hst["h_steps"].dtype, torch.float16)

    def test_encode_decode_roundtrip_all_arms(self):
        cap = synth_capture(seed=2)
        arms = [g.arm_steps("A", cap, None),
                g.arm_steps("H", cap, torch.full((L, H), 1.1)),
                g.arm_steps("B", cap, torch.full((L, H, D), 0.9))]
        total_rows = sum(int(c.sum()) for c in cap["counts"]) + NSINK * H
        for st in arms:
            arch = g.encode_arm(cap, st, kinds=("k",))
            dec = g.decode_arm(arch, cap)
            self.assertEqual(len(dec["K"]), L)
            self.assertEqual(dec["K"][0].shape, (1, H, cap["n"], D))
            self.assertEqual(sum(int(v.sum()) for v in dec["valid"]),
                             sum(int(c.sum()) for c in cap["counts"]) + NSINK * H * L)
            again = g.decode_arm(arch, cap)
            for a, b in zip(dec["K"], again["K"]):
                self.assertTrue(torch.equal(a, b))  # deterministic
        # tampering with the serialized fp16 table breaks the decode: decode consumes the table
        bst = g.arm_steps("B", cap, torch.full((L, H, D), 0.9))
        arch = g.encode_arm(cap, bst, kinds=("k",))
        arch["b_steps"][0, 0, 0] = (arch["b_steps"][0, 0, 0].float() * 2).half()
        with self.assertRaises(ValueError):
            g.decode_arm(arch, cap, check=True)

    def test_dropped_columns_and_empty_head(self):
        cap = synth_capture(seed=3, ragged=(0, 40, 0, 0))
        cap["mask"][0][2] = False  # one head keeps nothing beyond its sinks on layer 0
        rebuild_layer(cap, 0)
        st = g.arm_steps("A", cap, None)
        arch = g.encode_arm(cap, st, kinds=("k",))
        dec = g.decode_arm(arch, cap)
        self.assertEqual(float(dec["K"][0][0, 2, cap["nsink"]:].abs().sum()), 0.0)  # zero-filled like the parent
        # steps far above every spread drop all columns: the decoded body collapses toward zero
        tiny = g.arm_steps("B", cap, torch.full((L, H, D), 1e3))
        arch2 = g.encode_arm(cap, tiny, kinds=("k",))
        dec2 = g.decode_arm(arch2, cap)
        self.assertLess(float(dec2["K"][0][0, 2, cap["nsink"]:].abs().sum()),
                        float(dec["K"][0][0, 2, cap["nsink"]:].abs().sum()) + 1e-12)

    def test_short_capture_uses_min_tail(self):
        cap = synth_capture(seed=4, n=NSINK + 3)
        self.assertEqual(cap["ntail"], 3)
        st = g.arm_steps("A", cap, None)
        arch = g.encode_arm(cap, st, kinds=("k",))
        g.decode_arm(arch, cap)  # must not raise

    def test_same_byte_contract_and_payload_accounting(self):
        cap = synth_capture(seed=5)
        archs = [g.encode_arm(cap, st, kinds=("k",)) for st in
                 (g.arm_steps("A", cap, None),
                  g.arm_steps("H", cap, torch.full((L, H), 1.2)),
                  g.arm_steps("B", cap, torch.full((L, H, D), 1.0)))]
        keys = [set(a.keys()) for a in archs]
        self.assertEqual(keys[0] | {"h_steps"}, keys[1])
        self.assertEqual(keys[0] | {"b_steps"}, keys[2])
        for a in archs:  # the real coder object with its tables is inside, counted in bytes
            for f in ("freq", "alpha", "used", "states", "words", "esc"):
                self.assertIn(f, a["rans"])
            self.assertGreater(a["bytes"], 0)
        with self.assertRaises(ValueError):  # H is not optional
            g.compare_arms({"A": archs[0], "B": archs[2]}, cap)

    def test_rebuild_v_places_rows_like_the_parent(self):
        cap = synth_capture(seed=8)
        V = g.rebuild_v(cap)
        self.assertEqual(len(V), L)
        self.assertEqual(V[0].shape, (1, H, cap["n"], D))
        for l in range(L):
            ns, d = cap["nsink"], cap["dim"]
            hm = g.hadamard(d)
            want_sink = (g.sink_dequant(cap["sink_v"][l], d, cap["mu"].device) @ hm.T) \
                .view(ns, H, d).permute(1, 0, 2)
            self.assertTrue(torch.equal(V[l][0, :, :ns], want_sink.bfloat16()))  # parent casts too
            off = 0
            for h in range(H):
                R = int(cap["counts"][l][h])
                if R:
                    self.assertTrue(torch.equal(V[l][0, h, ns:ns + R].float(),
                                                cap["V_dec"][l][off:off + R].float()))
                off += R
            # slots beyond the last kept row are zero, like the parent's decompress
            last = ns + int(cap["counts"][l].max())
            self.assertEqual(float(V[l][0, :, last:].abs().sum()), 0.0)

    def test_kill_payload_rule_and_fit(self):
        fits = [synth_capture(seed=10 + i) for i in range(2)]
        kills = [synth_capture(seed=20 + i) for i in range(2)]
        assets = synth_assets(7)
        fitted = g.fit_arm(fits, assets, "B",
                           grid=(0.125, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0))
        self.assertTrue(fitted["matched"], f"fit landed {fitted['payload_bytes']}/"
                                           f"{fitted['target_bytes']}")
        a_arch = g.encode_arm(kills[0], g.arm_steps("A", kills[0], None), kinds=("k",), assets=assets)
        h_arch = g.encode_arm(kills[0], g.arm_steps("H", kills[0], torch.full((L, H), 1.2)),
                              kinds=("k",), assets=assets)
        b_arch = g.encode_arm(kills[0], fitted["steps"], kinds=("k",), assets=assets)
        # tiny data makes bytes lumpy; the real gate's +-0.5% applies at 4k captures
        self.assertLessEqual(abs(b_arch["bytes"] / a_arch["bytes"] - 1.0), 0.05,
                             f"fit landed {b_arch['bytes'] / a_arch['bytes']:.4f}")
        rep = g.compare_arms({"A": a_arch, "H": h_arch, "B": b_arch}, kills[0])
        self.assertEqual(set(rep["payload_ratios"]), {"A", "H", "B"})

    def test_extract_parent_v_is_decompress_v_not_raw_and_checks_boundaries(self):
        if v10 is None:
            self.skipTest("v10 not importable")
        cap = synth_capture(seed=11)
        assets = cap.pop("_assets")
        raw_v = [v.clone() for v in cap["V_dec"]]  # the raw rows fed to the 2-kind encoder
        arch = g.encode_arm(cap, g.arm_steps("A", cap, None), kinds=("k", "v"), assets=assets)
        theirs = g.v10_decompress_equivalence(arch, cap, assets)
        counts = [c.clone() for c in cap["counts"]]
        got = g.extract_parent_v(theirs, counts, cap["nsink"])
        for l in range(L):
            # exactly the decompressed compacted rows, in the capture's head-major order
            want = torch.cat([theirs[l][1][0, h, cap["nsink"]:cap["nsink"] + int(counts[l][h])]
                              for h in range(H)], 0)
            self.assertTrue(torch.equal(got[l], want))
            # genuinely parent-decoded (quantized), i.e. NOT the raw cache rows
            self.assertFalse(torch.equal(got[l].float(), raw_v[l].float()))
        # boundary guard: a counts vector that disagrees with the validity mask is rejected
        bad = [c.clone() for c in counts]
        bad[0][0] = bad[0][0] + 1
        with self.assertRaises(ValueError):
            g.extract_parent_v(theirs, bad, cap["nsink"])

    def test_kl_per_position_identity_and_math(self):
        gen = torch.Generator().manual_seed(12)
        logits = torch.randn(128, 50, generator=gen)
        lp = torch.log_softmax(logits, -1)
        self.assertTrue(bool((g.kl_per_position(lp, lp) == 0).all()))  # identity: KL(p||p)=0
        lp2 = torch.log_softmax(torch.randn(128, 50, generator=gen), -1)
        a = g.kl_per_position(lp, lp2)
        b = g.kl_per_position(lp, lp2)
        self.assertTrue(torch.equal(a, b))  # deterministic, reusable across arms
        p = lp.softmax(-1)
        want = (p * (lp - lp2)).sum(-1)
        self.assertTrue(torch.allclose(a, want))


class TestV10Equivalence(unittest.TestCase):
    def test_arm_a_decode_is_bit_exact_v10_decompress(self):
        if v10 is None:
            self.skipTest("v10 not importable")
        cap = synth_capture(seed=7)
        assets = cap.pop("_assets")
        arch = g.encode_arm(cap, g.arm_steps("A", cap, None), kinds=("k", "v"), assets=assets)
        mine = g.decode_arm(arch, cap, assets=assets)
        theirs = g.v10_decompress_equivalence(arch, cap, assets)
        self.assertEqual(len(theirs), L)
        for l in range(L):
            self.assertTrue(torch.equal(mine["K"][l], theirs[l][0]))
            self.assertTrue(torch.equal(mine["V"][l], theirs[l][1]))
            self.assertTrue(torch.equal(mine["valid"][l], theirs[l][2]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
