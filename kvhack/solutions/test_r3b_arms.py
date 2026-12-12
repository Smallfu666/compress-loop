"""CPU unit tests for the r3b gate arms (test-first; run from kvhack/):

    cd kvhack && python solutions/test_r3b_arms.py

Synthetic data only; no model, no artifacts. Pins the gate's fidelity contract: the arm codec is
the real tcoder path in v10's own symbol order, steps are consumed at their serialized precision,
ragged/dropped cases decode like the parent, all three arms share one byte contract, and arm A's
decode is bit-exact against the unmodified v10.decompress on a v10-schema archive.
"""
import io
import math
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


def synth_capture(seed=0, n=60, l=L, ragged=(0, 1, 3), with_v=True):
    gen = torch.Generator().manual_seed(seed)
    basis, var = [], []
    K_sel, V_dec, rows_l, head_l, counts_l, mask_l = [], [], [], [], [], []
    mu, s, sink_k, sink_v, sig = [], [], [], [], []
    nbody = n - NSINK
    for li in range(l):
        # random orthonormal basis + fitted spreads per head
        q = torch.linalg.qr(torch.randn(H, D, D, generator=gen))[0]
        basis.append(q)
        var.append(torch.rand(H, D, generator=gen) * 4 + 0.05)
        mask = torch.zeros(H, nbody, dtype=torch.bool)
        for h in range(H):
            take = max(int(KEEP * nbody) - (ragged[h] if li else 0), 0) if h else max(int(KEEP * nbody), 1)
            idx = torch.randperm(nbody, generator=gen)[:take].sort().values
            mask[h, idx] = True
        mask[:, -min(NTAIL, nbody):] = True  # forced tail, as the parent does
        rows, head = mask.nonzero(as_tuple=True)
        order = torch.argsort(head * n + rows)  # head-major, ascending position within head
        rows, head = rows[order].clone(), head[order].clone()
        counts = mask.sum(1)
        R = int(counts.sum())
        # raw post-RoPE-ish rows: just random values at the selected positions
        K = torch.randn(R, D, generator=gen) * 2
        V = torch.randn(R, D, generator=gen) * 2 if with_v else K.clone()
        K_sel.append(K.bfloat16())
        V_dec.append(V.bfloat16())
        rows_l.append(rows.int())
        head_l.append(head.short())
        counts_l.append(counts.long())
        mask_l.append(mask)
        mu.append(torch.randn(H, D, generator=gen).half())
        s.append((torch.rand(H, generator=gen) + 0.5).half())
        sk = torch.randn(NSINK * H * D, generator=gen)
        sv = torch.randn(NSINK * H * D, generator=gen) if with_v else sk.clone()
        sink_k.append(g.sink_quant(sk.reshape(-1, D) @ g.hadamard(D)))
        sink_v.append(g.sink_quant(sv.reshape(-1, D) @ g.hadamard(D)))
        a = torch.randn(D, D, generator=gen)
        sig.append((a @ a.T / (D * D)).float())
    return dict(schema=1, kind="r3b-capture", split="fit", index=0,
                n=n, nsink=NSINK, ntail=min(NTAIL, n - NSINK), keep=KEEP,
                step_k=STEP_K, step_v=STEP_V, tailstep=TAILSTEP,
                K_sel=K_sel, V_dec=V_dec, rows=rows_l, head=head_l, counts=counts_l,
                mask=torch.stack(mask_l), mu=torch.stack(mu), s=torch.stack(s),
                sink_k=sink_k, sink_v=sink_v, sigma_q=torch.stack(sig),
                ids=torch.randint(1000, 5000, (n + 128,), generator=gen),
                cont=128, source="synthetic")


class TestGroupRule(unittest.TestCase):
    def test_group_index_matches_v10_for_scalar_steps(self):
        if v10 is None:
            self.skipTest("v10 not importable")
        gen = torch.Generator().manual_seed(1)
        var = torch.rand(H, D, generator=gen) * 100
        bare = object.__new__(v10.KVCompressor)
        cb, gb, ct, gt = v10.KVCompressor._groups(bare, var, 1.6, 0.8, 0)
        coded, grp = g.group_index(var, 1.6)
        self.assertTrue(torch.equal(coded, cb))
        self.assertTrue(torch.equal(grp, gb.long()))
        coded_t, grp_t = g.group_index(var, 0.8)
        self.assertTrue(torch.equal(coded_t, ct))
        self.assertTrue(torch.equal(grp_t, gt.long()))

    def test_group_index_accepts_per_column_steps(self):
        var = torch.ones(H, D) * 4
        st = torch.linspace(0.4, 4.0, D)
        coded, grp = g.group_index(var, st)
        self.assertTrue(bool(coded.any()) and bool((~coded).any()))


class TestArms(unittest.TestCase):
    def _assets(self, cap):
        return dict(basis=torch.stack([b for b in [torch.eye(D).expand(H, D, D)] * L]),
                    var=torch.ones(L, H, D))

    def test_arm_steps_use_serialized_precision(self):
        cap = synth_capture()
        ast = g.arm_steps("A", cap, None)
        # A decodes its int64 header exactly like v10: round(x*1e4)/1e4, tail = k*tail/1e8
        self.assertEqual(ast["kind"], "A")
        self.assertAlmostEqual(float(ast["matrix"][0, 0, 0]), round(1.6e4) / 1e4, places=12)
        hst = g.arm_steps("H", cap, torch.full((L, H), 1.23456789))
        self.assertEqual(hst["matrix"].dtype, torch.float32)
        self.assertEqual(float(hst["matrix"][0, 0, 0]), float(torch.tensor(1.23456789).half()))

    def test_encode_decode_roundtrip_all_arms(self):
        cap = synth_capture(seed=2)
        asts = g.arm_steps("A", cap, None)
        hst = g.arm_steps("H", cap, torch.full((L, H), 1.1))
        bst = g.arm_steps("B", cap, torch.full((L, H, D), 0.9))
        for st in (asts, hst, bst):
            arch = g.encode_arm(cap, st, kinds=("k",))
            dec = g.decode_arm(arch, cap)
            self.assertEqual(dec["K"].shape[1], cap["n"])
            self.assertEqual(int(dec["valid"].sum()), int(sum(int(c.sum()) for c in cap["counts"])) + NSINK * H)
            again = g.decode_arm(arch, cap)
            self.assertTrue(torch.equal(dec["K"], again["K"]))  # deterministic
        # fp16 tampering breaks B's decode: decode must consume the serialized table, not a surrogate
        bst2 = g.arm_steps("B", cap, torch.full((L, H, D), 0.9))
        arch = g.encode_arm(cap, bst2, kinds=("k",))
        arch["b_steps"][0, 0, 0] = arch["b_steps"][0, 0, 0] * 2
        with self.assertRaises(ValueError):
            g.decode_arm(arch, cap, check=True)

    def test_dropped_columns_and_ragged_heads(self):
        # head 1 keeps only the forced tail; head 2 keeps nothing beyond sinks on layer 0
        cap = synth_capture(seed=3, ragged=(0, 40, 60))
        cap["counts"][0][2] = 0
        keep = cap["head"][0] != 2
        cap["K_sel"][0] = cap["K_sel"][0][keep].clone()
        cap["rows"][0] = cap["rows"][0][keep].clone()
        cap["head"][0] = cap["head"][0][keep].clone()
        st = g.arm_steps("A", cap, None)
        arch = g.encode_arm(cap, st, kinds=("k",))
        dec = g.decode_arm(arch, cap)
        self.assertEqual(dec["K"][0, 2].abs().sum().item(), 0.0)  # zero-filled like the parent
        # a column far below the drop threshold decodes to zero
        tiny = g.arm_steps("B", cap, torch.full((L, H, D), 1e3))
        arch2 = g.encode_arm(cap, tiny, kinds=("k",))
        dec2 = g.decode_arm(arch2, cap)
        self.assertLess(float(dec2["K"].abs().sum()), float(dec["K"].abs().sum()))

    def test_short_capture_uses_min_tail(self):
        cap = synth_capture(seed=4, n=NSINK + 3)
        self.assertEqual(cap["ntail"], 3)
        st = g.arm_steps("A", cap, None)
        arch = g.encode_arm(cap, st, kinds=("k",))
        g.decode_arm(arch, cap)  # must not raise

    def test_same_byte_contract_and_payload_accounting(self):
        cap = synth_capture(seed=5)
        asts = g.arm_steps("A", cap, None)
        hst = g.arm_steps("H", cap, torch.full((L, H), 1.2))
        bst = g.arm_steps("B", cap, torch.full((L, H, D), 1.0))
        archs = [g.encode_arm(cap, st, kinds=("k",)) for st in (asts, hst, bst)]
        keys = [set(a.keys()) for a in archs]
        self.assertEqual(keys[0] | {"h_steps"}, keys[1])
        self.assertEqual(keys[0] | {"b_steps"}, keys[2])
        for a in archs:  # the real coder object with its tables is inside, counted in bytes
            for f in ("freq", "alpha", "used", "states", "words", "esc"):
                self.assertIn(f, a["rans"])
            self.assertGreater(a["bytes"], 0)
        # comparison helper refuses to run without all three arms
        with self.assertRaises(ValueError):
            g.compare_arms({"A": archs[0], "B": archs[2]}, cap)

    def test_kill_payload_rule_and_fit(self):
        fits = [synth_capture(seed=10 + i) for i in range(2)]
        kills = [synth_capture(seed=20 + i) for i in range(2)]
        assets = dict(basis=torch.stack([torch.linalg.qr(torch.randn(H, D, D))[0]] * L),
                      var=torch.rand(L, H, D) * 3 + 0.2)
        for c in fits + kills:
            c.setdefault("_assets", assets)
        fitted = g.fit_arm(fits, assets, "B", grid=(0.25, 0.5, 1.0, 2.0, 4.0))
        a_arch = g.encode_arm(kills[0], g.arm_steps("A", kills[0], None), kinds=("k",))
        b_arch = g.encode_arm(kills[0], fitted, kinds=("k",))
        ratio = b_arch["bytes"] / a_arch["bytes"]
        self.assertLessEqual(abs(ratio - 1.0), 0.035, f"fit landed {ratio:.4f}")  # ±0.5% rule, test margin
        rep = g.compare_arms({"A": a_arch, "H": g.encode_arm(kills[0], g.arm_steps("H", kills[0], torch.full((L, H), 1.2)), kinds=("k",)),
                              "B": b_arch}, kills[0])
        self.assertIn("payload_ratios", rep)
        self.assertEqual(set(rep["payload_ratios"]), {"A", "H", "B"})


class TestV10Equivalence(unittest.TestCase):
    def test_arm_a_decode_is_bit_exact_v10_decompress(self):
        if v10 is None:
            self.skipTest("v10 not importable")
        cap = synth_capture(seed=7)
        basis = torch.stack([torch.linalg.qr(torch.randn(H, D, D))[0] for _ in range(L)])
        var = torch.rand(L, H, D) * 3 + 0.2
        assets = dict(basis=basis, var=var)
        arch = g.encode_arm(cap, g.arm_steps("A", cap, None), kinds=("k", "v"), assets=assets)
        mine = g.decode_arm(arch, cap, assets=assets)
        theirs = g.v10_decompress_equivalence(arch, cap, assets)
        self.assertTrue(torch.equal(mine["K"], theirs[0]))
        self.assertTrue(torch.equal(mine["V"], theirs[1]))
        self.assertTrue(torch.equal(mine["valid"], theirs[2]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
