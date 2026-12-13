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


def write_synthetic_assets(path, layers=L, heads=H, dim=D, hidden=16, seed=0):
    """A minimal VALID parent assets.pt (v10.load_assets contract) for model-free tests."""
    gen = torch.Generator().manual_seed(seed)
    l, h, d = layers, heads, dim
    a = dict(
        w=torch.randn(l, h, hidden, generator=gen).float(), b=torch.randn(l, h, generator=gen).float(),
        unit="head", mult=None, pred=None,
        q=torch.randint(-127, 127, (l, 2, h, d, d), generator=gen, dtype=torch.int8),
        scale=torch.rand(l, 2, h, d, generator=gen).float() + 0.5,
        var=torch.rand(l, 2, h, d, generator=gen).float() + 0.5)
    torch.save(a, path)
    return a


def synth_capture(seed=0, n=60, l=L, assets=None, ragged=None):
    gen = torch.Generator().manual_seed(seed)
    assets = assets or synth_assets(seed + 100)
    ragged = ragged or (0,) * H
    X_sel, X_sel_v, K_raw_diag, V_dec, rows_l, head_l, counts_l, mask_l = [], [], [], [], [], [], [], []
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
        # synthetic raw caches; the parent-encoder normalization is v10's own float32 formula
        rawK = torch.randn(n, H, D, generator=gen) * 2
        rawV = torch.randn(n, H, D, generator=gen) * 2
        muk, sk = rawK[NSINK:].mean(0), (rawK[NSINK:] - rawK[NSINK:].mean(0)).pow(2).mean((0, 2)).sqrt().clamp_min(1e-6)
        xk = (rawK[NSINK:] - muk) / sk[None, :, None]
        muv, sv = rawV[NSINK:].mean(0), (rawV[NSINK:] - rawV[NSINK:].mean(0)).pow(2).mean((0, 2)).sqrt().clamp_min(1e-6)
        xv = (rawV[NSINK:] - muv) / sv[None, :, None]
        X_sel.append(xk[rows, head].contiguous())
        X_sel_v.append(xv[rows, head].contiguous())
        K_raw_diag.append(rawK[NSINK:][rows, head].bfloat16())
        V_dec.append((torch.randn(R, D, generator=gen) * 2).bfloat16())
        rows_l.append(rows.int())
        head_l.append(head.short())
        counts_l.append(counts.long())
        mask_l.append(mask)
        mu.append(torch.stack([muk.half(), muv.half()]))
        s.append(torch.stack([sk.half(), sv.half()]))
        skq = torch.randn(NSINK * H, D, generator=gen)
        svq = torch.randn(NSINK * H, D, generator=gen)
        sink_k.append(g.sink_quant(skq @ g.hadamard(D)))
        sink_v.append(g.sink_quant(svq @ g.hadamard(D)))
        a = torch.randn(D, D, generator=gen)
        sig.append(torch.stack([(a @ a.T / (D * D)).float() for _ in range(H)]))
    return dict(schema=2, kind="r3b-capture", split="fit", index=0, heads=H, dim=D,
                n=n, nsink=NSINK, ntail=min(NTAIL, n - NSINK), keep=KEEP,
                step_k=STEP_K, step_v=STEP_V, tailstep=TAILSTEP,
                X_sel=X_sel, X_sel_v=X_sel_v, K_raw_diag=K_raw_diag, V_dec=V_dec,
                rows=rows_l, head=head_l, counts=counts_l,
                mask=torch.stack(mask_l), mu=torch.stack(mu), s=torch.stack(s),
                sink_k=sink_k, sink_v=sink_v, sigma_q=torch.stack(sig),
                ids=torch.randint(1000, 5000, (n + 128,), generator=gen),
                cont=128, source="synthetic", _assets=assets)


def rebuild_layer(cap, l):
    """Make layer l's row blocks consistent with its mask again (for hand-built edge cases)."""
    old_head = cap["head"][l]
    sel = old_head != 2  # drop head 2's rows from every block, keep the others' order
    cap["counts"][l] = cap["mask"][l].sum(1).long()
    for key in ("X_sel", "X_sel_v", "K_raw_diag", "V_dec"):
        cap[key][l] = cap[key][l][sel].clone()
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

    def test_parent_mask_migrates_before_nonzero(self):
        import os as _os
        import tempfile
        from unittest.mock import patch

        class Guard(torch.Tensor):
            migrated = [False]

            def cpu(self):
                self.__class__.migrated[0] = True
                return self.as_subclass(torch.Tensor)

            def nonzero(self, *args, **kwargs):
                assert self.__class__.migrated[0], "mask-derived indexing happened before .cpu()"
                return self.as_subclass(torch.Tensor).nonzero(*args, **kwargs)

        l, h, d, n = L, H, D, 256
        generator = torch.Generator().manual_seed(26)
        kv = [(torch.randn(1, h, n, d, generator=generator),
               torch.randn(1, h, n, d, generator=generator)) for _ in range(l)]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "parent.pt"
            write_synthetic_assets(path, layers=l, heads=h, dim=d, hidden=16, seed=5)
            previous = dict(_os.environ)
            try:
                _os.environ.update(dict(KVH_ASSETS=str(path), KVH_SCORE="kvzap", KVH_KEEP="0.2",
                                        KVH_STEP_K="1.6", KVH_STEP_V="1.5", KVH_TAILSTEP="0.5",
                                        KVH_RND="0.5", KVH_PRED="0"))
                comp = v10.KVCompressor(None, None)
                comp.seen = {li: torch.rand(h, n, generator=generator) for li in range(l)}
                archive = comp.compress(kv, [], {"input_ids": None, "context_length": n,
                                                "query_window": 1})
                parent = comp.decompress(archive)
            finally:
                _os.environ.clear(); _os.environ.update(previous)

        nsink, nbody = archive["nsink"], n - archive["nsink"]
        bound_mask = v10._decode_mask2(archive["mask"], l * h, nbody, archive["ntail"]).view(l, h, nbody)
        guard = None
        real_decode = v10._decode_mask2

        def observe(packed, rows_arg, nbody_arg, ntail_arg):
            nonlocal guard
            decoded = real_decode(packed, rows_arg, nbody_arg, ntail_arg).view(l, h, nbody_arg)
            guard = Guard(decoded)
            return guard

        with patch.object(v10, "_decode_mask2", new=observe):
            captured = g.freeze_capture_from_parent(
                kv, archive, parent, torch.zeros(l, h, d, d),
                list(range(n + 128)), "0" * 64, 0, "fit")
        assert guard.__class__.migrated[0]
        normalized_mask = v10._decode_mask2(archive["mask"], l * h, nbody, archive["ntail"]).view(l, h, nbody).cpu()
        self.assertTrue(torch.equal(captured["mask"], normalized_mask))
        self.assertEqual(captured["mask"].dtype, torch.bool)
        reconstructed_v = g.rebuild_v(captured)
        for layer in range(l):
            expected_counts = normalized_mask[layer].sum(1).long()
            expected_head, expected_rows = normalized_mask[layer].nonzero(as_tuple=True)
            self.assertTrue(torch.equal(captured["counts"][layer], expected_counts))
            self.assertTrue(torch.equal(captured["head"][layer], expected_head.short()))
            self.assertTrue(torch.equal(captured["rows"][layer], expected_rows.int()))
            expected_v = g.extract_parent_v([parent[layer]], [expected_counts], nsink)[0]
            self.assertTrue(torch.equal(captured["V_dec"][layer], expected_v))
            self.assertTrue(torch.equal(reconstructed_v[layer], parent[layer][1]))

    def test_extract_parent_v_aligns_count_device(self):
        from unittest.mock import patch
        cap = synth_capture(seed=55)
        canvas = synth_assets(7)
        arch = g.encode_arm(cap, g.arm_steps("A", cap, None), kinds=("k", "v"), assets=canvas)
        decoded = g.v10_decompress_equivalence(arch, cap, assets=canvas)
        seen = []
        original_to = torch.Tensor.to

        def capture(self, *args, **kwargs):
            if args and isinstance(args[0], torch.device):
                seen.append(args[0])
            return original_to(self, *args, **kwargs)

        with patch.object(torch.Tensor, "to", new=capture):
            g.extract_parent_v(decoded, cap["counts"], cap["nsink"])
        self.assertIn(torch.device("cpu"), seen)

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


class TestBufferDevice(unittest.TestCase):
    def test_allocates_masks_groups_and_steps_on_capture_device(self):
        cap = synth_capture(seed=90)
        cap["X_sel"] = [x.to("meta") for x in cap["X_sel"]]
        cap["mu"] = cap["mu"].to("meta")
        assets = dict(basis=torch.eye(D).expand(L, 2, H, D, D).to("meta"),
                      var=torch.ones(L, H, D).to("meta"))
        steps = g.arm_steps("B", cap, torch.full((L, H, D), 0.9))
        blocks = g._layer_stream(cap, assets, 0, 0, steps, want="decode")
        self.assertTrue(blocks)
        for block in blocks:
            for key in ("cmask", "grp", "step_mat", "pos"):
                self.assertEqual(block[key].device, cap["mu"].device, key)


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


class TestParentEndToEnd(unittest.TestCase):
    """The encoder-fidelity regression: genuine v10 compress on a model-free parent instance,
    then arm A through the captured schema, compared bit-exactly to the real decompress."""

    def test_arm_a_reproduces_real_parent_compress_decompress(self):
        if v10 is None:
            self.skipTest("v10 not importable")
        import os as _os
        import tempfile
        gen = torch.Generator().manual_seed(21)
        l, h, d, n = L, H, D, 60
        # synthetic raw caches: exactly the tensors a prefill would hand compress()
        kv = [(torch.randn(1, h, n, d, generator=gen), torch.randn(1, h, n, d, generator=gen))
              for _ in range(l)]
        with tempfile.TemporaryDirectory() as td:
            assets_path = Path(td) / "assets.pt"
            write_synthetic_assets(assets_path, layers=l, heads=h, dim=d, hidden=16, seed=5)
            old = dict(_os.environ)
            try:
                _os.environ.update(dict(KVH_ASSETS=str(assets_path), KVH_SCORE="kvzap",
                                        KVH_KEEP="0.2", KVH_STEP_K="1.6", KVH_STEP_V="1.5",
                                        KVH_TAILSTEP="0.5", KVH_RND="0.5", KVH_PRED="0"))
                comp = v10.KVCompressor(None, None)  # the REAL parent constructor, env-driven
                comp.seen = {li: torch.rand(h, n, generator=gen) for li in range(l)}  # kvzap scores
                obj = comp.compress(kv, [], {"input_ids": None, "context_length": n,
                                             "query_window": 1})
                real = comp.decompress(obj)
            finally:
                _os.environ.clear()
                _os.environ.update(old)
            self.assertEqual(len(real), l)
            gate_assets = dict(basis=comp._B, var=comp._V)  # the tensors the parent itself used
            sig = torch.zeros(l, h, d, d)
            ids = torch.randint(1000, 5000, (n + 128,), generator=gen).tolist()
            cap = g.freeze_capture_from_parent(kv, obj, real, sig, ids, "0" * 64, 4, "kill")
            g.validate_capture(cap)  # schema 2: X fields float32, mu/s fp16 archival
            arch = g.encode_arm(cap, g.arm_steps("A", cap, None), kinds=("k",),
                                assets=gate_assets)
            dec = g.decode_arm(arch, cap, assets=gate_assets, check=True)
            vd = g.extract_parent_v(real, [c.clone() for c in cap["counts"]], cap["nsink"])
            rebuilt_v = g.rebuild_v(cap)
            for li in range(l):
                # the captured-schema arm A reproduces the real parent's decoded cache exactly
                self.assertTrue(torch.equal(dec["K"][li], real[li][0]), f"layer {li} K differs")
                self.assertTrue(torch.equal(dec["valid"][li], real[li][2]),
                                f"layer {li} validity differs")
                self.assertTrue(torch.equal(rebuilt_v[li], real[li][1]),
                                f"layer {li} rebuilt V differs from the genuine parent decode")
                # the frozen V is the parent-decoded V, and it is not the raw cache V
                self.assertTrue(torch.equal(vd[li].float(), cap["V_dec"][li].float()))
                head_h, rows_h = cap["mask"][li].nonzero(as_tuple=True)  # (head, position)
                pos = (cap["nsink"] + rows_h).long()
                self.assertFalse(torch.equal(
                    cap["V_dec"][li].float(), kv[li][1][0][head_h.long(), pos.long()].float()))
            # the diagnostic field keeps the raw (RoPE-removed) rows, never used by the encoder
            src = Path(g.__file__).read_text()
            self.assertNotIn('capture["K_raw_diag"]', src.replace("K_raw_diag, diagnostics only", ""))


if __name__ == "__main__":
    unittest.main(verbosity=2)
