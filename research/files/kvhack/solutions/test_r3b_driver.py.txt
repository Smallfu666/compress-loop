"""CPU regression tests for the r3b gate driver's pre-GPU source contract (run from kvhack/):

    cd kvhack && python solutions/test_r3b_driver.py

Every test here pins a controller-review defect: the DATA_SHA transcription, the module-scope
os binding, the --assets -> KVH_ASSETS binding the compressor actually reads, the load-boundary
sha256/ids validation, the FIT payload failure state, and the kill-stage structural rules
(stop at the first payload violation; one reference pass per segment reused by all arms).
Synthetic data only; no model, no GPU, no benchmark.
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import r3b_arms as arms  # noqa: E402
import r3b_gate_driver as drv  # noqa: E402
from test_r3b_arms import synth_capture, synth_assets, L, H, D  # noqa: E402

try:
    import v10
except ImportError:
    v10 = None

# The r1c manifest's input.data_file_sha256 (controller job 1018362 output.json), copied
# byte-for-byte independently of the driver's literal: a transcription guard in both places.
R1C_DATA_SHA = "74da360f23826045b3e6ac6375411fdb15f003030aa74f2596ed08b857cb9212"


class TestPins(unittest.TestCase):
    def test_data_sha_matches_r1c_manifest(self):
        self.assertEqual(drv.DATA_SHA, R1C_DATA_SHA)
        self.assertEqual(len(drv.DATA_SHA), 64)
        self.assertRegex(drv.DATA_SHA, r"^[0-9a-f]{64}$")
        # the prereg's pinned literal must agree too
        prereg = (Path(__file__).resolve().parent.parent / "notes" / "r3b_gate_prereg.md")
        self.assertIn(R1C_DATA_SHA, prereg.read_text())

    def test_os_is_bound_at_module_scope(self):
        # stage_capture uses os.environ before any import of os inside a function
        self.assertIs(drv.os, os)

    def test_reference_is_computed_once_per_segment(self):
        # structural: stage_kill assigns reference_logps exactly once, outside the arm loop;
        # compressed_kl takes the precomputed lp_ref, so the reference cannot be rerun per arm
        src = Path(drv.__file__).read_text()
        self.assertEqual(src.count("= reference_logps("), 1)
        import inspect
        sig = inspect.signature(drv.compressed_kl)
        self.assertIn("lp_ref", sig.parameters)  # the reference is an input, never recomputed

    def test_kill_stops_at_first_payload_violation(self):
        src = Path(drv.__file__).read_text()
        self.assertIn("stopped = entry[\"index\"]", src)  # recorded, then
        self.assertIn("break", src)  # the violation branch stops the kill loop
        # the pure rule the loop applies
        self.assertTrue(drv.payload_within({"A": 1.0, "H": 1.004, "B": 0.999}))
        self.assertFalse(drv.payload_within({"A": 1.0, "H": 1.0, "B": 0.90}))


class TestAssetsBinding(unittest.TestCase):
    def _synthetic_assets(self, path):
        l, h, d = 2, 2, 8
        a = dict(
            w=torch.randn(l, h, 16).float(), b=torch.randn(l, h).float(),
            unit="head", mult=None, pred=None,
            q=torch.randint(-127, 127, (l, 2, h, d, d), dtype=torch.int8),
            scale=torch.rand(l, 2, h, d).float() + 0.5,
            var=torch.rand(l, 2, h, d).float() + 0.5)
        torch.save(a, path)
        return a

    def test_bind_assets_env_sets_kvhatassets_and_rejects_mismatches(self):
        old = os.environ.get("KVH_ASSETS")
        try:
            with tempfile.TemporaryDirectory() as td:
                path = Path(td) / "assets.pt"
                self._synthetic_assets(path)
                ident = drv.bind_assets_env(str(path))
                self.assertEqual(os.environ["KVH_ASSETS"], str(path.resolve()))
                self.assertEqual(ident["sha256"], drv.file_sha256(str(path)))
                self.assertGreater(ident["bytes"], 0)
                with self.assertRaises(SystemExit):  # hash mismatch refused
                    drv.bind_assets_env(str(path), want_sha="0" * 64)
                with self.assertRaises(SystemExit):  # missing file refused
                    drv.bind_assets_env(str(Path(td) / "nope.pt"))
                with self.assertRaises(SystemExit):  # empty --assets refused
                    drv.bind_assets_env("")
        finally:
            if old is None:
                os.environ.pop("KVH_ASSETS", None)
            else:
                os.environ["KVH_ASSETS"] = old

    def test_compressor_actually_receives_the_bound_assets(self):
        if v10 is None:
            self.skipTest("v10 not importable")
        old = os.environ.get("KVH_ASSETS")
        try:
            with tempfile.TemporaryDirectory() as td:
                path = Path(td) / "assets.pt"
                a = self._synthetic_assets(path)
                drv.bind_assets_env(str(path))
                comp = v10.KVCompressor(None, None)  # the real constructor, env-driven
                # the loaded assets are OUR file's tensors, not any default assets.pt
                self.assertTrue(torch.equal(comp.var, a["var"]))
                self.assertTrue(torch.equal(comp.q, a["q"]))
                self.assertEqual(comp.unit, "head")
        finally:
            if old is None:
                os.environ.pop("KVH_ASSETS", None)
            else:
                os.environ["KVH_ASSETS"] = old


class TestLoadBoundaries(unittest.TestCase):
    def _entry_and_cap(self, td, seed=30, split="kill", index=4):
        cap = synth_capture(seed=seed)
        cap["split"], cap["index"] = split, index
        path = Path(td) / f"capture-{index:02d}.pt"
        torch.save(cap, path)
        entry = dict(index=index, split=split, path=str(path),
                     sha256=drv.file_sha256(str(path)),
                     ids_sha256=drv.ids_digest(cap["ids"].tolist()), tokens=cap["n"] + cap["cont"])
        return entry, cap

    def test_load_capture_verified_accepts_and_rejects(self):
        with tempfile.TemporaryDirectory() as td:
            entry, cap = self._entry_and_cap(td)
            got = drv.load_capture_verified(entry, "kill")
            self.assertEqual(got["index"], entry["index"])
            with self.assertRaises(SystemExit):  # tampered file hash
                bad = dict(entry, sha256="0" * 64)
                drv.load_capture_verified(bad, "kill")
            with self.assertRaises(SystemExit):  # wrong split requested
                drv.load_capture_verified(entry, "fit")
            with self.assertRaises(SystemExit):  # incomplete manifest entry
                drv.load_capture_verified({k: v for k, v in entry.items() if k != "sha256"},
                                          "kill")
            with self.assertRaises(SystemExit):  # ids do not reproduce the recorded digest
                cap2 = synth_capture(seed=31)
                cap2["split"], cap2["index"] = "kill", entry["index"]
                torch.save(cap2, entry["path"])
                drv.load_capture_verified(dict(entry), "kill")

    def test_fit_arm_reports_no_match_explicitly(self):
        fits = [synth_capture(seed=40 + i) for i in range(2)]
        assets = synth_assets(7)
        # a single absurd grid point can never match A's bytes within +-0.5%
        res = arms.fit_arm(fits, assets, "B", grid=(12345.0,))
        self.assertFalse(res["matched"])
        self.assertIn("steps", res)  # evidence is preserved, but never a silent pass
        self.assertGreater(res["payload_bytes"], 0)
        self.assertGreater(res["target_bytes"], 0)


class TestRuntimeOrder(unittest.TestCase):
    """The registration/order contract: protocol env -> harness import (registers kvh) ->
    from_pretrained(attn_implementation='kvh'); bind_assets_env before anything else."""

    def test_harness_imports_before_the_model_is_constructed(self):
        import ast
        import inspect
        src = inspect.getsource(drv.load_model_and_harness)
        tree = ast.parse(src)
        imports = [node.lineno for node in ast.walk(tree)
                   if isinstance(node, ast.Import)
                   and any(alias.name == 'harness' for alias in node.names)]
        calls = [node.lineno for node in ast.walk(tree)
                 if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Attribute)
                 and node.func.attr == 'from_pretrained']
        self.assertTrue(imports and calls)
        pin = src.index("os.environ.update(PROTOCOL_ENV)")
        harness_at = src.index("import harness")
        self.assertLess(pin, harness_at, "the protocol env must be pinned before harness import")
        self.assertLess(min(imports), min(calls),
                        "harness.py registers kvh and must run before the model-construction call; "
                        "matching its mention in a docstring is not enough")
        self.assertIn('"kvh" if need_harness', src)

    def test_bind_assets_precedes_model_and_compressor_in_capture(self):
        import inspect
        src = inspect.getsource(drv.stage_capture)
        bind = src.index("bind_assets_env(")
        model = src.index("load_model_and_harness(")
        comp = src.index("v10.KVCompressor(")
        self.assertLess(bind, model, "--assets must be bound before the model loads")
        self.assertLess(bind, comp, "--assets must be bound before the parent constructor")

    def test_harness_actually_registers_kvh_when_importable(self):
        try:
            import transformers  # noqa: F401
            import pyarrow  # noqa: F401  harness imports both at module scope
        except Exception:
            self.skipTest("harness dependencies (transformers/pyarrow) not installed here; "
                          "the real registration check runs on the controller's H200 job")
        import os as _os
        old = dict(_os.environ)
        try:
            _os.environ.update(drv.PROTOCOL_ENV)
            sys.path.insert(0, str(Path(drv.SOL).parent))
            import harness  # registers kvh with AttentionInterface at import time
            from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
            self.assertIn("kvh", ALL_ATTENTION_FUNCTIONS.valid_keys())
            self.assertIs(ALL_ATTENTION_FUNCTIONS.get("kvh"), harness.kvh_attention)
            self.assertEqual(_os.environ.get("KVH_MASKMODE"), "normal")
        finally:
            _os.environ.clear()
            _os.environ.update(old)


class TestReplayScoring(unittest.TestCase):
    def test_replay_inputs_positions_and_targets(self):
        from types import SimpleNamespace

        class RecordingModel:
            def __init__(self):
                self.calls = []

            def parameters(self):
                return iter((torch.zeros(1),))

            def __call__(self, input_ids, past_key_values, use_cache, **kwargs):
                assert "position_ids" in kwargs
                self.calls.append((int(input_ids.item()), int(kwargs["position_ids"].item())))
                return SimpleNamespace(logits=torch.ones(1, 1, 4))

        model, audit = RecordingModel(), []
        ids = list(range(drv.CTX + drv.CONT))
        lps = drv.run_scoring(model, SimpleNamespace(ST={}), object(), {}, ids, audit=audit)
        self.assertEqual(lps.shape, (drv.CONT, 4))
        self.assertEqual(model.calls, list(zip(
            [drv.CTX - 1] + list(range(drv.CTX, drv.CTX + drv.CONT - 1)),
            range(drv.CTX, drv.CTX + drv.CONT))))
        self.assertEqual([row["target_id"] for row in audit],
                         list(range(drv.CTX, drv.CTX + drv.CONT)))
        self.assertNotEqual(model.calls[-1][0], ids[drv.CTX + drv.CONT - 1])
        self.assertTrue(torch.allclose(lps.exp().sum(-1), torch.ones(drv.CONT), atol=1e-6))


class TestPrefixOnlySmoke(unittest.TestCase):
    def test_registration_uses_supplied_harness_and_callable(self):
        from types import ModuleType, SimpleNamespace
        from unittest.mock import patch
        import r3b_prefix_smoke as checking
        marker = lambda *args, **kwargs: None
        registry = SimpleNamespace(valid_keys=lambda: ["kvh"], get=lambda key: marker)
        root = ModuleType("transformers")
        modeling = ModuleType("transformers.modeling_utils")
        modeling.ALL_ATTENTION_FUNCTIONS = registry
        root.modeling_utils = modeling
        fake_harness = SimpleNamespace(kvh_attention=marker)
        with patch.dict(sys.modules, {"transformers.modeling_utils": modeling,
                                      "transformers": root}):
            checking.assert_real_kvh_registration(fake_harness)
            registry.get = lambda key: (lambda *args, **kwargs: None)
            with self.assertRaises(RuntimeError):
                checking.assert_real_kvh_registration(fake_harness)

    def test_archive_contract_counts_real_freq_values_not_groups(self):
        import io
        import tcoder
        from r3b_prefix_smoke import _archive_contract
        symbols = torch.tensor([-2, -1, 0, 0, 1, 2, 3], dtype=torch.int16)
        groups = torch.tensor([0, 1, 1, 2, 5, 0, 24], dtype=torch.uint8)
        rans = tcoder.encode(symbols, groups, 25)
        arch = dict(arm="A", layers=36, heads=8,
                    steps=torch.tensor([16000, 15000, 5000], dtype=torch.int64), rans=rans)
        buf = io.BytesIO(); torch.save(arch, buf)
        arch["bytes"] = buf.tell()
        with tempfile.TemporaryDirectory() as td:
            loaded, info = _archive_contract(arch, Path(td) / "arm.pt", arch["bytes"])
        decoded = tcoder.decode(loaded["rans"], groups)
        self.assertTrue(torch.equal(decoded, symbols))
        self.assertEqual(info["logical_group_count"], 25)
        self.assertEqual(info["used_groups"], int(rans["used"].sum()))
        self.assertEqual(info["frequency_values"], rans["freq"].numel())
        self.assertNotEqual(info["frequency_values"], 25)

    def test_requires_external_expected_asset_hash(self):
        from types import SimpleNamespace
        args = SimpleNamespace(assets="", assets_sha256=None)
        with self.assertRaises(SystemExit):
            drv.stage_capture(args, capture_limit=1, smoke=True)

    def test_limit_cannot_be_used_for_a_wider_or_full_capture(self):
        from types import SimpleNamespace
        with self.assertRaises(ValueError):
            drv.stage_capture(SimpleNamespace(assets="", assets_sha256=None),
                              capture_limit=2, smoke=False)

    def test_parent_configuration_is_the_frozen_plain_parent(self):
        from types import SimpleNamespace
        import r3b_prefix_smoke as checking
        attrs = dict(unit="head", keep=0.20, step=(1.6, 1.5), tailstep=0.5,
                     norm=("0", "0"), shrink=0.0, rownorm=False, mult=None, tiers=None,
                     pred=None, pack2=False, lossless_pred=False, ctx_pred=False,
                     int_pred=False, ctx_passes=1, score="kvzap", rnd=0.5,
                     auto_shrink=False, query_window=1)
        comp = SimpleNamespace(**attrs)
        checking.assert_parent_config(comp, SimpleNamespace(training=False))
        comp.pack2 = True
        with self.assertRaises(ValueError):
            checking.assert_parent_config(comp, SimpleNamespace(training=False))


if __name__ == "__main__":
    unittest.main(verbosity=2)
