"""CPU checks for S1c."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "p11"))
import s1c  # noqa: E402
from test_p11 import tiny  # noqa: E402,F401 (fixture)


def test_quantize_levels_and_meta():
    z = torch.randn(500, 8)
    q, meta = s1c.quantize(z, 4)
    step = (3 * z.std(0) / 7).half().float()
    levels = (q / step).round()
    assert meta == 16 and levels.min() >= -8 and levels.max() <= 7
    assert torch.allclose(q, levels * step) and (q - z).abs()[z.abs() < 2.9 * z.std(0)].max() <= step.max() / 2 + 1e-6


def test_docs_are_disjoint_and_nonempty():
    cal = s1c.stdlib_text(s1c.CALIB_MODS)
    docs = s1c.text_docs(s1c.TEST_MODS, 2)
    assert len(cal) > 3 * (s1c.CHUNK_CHARS + 6000) and all(len(p) == s1c.CHUNK_CHARS and len(c) >= 20 for p, c in docs)
    assert not set(s1c.CALIB_MODS) & set(s1c.TEST_MODS)


def test_pipeline_runs_on_tiny(tiny, monkeypatch):
    model, tok = tiny
    monkeypatch.setattr(s1c, "CHUNK_CHARS", 1500)
    monkeypatch.setattr(s1c, "ARMS", {"Z64": (16, None), "Z64q4": (16, 4), "Z32q4": (8, 4)})
    basis, maps, n = s1c.calibrate(model, tok, s1c.text_docs(s1c.CALIB_MODS, 2, lines=0))
    prefix, cont = s1c.text_docs(s1c.TEST_MODS, 1, lines=4)[0]
    r = s1c.evaluate(model, tok, "docstrings", prefix, cont, basis, maps)
    assert r["lines"] == 4 and all(v[0] == v[0] and v[0] >= 0 for v in r["sse"].values())
