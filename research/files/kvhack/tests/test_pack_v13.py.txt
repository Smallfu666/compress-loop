"""Contract for the controller-only packing helper, before the helper exists."""
import ast
import os
from pathlib import Path

import pytest


def test_build_creates_real_baked_file(tmp_path):
    import importlib.util
    helper_path = Path(__file__).resolve().parents[1] / 'solutions/pack_v13.py'
    spec = importlib.util.spec_from_file_location('controller_pack_v13', helper_path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)

    out = helper.main(root=Path(__file__).resolve().parents[1], outdir=tmp_path,
                      keep=0.20, step_k=1.6, step_v=1.5)
    assert out == tmp_path / 'compress.py'
    assert out.is_file()
    text = out.read_text()
    assert 'os.environ' not in text and 'import tcoder' not in text
    assert 'sys.path' not in text
    ast.parse(text)
