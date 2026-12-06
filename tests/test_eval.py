"""The judge must accept a faithful codec and refuse broken ones. Uses the real model, about 1 minute on CPU."""
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "task"))
import eval as judge  # noqa: E402

HEADER = "import io, numpy as np\ndef _b(a):\n    f = io.BytesIO(); np.save(f, a); return f.getvalue()\n"
LOAD = "def decode(b):\n    return np.load(io.BytesIO(b)).astype(np.float32)\n"


def solution(tmp_path, body):
    (tmp_path / "codec.py").write_text(HEADER + body)
    return tmp_path


@pytest.fixture(scope="module")
def model():
    return judge.Model()


@pytest.fixture(scope="module")
def texts():
    return [(ROOT / "task/data/dev/a_austen.txt").read_text()]


def test_cached_continuation_matches_a_full_pass(model, texts):
    ids, p = model.tokens(texts[0]), judge.CONF["prefix_tokens"]
    with model.torch.no_grad():
        logits = model.lm(ids).logits[0, p:-1]
    full = model.torch.nn.functional.cross_entropy(logits, ids[0, p + 1:]).item()
    assert abs(full - model.nll(ids, model.prefix_kv(ids))) < 1e-3


def test_lossless_is_valid_with_zero_loss(model, texts, tmp_path):
    score, m, reasons = judge.judge(texts, solution(tmp_path, "def encode(kv):\n    return _b(kv)\n" + LOAD), model)
    assert not reasons and m["worst_dnll"] == 0 and 0.49 < score < 0.5


def test_destroyed_cache_is_invalid(model, texts, tmp_path):
    body = "def encode(kv):\n    return _b(np.zeros(kv.shape, np.int8))\n" + LOAD
    assert judge.judge(texts, solution(tmp_path, body), model)[2]


def test_data_files_count_as_size(model, texts, tmp_path):
    sol = solution(tmp_path, "def encode(kv):\n    return _b(kv)\n" + LOAD)
    (sol / "table.bin").write_bytes(b"x" * 1000)
    assert judge.judge(texts, sol, model)[1]["solution_data_bytes"] == 1000


@pytest.mark.parametrize("body,why", [
    ("def encode(kv):\n    np.save('side.npy', kv); return b'x'\ndef decode(b):\n    return np.load('side.npy')\n", "decode failed"),
    ("def encode(kv):\n    return b'x'\ndef decode(b):\n    return np.zeros(3)\n", "decoded shape"),
    ("def encode(kv):\n    return _b(kv * np.nan)\n" + LOAD, "NaN"),
])
def test_bad_codecs_are_refused(tmp_path, body, why):
    with pytest.raises(ValueError, match=why):
        judge.roundtrip(np.ones((2, 2, 1, 4, 8), np.float32), solution(tmp_path, body))


def test_a_non_finite_nll_is_invalid(model, texts, tmp_path):
    body = """
import struct
def encode(kv):
    return struct.pack("<5I", *kv.shape)
def decode(b):
    return np.full(struct.unpack("<5I", b), 1e38, np.float32)
"""
    with pytest.raises(ValueError, match="NLL is not finite"):
        judge.judge(texts, solution(tmp_path, body), model)
