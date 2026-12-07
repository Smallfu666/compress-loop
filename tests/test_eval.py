"""The judge must accept a faithful codec and refuse broken ones. Uses the real model, about 1 minute on CPU."""
import pathlib
import subprocess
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


class FakeModel:
    """Enough of Model to exercise judge() without loading one: nll() counts its calls."""
    dev = "cpu"

    def __init__(self, dev=None):
        self.dev = dev or "cpu"
        self.calls = 0

    def tokens(self, text):
        return text

    def prefix_kv(self, ids):
        return np.random.RandomState(len(ids)).rand(1, 2, 1, 2, 4).astype(np.float32)

    def nll(self, ids, kv):
        self.calls += 1
        return float(np.abs(kv).mean())


class FixedNLL(FakeModel):
    """A model whose NLL depends only on whether the cache it is given was left untouched."""

    def __init__(self, ref, got):
        super().__init__()
        self.ref, self.got = ref, got

    def prefix_kv(self, ids):
        return np.zeros((1, 2, 1, 2, 4), np.float32)

    def nll(self, ids, kv):
        self.calls += 1
        return self.ref if not kv.any() else self.got


ONES = ("import struct\n"
        "def encode(kv):\n    return struct.pack('<5I', *kv.shape)\n"
        "def decode(b):\n    return np.ones(struct.unpack('<5I', b), np.float32)\n")


@pytest.mark.parametrize("got,valid", [(0.009999, True), (0.01, True), (0.010004, False)])
def test_the_quality_limit_is_compared_at_full_precision(tmp_path, got, valid):
    score, metrics, reasons = judge.judge(["t0"], solution(tmp_path, ONES), FixedNLL(0.0, got), names=["a"])
    assert (not reasons) == valid, reasons
    if not valid:
        assert "0.010004" in reasons[0] and reasons[0].endswith("> 0.01"), reasons
    assert metrics["mean_dnll"] == round(got, 5), "only the record is rounded"


def test_a_worst_text_over_its_limit_is_reported_at_full_precision(tmp_path):
    reasons = judge.judge(["t0"], solution(tmp_path, ONES), FixedNLL(0.0, 0.050004), names=["a"])[2]
    assert len(reasons) == 2 and all("0.050004" in r for r in reasons), reasons


def test_the_reference_nll_is_kept_between_dev_runs(tmp_path):
    sol = solution(tmp_path, "def encode(kv):\n    return _b(kv)\n" + LOAD)
    texts, names, cache = ["t0", "t1"], ["a", "b"], tmp_path / "cache"
    m = FakeModel()
    refs = judge.Refs(cache, "k")
    assert not judge.judge(texts, sol, m, names=names, refs=refs)[2]
    assert m.calls == 4 and len(refs) == 2
    refs.save()
    m = FakeModel()
    judge.judge(texts, sol, m, names=names, refs=judge.Refs(cache, "k"))
    assert m.calls == 2, "the two reference NLLs should come from the cache"
    m = FakeModel()
    judge.judge(texts, sol, m, names=names, refs=judge.Refs(cache, "another task version"))
    assert m.calls == 4, "a different key must not reuse anything"


def test_dev_reports_per_text_values_and_gate_does_not(tmp_path):
    sol = solution(tmp_path, "def encode(kv):\n    return _b(kv)\n" + LOAD)
    m = FakeModel()
    dev = judge.judge(["t0", "t1"], sol, m, names=["a_austen", "b_shelley"])[1]
    assert [it["text"] for it in dev["items_detail"]] == ["a_austen", "b_shelley"], dev
    assert set(dev["items_detail"][0]) >= {"text", "dnll", "packed", "encode_s", "decode_s"}
    assert "items_detail" not in judge.judge(["t0", "t1"], sol, m)[1]


def test_one_text_is_selected_by_index_or_name():
    paths = [pathlib.Path("a_austen.txt"), pathlib.Path("b_shelley.txt")]
    assert judge.select(paths, "1") == [paths[1]]
    assert judge.select(paths, "b_shelley") == [paths[1]]
    assert judge.select(paths, None) == paths
    with pytest.raises(SystemExit):
        judge.select(paths, "2")
    with pytest.raises(SystemExit):
        judge.select(paths, "no_such_text")


@pytest.mark.parametrize("extra,why", [
    (["--item", "0"], "dev only"),
    (["--refcache", "PLACEHOLDER"], "dev only"),
])
def test_the_gate_is_scored_whole_and_without_a_cache(tmp_path, extra, why):
    p = subprocess.run([sys.executable, str(ROOT / "task/eval.py"), "--solution", str(ROOT / "solution"),
                        "--split", "gate", "--out", str(tmp_path / "r.json"),
                        *[str(tmp_path / "cache") if x == "PLACEHOLDER" else x for x in extra]],
                       capture_output=True, text=True)
    assert p.returncode != 0 and why in p.stderr + p.stdout, p.stdout + p.stderr
    assert not (tmp_path / "r.json").exists()


def test_a_reference_cache_inside_the_solution_is_refused(tmp_path):
    p = subprocess.run([sys.executable, str(ROOT / "task/eval.py"), "--solution", str(ROOT / "solution"),
                        "--split", "dev", "--out", str(tmp_path / "r.json"),
                        "--refcache", str(ROOT / "solution/cache")], capture_output=True, text=True)
    assert p.returncode != 0 and "outside the solution" in p.stderr + p.stdout, p.stdout + p.stderr
