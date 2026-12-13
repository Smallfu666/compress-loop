"""The judge must accept a faithful codec and refuse broken ones. Uses the real model, about 1 minute on CPU."""
import json
import pathlib
import subprocess
import sys

import numpy as np
import pytest
import torch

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


BIG = ("import struct\n"
       "def encode(kv):\n    return struct.pack('<5I', *kv.shape)\n"
       "def decode(b):\n    return np.full(struct.unpack('<5I', b), 10.0, np.float32)\n")


def run_main(monkeypatch, tmp_path, body, *extra, model=None):
    """Run the real main() on one dev text with a model that needs no weights."""
    sol = solution(tmp_path, body)
    monkeypatch.setattr(judge, "Model", model or (lambda dev=None: FakeModel()))
    out = tmp_path / "result.json"
    monkeypatch.setattr(sys, "argv", ["task/eval.py", "--solution", str(sol), "--split", "dev", "--out",
                                       str(out), "--item", "0", *extra])
    judge.main()
    return json.loads(out.read_text())


def test_a_valid_result_has_no_failure_and_no_stage(monkeypatch, tmp_path):
    r = run_main(monkeypatch, tmp_path, "def encode(kv):\n    return _b(kv)\n" + LOAD)
    assert r["valid"] is True and r["failure"] is None and r["stage"] is None, r


def test_a_codec_that_raises_is_a_contract_failure_not_a_crash(monkeypatch, tmp_path):
    r = run_main(monkeypatch, tmp_path, "def encode(kv):\n    raise RuntimeError('boom')\ndef decode(b):\n    return None\n")
    assert r["valid"] is False and r["failure"] == "contract" and r["stage"] == "encode", r
    assert r["score"] is None and "boom" in r["reasons"][0]


def test_a_codec_that_writes_no_output_is_a_contract_failure(monkeypatch, tmp_path):
    r = run_main(monkeypatch, tmp_path, "import os\ndef encode(kv):\n    os._exit(0)\n")
    assert r["valid"] is False and r["failure"] == "contract" and r["stage"] == "encode", r


def test_a_decoder_that_writes_no_output_is_a_contract_failure(monkeypatch, tmp_path):
    body = "import os\ndef encode(kv):\n    return b'x'\ndef decode(b):\n    os._exit(0)\n"
    r = run_main(monkeypatch, tmp_path, body)
    assert r["valid"] is False and r["failure"] == "contract" and r["stage"] == "decode", r


def test_a_timeout_is_a_resource_failure(monkeypatch, tmp_path):
    monkeypatch.setitem(judge.CONF, "max_seconds_per_item", 0.2)
    body = "import time\ndef encode(kv):\n    time.sleep(5)\n    return b'x'\ndef decode(b):\n    return None\n"
    r = run_main(monkeypatch, tmp_path, body)
    assert r["valid"] is False and r["failure"] == "resource" and r["stage"] == "encode", r


@pytest.mark.parametrize("rc,failure", [(42, "contract"), (43, "contract"), (44, "resource"), (-9, "resource")])
def test_the_child_exit_code_says_whose_failure_it_is(monkeypatch, tmp_path, rc, failure):
    sol = solution(tmp_path, "def encode(kv):\n    return b'x'\ndef decode(b):\n    return None\n")
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setattr(judge.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, rc, "", "boom"))
    with pytest.raises(judge.Invalid) as e:
        judge.run_half("encode", sol, work / "in.npy", work / "blob", work)
    assert (e.value.failure, e.value.stage) == (failure, "encode")


def test_an_unknown_child_exit_code_is_the_judge_s_own_error(monkeypatch, tmp_path):
    sol = solution(tmp_path, "def encode(kv):\n    return b'x'\ndef decode(b):\n    return None\n")
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setattr(judge.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 1, "", "boom"))
    with pytest.raises(RuntimeError, match="rc=1"):
        judge.run_half("encode", sol, work / "in.npy", work / "blob", work)


def test_a_codec_that_exits_by_itself_is_a_contract_failure(monkeypatch, tmp_path):
    r = run_main(monkeypatch, tmp_path, "import os\ndef encode(kv):\n    os._exit(7)\ndef decode(b):\n    return None\n")
    assert r["valid"] is False and r["failure"] == "contract" and r["stage"] == "encode", r


def test_a_codec_that_prints_bytes_and_fails_is_a_contract_failure(monkeypatch, tmp_path):
    body = "import sys\ndef encode(kv):\n    sys.stdout.buffer.write(b'\\xff'); raise KeyError('x')\ndef decode(b):\n    return None\n"
    r = run_main(monkeypatch, tmp_path, body)
    assert r["valid"] is False and r["failure"] == "contract" and r["stage"] == "encode", r


def test_a_memory_error_is_a_resource_failure(monkeypatch, tmp_path):
    r = run_main(monkeypatch, tmp_path, "def encode(kv):\n    raise MemoryError('no room')\ndef decode(b):\n    return None\n")
    assert r["valid"] is False and r["failure"] == "resource" and r["stage"] == "encode", r


def test_quality_over_the_limit_is_an_algorithmic_failure(monkeypatch, tmp_path):
    r = run_main(monkeypatch, tmp_path, BIG)
    assert r["valid"] is False and r["failure"] == "algorithmic" and r["stage"] == "quality", r
    assert r["score"] is None and r["metrics"]["score_if_valid"] > 0


def test_an_evaluator_error_still_fails_loudly(monkeypatch, tmp_path):
    def broken(dev=None):
        raise RuntimeError("the model broke")
    with pytest.raises(RuntimeError, match="the model broke"):
        run_main(monkeypatch, tmp_path, "def encode(kv):\n    return _b(kv)\n" + LOAD, model=broken)
    assert not (tmp_path / "result.json").exists()


def test_the_code_size_is_checked_before_the_model(monkeypatch, tmp_path):
    def no_model(dev=None):
        pytest.fail("the model was loaded before the size check")
    monkeypatch.setattr(judge, "Model", no_model)
    sol = solution(tmp_path, "x = 1\n" + "#" * 200_001 + "\n")
    out = tmp_path / "result.json"
    monkeypatch.setattr(sys, "argv", ["task/eval.py", "--solution", str(sol), "--split", "dev", "--out", str(out)])
    judge.main()
    r = json.loads(out.read_text())
    assert r["valid"] is False and r["failure"] == "contract" and r["stage"] == "size", r
    assert r["device"] is None, "no model, so no device was used"


def test_every_failure_is_one_of_the_documented_kinds(monkeypatch, tmp_path):
    kinds = {None, "algorithmic", "contract", "infrastructure", "resource", "inconclusive"}
    r = run_main(monkeypatch, tmp_path, "def encode(kv):\n    raise RuntimeError('boom')\ndef decode(b):\n    return None\n")
    assert r["failure"] in kinds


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


def test_an_encoder_that_does_not_return_bytes_is_a_contract_failure(tmp_path):
    body = "def encode(kv):\n    return 'x'\ndef decode(b):\n    return None\n"
    with pytest.raises(judge.Invalid, match="encode must return bytes") as e:
        judge.roundtrip(np.ones((2, 2, 1, 4, 8), np.float32), solution(tmp_path, body))
    assert (e.value.failure, e.value.stage) == ("contract", "encode")


def test_two_writers_of_the_reference_cache_keep_both_sets(tmp_path):
    cache = tmp_path / "cache"
    a, b = judge.Refs(cache, "k"), judge.Refs(cache, "k")
    a["a_austen"], b["b_shelley"] = 1.0, 2.0
    a.save()
    b.save()
    assert json.loads((cache / "k.json").read_text()) == {"a_austen": 1.0, "b_shelley": 2.0}


def test_a_writer_keeps_its_fresh_value_over_the_older_one_it_read(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "k.json").write_text('{"a_austen": 1.0}')
    refs = judge.Refs(cache, "k")
    refs["a_austen"] = 2.0
    refs.save()
    assert json.loads((cache / "k.json").read_text()) == {"a_austen": 2.0}


def test_concurrent_reference_cache_writers_do_not_lose_entries(tmp_path):
    cache = tmp_path / "cache"
    script = ("import sys, time\n"
              f"sys.path.insert(0, {str(ROOT / 'task')!r})\n"
              "import eval as judge\n"
              "r = judge.Refs(sys.argv[2], 'k')\n"
              "r.update({f'{sys.argv[1]}{i}': float(i) for i in range(20)})\n"
              "time.sleep(0.3)\n"
              "r.save()\n")
    procs = [subprocess.Popen([sys.executable, "-c", script, tag, str(cache)]) for tag in ("a", "b", "c")]
    bad_reads = 0
    while any(p.poll() is None for p in procs):
        try:
            json.loads((cache / "k.json").read_text())
        except FileNotFoundError:
            pass
        except ValueError:
            bad_reads += 1
    assert [p.wait() for p in procs] == [0, 0, 0]
    data = json.loads((cache / "k.json").read_text())
    assert len(data) == 60 and not bad_reads, (len(data), bad_reads)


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
    (["--device", "cpu"], "dev only"),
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


def test_the_model_uses_the_task_device(model):
    assert judge.CONF["device"] == "cpu" and model.dev == "cpu"


def test_the_reference_cache_key_includes_the_device():
    assert judge.cache_key("dev", "cpu") == judge.cache_key("dev", "cpu")
    assert judge.cache_key("dev", "cpu") != judge.cache_key("dev", "cuda")


def test_the_device_override_reaches_the_model(monkeypatch, tmp_path):
    seen = []

    def fake(dev=None):
        seen.append(dev)
        return FakeModel(dev)

    r = run_main(monkeypatch, tmp_path, "def encode(kv):\n    return _b(kv)\n" + LOAD, "--device", "cpu", model=fake)
    assert seen == ["cpu"] and r["device"] == "cpu", (seen, r)


def test_without_an_override_the_model_gets_the_task_device(monkeypatch, tmp_path):
    seen = []

    def fake(dev=None):
        seen.append(dev)
        return FakeModel(dev)

    r = run_main(monkeypatch, tmp_path, "def encode(kv):\n    return _b(kv)\n" + LOAD, model=fake)
    assert seen == ["cpu"] and r["device"] == "cpu", (seen, r)


@pytest.mark.skipif(torch.cuda.is_available(), reason="this machine has CUDA")
def test_a_cuda_device_without_cuda_is_an_evaluator_error(tmp_path):
    p = subprocess.run([sys.executable, str(ROOT / "task/eval.py"), "--solution", str(ROOT / "solution"),
                        "--split", "dev", "--out", str(tmp_path / "r.json"), "--device", "cuda", "--item", "0"],
                       capture_output=True, text=True)
    assert p.returncode != 0 and "not available" in p.stderr + p.stdout, p.stdout + p.stderr
    assert not (tmp_path / "r.json").exists()


def _task_tree(root):
    (root / "task/data/dev").mkdir(parents=True)
    (root / "task/task.json").write_text("{}")
    (root / "task/eval.py").write_text("")
    (root / "task/data/dev/a.txt").write_text("hello")


def test_the_reference_cache_key_follows_the_lock(monkeypatch, tmp_path):
    _task_tree(tmp_path)
    (tmp_path / "uv.lock").write_text("a")
    monkeypatch.setattr(judge, "HERE", tmp_path / "task")
    before = judge.cache_key("dev", "cpu")
    (tmp_path / "uv.lock").write_text("b")
    assert judge.cache_key("dev", "cpu") != before


def test_the_reference_cache_key_follows_an_installed_version(monkeypatch, tmp_path):
    _task_tree(tmp_path)
    (tmp_path / "uv.lock").write_text("a")
    monkeypatch.setattr(judge, "HERE", tmp_path / "task")
    before = judge.cache_key("dev", "cpu")
    real = judge._installed
    monkeypatch.setattr(judge, "_installed", lambda name: "9.9.9" if name == "torch" else real(name))
    assert judge.cache_key("dev", "cpu") != before
