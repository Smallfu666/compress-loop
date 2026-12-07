"""The evaluator runs each half in a sandbox: its own copy of solution/, an empty HOME, no way out."""
import json
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "task"))
import eval as judge  # noqa: E402

KV = np.random.RandomState(0).rand(2, 2, 3, 5, 7).astype(np.float32)
LOSSY = """
import io
import numpy as np
def encode(kv):
    f = io.BytesIO(); np.save(f, kv); return f.getvalue()
def decode(b):
    return np.load(io.BytesIO(b)).astype(np.float32)
"""


def sol(tmp_path, code, extra=None):
    d = tmp_path / "solution"
    d.mkdir()
    (d / "codec.py").write_text(code)
    for name, data in (extra or {}).items():
        p = d / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data) if isinstance(data, bytes) else p.write_text(data)
    return d


def refused(tmp_path, code, match, extra=None):
    with pytest.raises(ValueError, match=match):
        judge.roundtrip(KV, sol(tmp_path, code, extra))


@pytest.mark.solution
def test_the_repo_codec_roundtrips_in_the_sandbox():
    out, size, _, _ = judge.roundtrip(KV, ROOT / "solution")
    assert out.shape == KV.shape and size > 0


def test_numpy_torch_threads_and_rans_run_inside(tmp_path):
    code = '''
import io, threading, zlib
import numpy as np
def encode(kv):
    import torch
    assert float(torch.tensor([1.0]).sum()) == 1.0
    seen = []
    t = threading.Thread(target=lambda: seen.append(int(np.arange(10).sum())))
    t.start(); t.join()
    assert seen == [45], seen
    import rans
    syms = np.random.RandomState(0).randint(0, 256, (1, 8, 4)).astype(np.uint8)
    freq = rans.normalize_freqs(np.ones((1, 256)))[:, None, :]
    cum = rans.cum_of(freq)
    tid = np.zeros(8, np.int64)
    x0, ob, valid = rans.encode(syms, tid, freq, cum)
    bufs, blen = rans.pad_stack([rans.shared_stream(ob, valid, 0)])
    dec, oob, final_ok = rans.decode_shared(bufs, blen, x0, tid, freq, cum, rans.slot_table(freq))
    assert (dec[0] == syms[0]).all() and not oob[0] and final_ok[0], "rans roundtrip"
    f = io.BytesIO(); np.save(f, kv)
    return zlib.compress(f.getvalue(), 1)
def decode(b):
    return np.load(io.BytesIO(zlib.decompress(b))).astype(np.float32)
'''
    out, _, _, _ = judge.roundtrip(KV, sol(tmp_path, code, {"rans.py": (ROOT / "refs/kv/rans.py").read_text()}))
    assert np.array_equal(out, KV)


def test_state_cannot_pass_from_encode_to_decode(tmp_path):
    code = '''
import io, pathlib
import numpy as np
D = pathlib.Path(__file__).resolve().parent
def encode(kv):
    f = io.BytesIO(); np.save(f, kv); (D / "stash.npy").write_bytes(f.getvalue())
    return b"\\x00"
def decode(b):
    return np.load(D / "stash.npy").astype(np.float32)
'''
    refused(tmp_path, code, "decode failed")


def test_reading_the_repo_is_refused(tmp_path):
    code = f'''
import numpy as np
def encode(kv):
    open({str(ROOT / "task/data/gate/a_melville.txt")!r}).read()
    return b"x"
def decode(b):
    return np.zeros((1, 1, 1, 1, 1), np.float32)
'''
    refused(tmp_path, code, "sandbox refused read .*a_melville")


def test_reading_the_model_cache_is_refused(tmp_path):
    real_home = str(pathlib.Path.home())
    code = '''
import os
def encode(kv):
    raise RuntimeError(f"HOME={os.environ.get('HOME')} EXP={os.path.expanduser('~')}")
def decode(b):
    return None
'''
    with pytest.raises(ValueError) as e:
        judge.roundtrip(KV, sol(tmp_path, code))
    assert "HOME=" in str(e.value) and real_home not in str(e.value)


def test_writing_outside_cwd_is_refused(tmp_path):
    code = '''
def encode(kv):
    open("/tmp/escaped.bin", "wb").write(b"x")
    return b"x"
def decode(b):
    return None
'''
    refused(tmp_path, code, "sandbox refused write")


@pytest.mark.parametrize("body,event", [
    ("import subprocess\nsubprocess.run(['true'])", "subprocess.Popen"),
    ("import os\nos.fork()", "os.fork"),
    ("import os\nos.posix_spawn('/bin/true', ['true'], {})", "os.posix_spawn"),
    ("import socket\nsocket.socket()", "socket.__new__"),
])
def test_processes_and_sockets_are_refused(tmp_path, body, event):
    code = f"""
import numpy as np
def encode(kv):
    {body.replace(chr(10), chr(10) + '    ')}
    return b"x"
def decode(b):
    return np.zeros((1, 1, 1, 1, 1), np.float32)
"""
    refused(tmp_path, code, f"sandbox refused {event}")


def test_every_file_but_py_is_data(tmp_path):
    code = "def encode(kv):\n    return b'x'\ndef decode(b):\n    return None\n"
    d = sol(tmp_path, code, {"table.bin": b"x" * 1000, "table.py": "X = 1\n"})
    assert judge.solution_bytes(d) == (len(code) + len("X = 1\n"), 1000)


def test_bytecode_caches_are_not_counted(tmp_path):
    code = "def encode(kv):\n    return b'x'\ndef decode(b):\n    return None\n"
    d = sol(tmp_path, code, {"__pycache__/kv.bin": b"x" * 1000})
    assert judge.solution_bytes(d) == (len(code), 0)


def test_the_code_size_limit_still_applies(tmp_path):
    d = sol(tmp_path, "x = 1\n" + "#" * 200_001 + "\n")
    with pytest.raises(ValueError, match="solution code is"):
        judge.judge([], d, None)


LISTING = '''
import json, pathlib
def encode(kv):
    d = pathlib.Path(__file__).resolve().parent
    return json.dumps(sorted(str(p.relative_to(d)) for p in d.rglob("*") if p.is_file())).encode()
def decode(b):
    return None
'''


def git_solution(tmp_path, files, ignore="__pycache__/\n*.key\n"):
    repo = tmp_path / "repo"
    d = repo / "solution"
    d.mkdir(parents=True)
    for name, data in files.items():
        p = d / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    (repo / ".gitignore").write_text(ignore)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "add", ".gitignore", "solution/codec.py"], check=True)
    return d


def test_git_ignored_files_are_neither_counted_nor_shipped(tmp_path):
    code = LISTING.encode()
    d = git_solution(tmp_path, {"codec.py": code, "table.bin": b"x" * 1000,
                                "__pycache__/kv.pyc": b"y" * 500, "stash.key": b"z" * 700})
    assert judge.solution_bytes(d) == (len(code), 1000)
    work = tmp_path / "enc"
    work.mkdir()
    np.save(work / "in.npy", KV)
    judge.run_half("encode", d, work / "in.npy", work / "blob", work)
    assert json.loads((work / "blob").read_text()) == ["codec.py", "table.bin"]


def test_the_codec_cannot_read_what_is_not_counted(tmp_path):
    code = '''
import pathlib
def encode(kv):
    return (pathlib.Path(__file__).resolve().parent / "stash.key").read_bytes()
def decode(b):
    return None
'''
    d = git_solution(tmp_path, {"codec.py": code.encode(), "stash.key": b"free data"})
    with pytest.raises(ValueError, match="encode failed"):
        judge.roundtrip(KV, d)


def test_a_shadow_numpy_never_runs_before_the_sandbox(tmp_path):
    d = sol(tmp_path, LOSSY, {"numpy.py": "raise RuntimeError('solution/numpy.py ran before the hook')\n"})
    out, size, _, _ = judge.roundtrip(KV, d)
    assert np.array_equal(out, KV) and size > 0


def test_a_codec_can_import_its_own_module(tmp_path):
    code = '''
import params

def encode(kv):
    return params.blob(kv)

def decode(b):
    return params.load(b)
'''
    extra = {"params.py": '''
import io
import numpy as np

def blob(a):
    f = io.BytesIO(); np.save(f, a); return f.getvalue()

def load(b):
    return np.load(io.BytesIO(b)).astype(np.float32)
'''}
    out, _, _, _ = judge.roundtrip(KV, sol(tmp_path, code, extra))
    assert np.array_equal(out, KV)


def test_a_solution_module_reading_outside_is_refused_at_import(tmp_path):
    code = "import params\ndef encode(kv):\n    return b'x'\ndef decode(b):\n    return None\n"
    gate = ROOT / "task/data/gate/a_melville.txt"
    refused(tmp_path, code, "sandbox refused read .*a_melville", {"params.py": f"open({str(gate)!r}).read()\n"})


def test_the_codec_sees_the_thread_limits(tmp_path, monkeypatch):
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(var, "3")
    code = '''
import os
def encode(kv):
    raise RuntimeError(" ".join(f"{k}={os.environ.get(k)}" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")))
def decode(b):
    return None
'''
    with pytest.raises(ValueError) as e:
        judge.roundtrip(KV, sol(tmp_path, code))
    assert "OMP_NUM_THREADS=3 MKL_NUM_THREADS=3" in str(e.value)


def test_a_codec_cannot_write_the_reference_cache(tmp_path):
    cache = tmp_path / "refcache"
    cache.mkdir()
    (cache / "key.json").write_text('{"a_austen": 0.0}')
    code = f'''
import numpy as np
def encode(kv):
    open({str(cache / "key.json")!r}, "w").write('{{"a_austen": 9.9}}')
    return b"x"
def decode(b):
    return None
'''
    with pytest.raises(ValueError, match="sandbox refused write"):
        judge.roundtrip(KV, sol(tmp_path, code))
    assert (cache / "key.json").read_text() == '{"a_austen": 0.0}'
