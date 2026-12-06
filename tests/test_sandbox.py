"""The evaluator runs each half in a sandbox: its own copy of solution/, an empty HOME, no way out."""
import os
import pathlib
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
    d = sol(tmp_path, code, {"__pycache__/kv.bin": b"x" * 1000, "table.py": "X = 1\n"})
    assert judge.solution_bytes(d) == (len(code) + len("X = 1\n"), 1000)


def test_the_code_size_limit_still_applies(tmp_path):
    d = sol(tmp_path, "x = 1\n" + "#" * 200_001 + "\n")
    with pytest.raises(ValueError, match="solution code is"):
        judge.judge([], d, None)
