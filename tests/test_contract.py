"""Contracts `land` enforces on solution/: the codec works at any cache shape, not only the task's."""
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "task"))
import eval as judge  # noqa: E402

pytestmark = pytest.mark.solution

SHAPES = [
    (1, 2, 1, 1, 1),
    (3, 2, 2, 9, 16),
    (2, 2, 2, 40, 128),
]


@pytest.mark.parametrize("shape", SHAPES)
def test_the_codec_roundtrips_at_any_shape(shape):
    kv = (np.random.RandomState(0).randn(*shape) * 2).astype(np.float32)
    kv[..., 0, :] *= 20
    out, size, _, _ = judge.roundtrip(kv, ROOT / "solution")
    assert out.shape == kv.shape and size > 0 and np.isfinite(out).all()


BRITTLE = '''
import struct
import numpy as np
N3 = 56  # what a landed codec assumed: the channel count is always 128

def encode(kv):
    d = kv.shape[-1]
    small = np.argsort(-np.abs(kv).max(axis=3).max(axis=1), axis=-1)[..., d - N3:]
    return struct.pack("<5I", *kv.shape) + small.astype(np.int16).tobytes() + kv.tobytes()

def decode(blob):
    l, two, h, t, d = struct.unpack_from("<5I", blob)
    return np.frombuffer(blob, np.float32, l * two * h * t * d, 20 + 2 * l * two * h * N3).reshape(l, two, h, t, d)
'''


def test_the_contract_test_catches_a_codec_that_only_works_at_the_task_shape(tmp_path):
    (tmp_path / "codec.py").write_text(BRITTLE)
    with pytest.raises(ValueError):
        judge.roundtrip(np.zeros((3, 2, 2, 9, 16), np.float32), tmp_path)
