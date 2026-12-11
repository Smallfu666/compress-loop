import io
import sys
import time
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "solutions"))
from tcoder import decode, encode  # noqa: E402


def _groups(r, ng=3):
    return (torch.arange(r, dtype=torch.int64) * ng // max(r, 1)).clamp(max=ng - 1)


def _roundtrip(q, group, streams=0):
    obj = encode(q, group, streams)
    assert decode(obj).dtype == torch.int16
    assert torch.equal(decode(obj), q), (q.shape, streams)
    buf = io.BytesIO()
    torch.save(obj, buf)
    buf.seek(0)
    assert torch.equal(decode(torch.load(buf, weights_only=True)), q)
    return obj


@pytest.mark.parametrize("n,r,streams", [
    (37, 5, 0),
    (1, 1, 0),
    (100, 7, 3),
    (13, 4, 256),
    (97, 11, 64),
    (1000, 3, 0),
])
def test_roundtrip_random(n, r, streams):
    torch.manual_seed(n * 31 + r)
    q = torch.randint(-6, 7, (n, r), dtype=torch.int16)
    _roundtrip(q, _groups(r), streams)


def test_escapes():
    torch.manual_seed(7)
    q = torch.randint(-3, 4, (200, 6), dtype=torch.int16)
    q[::17, 0] = -500
    q[::13, 2] = 300
    q[5, 4] = 128
    q[9, 4] = -129
    obj = _roundtrip(q, _groups(6))
    assert obj["esc"].numel() == int(((q < -127) | (q > 127)).sum())
    assert obj["esc"].dtype == torch.int16


def test_all_zero_and_single_symbol_columns():
    torch.manual_seed(8)
    q = torch.zeros(300, 5, dtype=torch.int16)
    q[:, 1] = 4  # one symbol only
    q[:, 2] = -2
    group = torch.tensor([0, 1, 1, 2, 2])
    obj = _roundtrip(q, group)
    assert obj["freq"].shape[0] == 3


def test_int32_input_and_nonseparable_length():
    torch.manual_seed(9)
    q = torch.randint(-40, 41, (123, 17), dtype=torch.int32)
    _roundtrip(q, _groups(17, 2), 0)


def test_group_boundaries():
    q = torch.zeros(64, 6, dtype=torch.int16)
    q[:, :3] = 1
    _roundtrip(q, torch.tensor([0, 0, 0, 1, 1, 1]))


def test_empty():
    for n, r in ((0, 3), (5, 0), (0, 0)):
        q = torch.zeros((n, r), dtype=torch.int16)
        _roundtrip(q, torch.zeros(r, dtype=torch.int64))


def test_obj_contract():
    q = torch.randint(-2, 3, (50, 4), dtype=torch.int16)
    obj = encode(q, _groups(4, 2))
    assert all(isinstance(v, (torch.Tensor, int)) for v in obj.values())
    assert obj["words"].dtype == torch.uint16
    assert obj["states"].dtype == torch.int32
    assert obj["freq"].dtype == torch.int16
    assert obj["states"].numel() == 256  # auto stream count for 200 symbols
    assert (obj["freq"].sum(1) == 1 << 12).all()


def test_size_vs_entropy():
    torch.manual_seed(0)
    n, r = 1000, 600
    scale = torch.full((r,), 0.3)
    scale[:50] = 8.0
    q = torch.distributions.Laplace(torch.zeros(r), scale).sample((n,)).round().to(torch.int16)
    group = torch.zeros(r, dtype=torch.int64)
    group[50:325] = 1
    group[325:] = 2
    obj = encode(q, group)
    buf = io.BytesIO()
    torch.save(obj, buf)
    size = buf.tell()
    assert torch.equal(decode(obj), q)
    bits = 0.0
    for t in range(3):
        v = q[:, group == t].reshape(-1)
        p = torch.unique(v, return_counts=True)[1].double() / v.numel()
        bits += float(-(p * p.log2()).sum()) * v.numel()
    entropy = bits / 8
    streams = int(obj["states"].numel())
    limit = 1.03 * entropy + 4 * streams + 4096
    print(f"\nsize={size} entropy={entropy:.0f} ratio={size / entropy:.4f} limit={limit:.0f}")
    assert size <= limit


def test_speed_2m():
    torch.manual_seed(2)
    n, r = 2000, 1000
    scale = torch.full((r,), 0.3)
    scale[:80] = 8.0
    q = torch.distributions.Laplace(torch.zeros(r), scale).sample((n,)).round().to(torch.int16)
    group = _groups(r)
    t0 = time.perf_counter()
    obj = encode(q, group)
    t1 = time.perf_counter()
    out = decode(obj)
    t2 = time.perf_counter()
    assert torch.equal(out, q)
    n_sym = n * r
    print(f"\n{n_sym} symbols CPU: encode {t1 - t0:.3f}s ({n_sym / (t1 - t0) / 1e6:.1f}M/s), "
          f"decode {t2 - t1:.3f}s ({n_sym / (t2 - t1) / 1e6:.1f}M/s)")
