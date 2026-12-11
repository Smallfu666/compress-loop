import io
import sys
import time
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "solutions"))
from tcoder import decode, encode  # noqa: E402

SRC = Path(__file__).resolve().parents[1] / "solutions" / "tcoder.py"


def _roundtrip(sym, grp, ngroups, streams=0):
    obj = encode(sym, grp, ngroups, streams)
    assert decode(obj, grp).dtype == torch.int16
    assert torch.equal(decode(obj, grp), sym)
    buf = io.BytesIO()
    torch.save(obj, buf)
    buf.seek(0)
    assert torch.equal(decode(torch.load(buf, weights_only=True), grp), sym)
    return obj


@pytest.mark.parametrize("n,ng,streams", [
    (1, 1, 0),
    (37, 3, 0),
    (100, 3, 3),
    (97, 5, 64),
    (1000, 7, 256),
    (12345, 4, 0),
])
def test_roundtrip_random(n, ng, streams):
    torch.manual_seed(n + ng)
    sym = torch.randint(-9, 10, (n,), dtype=torch.int16)
    grp = torch.randint(0, ng, (n,), dtype=torch.int64)
    _roundtrip(sym, grp, ng, streams)


def test_grp_uint8_and_int32_values():
    torch.manual_seed(5)
    sym = torch.randint(-40, 41, (500,), dtype=torch.int32)
    grp = torch.randint(0, 4, (500,), dtype=torch.uint8)
    _roundtrip(sym, grp, 4)
    _roundtrip(sym, grp.to(torch.int64), 4, 7)


def test_escapes_per_group():
    torch.manual_seed(6)
    sym = torch.randint(-3, 4, (200,), dtype=torch.int16)
    sym[::17] = -500
    sym[::13] = 300
    sym[5] = 128
    sym[9] = -129
    grp = torch.arange(200) % 3
    obj = _roundtrip(sym, grp, 3)
    assert obj["esc"].numel() == int(((sym < -127) | (sym > 127)).sum())
    assert obj["esc"].dtype == torch.int16


def test_group_with_only_escapes():
    sym = torch.full((50,), 1000, dtype=torch.int16)
    obj = _roundtrip(sym, torch.zeros(50, dtype=torch.int64), 2)
    assert obj["esc"].numel() == 50


def test_empty_group():
    torch.manual_seed(7)
    sym = torch.randint(-4, 5, (300,), dtype=torch.int16)
    grp = torch.tensor([0, 2, 2, 4, 4] * 60, dtype=torch.int64)
    obj = _roundtrip(sym, grp, 5)
    assert int(obj["used"].sum()) == 3
    alpha = obj["alpha"].long()
    used = obj["used"].bool()
    assert obj["freq"].numel() == int((2 * alpha[used] + 2).sum())


def test_int16_edges():
    sym = torch.tensor([-32768, 32767, 0, 1, -1], dtype=torch.int16)
    obj = _roundtrip(sym, torch.tensor([0, 0, 1, 1, 1]), 3)
    assert obj["esc"].numel() == 2


def test_empty_stream():
    for ng in (1, 4):
        obj = _roundtrip(torch.tensor([], dtype=torch.int16), torch.tensor([], dtype=torch.int64), ng)
        assert obj["freq"].numel() == 0
        assert obj["words"].numel() == 0
        assert obj["states"].numel() == 256


def test_not_a_multiple_of_streams():
    torch.manual_seed(8)
    for n, streams in ((1001, 256), (97, 7), (33, 3), (10, 131072)):
        sym = torch.randint(-6, 7, (n,), dtype=torch.int16)
        grp = torch.randint(0, 3, (n,), dtype=torch.int64)
        _roundtrip(sym, grp, 3, streams)


def test_obj_contract_and_no_uint16():
    torch.manual_seed(9)
    obj = encode(torch.randint(-2, 3, (200,), dtype=torch.int16),
                 torch.randint(0, 2, (200,), dtype=torch.int64), 2)
    assert set(obj) == {"n", "freq", "alpha", "used", "states", "words", "esc"}
    assert all(isinstance(v, (torch.Tensor, int)) for v in obj.values())
    assert obj["words"].dtype == torch.int16
    assert obj["states"].dtype == torch.int32
    assert obj["freq"].dtype == torch.int16
    assert obj["alpha"].dtype == torch.uint8
    assert obj["used"].dtype == torch.uint8
    assert "uint16" not in SRC.read_text()


def test_size_vs_entropy():
    torch.manual_seed(0)
    n, r = 1000, 300
    scale = torch.full((r,), 0.3)
    scale[:25] = 8.0
    q = torch.distributions.Laplace(torch.zeros(r), scale).sample((n,)).round().to(torch.int16)
    gcol = torch.zeros(r, dtype=torch.int64)
    gcol[25:150] = 1
    gcol[150:] = 2
    sym = q.reshape(-1)
    grp = gcol.repeat(n)
    obj = encode(sym, grp, 3)
    assert torch.equal(decode(obj, grp), sym)
    buf = io.BytesIO()
    torch.save(obj, buf)
    size = buf.tell()
    bits = 0.0
    for t in range(3):
        v = sym[grp == t]
        p = torch.unique(v, return_counts=True)[1].double() / v.numel()
        bits += float(-(p * p.log2()).sum()) * v.numel()
    entropy = bits / 8
    streams = int(obj["states"].numel())
    limit = 1.03 * entropy + 4 * streams + 2048
    print(f"\nsize={size} entropy={entropy:.0f} ratio={size / entropy:.4f} limit={limit:.0f}")
    assert size <= limit


def test_speed_5m_32_groups():
    torch.manual_seed(1)
    n, r, ng = 5000, 1000, 32
    gcol = (torch.arange(r) * ng // r).clamp(max=ng - 1)
    scale = torch.where(gcol < 4, torch.tensor(6.0), torch.tensor(0.4))
    q = torch.distributions.Laplace(torch.zeros(r), scale).sample((n,)).round().to(torch.int16)
    sym = q.reshape(-1)
    grp = gcol.repeat(n)
    t0 = time.perf_counter()
    obj = encode(sym, grp, ng)
    t1 = time.perf_counter()
    out = decode(obj, grp)
    t2 = time.perf_counter()
    assert torch.equal(out, sym)
    print(f"\n{sym.numel()} symbols, 32 groups CPU: encode {t1 - t0:.3f}s "
          f"({sym.numel() / (t1 - t0) / 1e6:.1f}M/s), decode {t2 - t1:.3f}s "
          f"({sym.numel() / (t2 - t1) / 1e6:.1f}M/s)")
