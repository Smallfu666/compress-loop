import io
import json
import math

import numpy as np
import pytest
import torch

from test_v10_golden import assets_dict, make_kv, new as v10, ref, same
from test_v10_rdq import BASE, D, H, L, cache, compress, packed
from tools import ctx_entropy


def serialized(obj):
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for key in ("TIERS", "DUMP", "RND", "SHRINK", "NORM_K", "NORM_V", "LOG", "ROWNORM", "TAILSTEP"):
        monkeypatch.delenv("KVH_" + key, raising=False)


@pytest.mark.parametrize("setting", [None, "", "off", "0"])
def test_defaults_byte_identical_and_no_dump(tmp_path, monkeypatch, setting):
    mod, _ = packed(tmp_path, "head", {})
    for k, v in BASE.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("KVH_ASSETS", str(tmp_path / "assets.pt"))
    if setting is not None:
        monkeypatch.setenv("KVH_TIERS", setting)
    monkeypatch.chdir(tmp_path)
    files = set(tmp_path.iterdir())
    kv = cache()
    expected = compress(ref.KVCompressor(None, None), kv)
    assert compress(v10.KVCompressor(None, None), kv) == expected
    assert compress(mod.KVCompressor(None, None), kv) == expected
    assert set(tmp_path.iterdir()) == files


def encode(codec, kv, scores):
    codec.seen = dict(enumerate(scores))
    return codec.compress(kv, None, {})


@pytest.mark.parametrize("n", [3, 10, 105])
def test_tier_bits_and_exact_reconstruction(tmp_path, monkeypatch, n):
    f, hi, lo = 0.25, 0.5, 1.5
    mod, _ = packed(tmp_path, "head", {"KVH_TIERS": "0.25:0.5:1.5", "KVH_KEEP": "0.55",
                                      "KVH_STEP_K": "2.0", "KVH_STEP_V": "2.0",
                                      "KVH_DUMP": str(tmp_path / "pack-time.pt")})
    for module in (ref, mod, v10):
        monkeypatch.setattr(module, "SINK", 3)
        monkeypatch.setattr(module, "TAIL", 7)
    monkeypatch.setenv("KVH_ASSETS", str(tmp_path / "assets.pt"))
    monkeypatch.setenv("KVH_KEEP", "0.55")
    monkeypatch.setenv("KVH_DUMP", str(tmp_path / "runtime.pt"))
    src = (tmp_path / "compress.py").read_text()
    assert "KVH_DUMP" not in src and "torch.save(" not in src and "pack-time.pt" not in src
    kv = make_kv(n, l=L, h=H, d=D)
    scores = torch.randint(10, (L, H, n), generator=torch.Generator().manual_seed(9)).float()
    scores[0, 0] -= 100
    comp = mod.KVCompressor(None, None)
    obj = encode(comp, kv, scores)
    assert not (tmp_path / "pack-time.pt").exists() and not (tmp_path / "runtime.pt").exists()
    stored = torch.load(io.BytesIO(serialized(obj)), weights_only=True)
    # Decode with neither scores nor configured tiers.
    decoder = v10.KVCompressor(None, None)
    decoded = decoder.decompress(stored)
    same(decoded, mod.KVCompressor(None, None).decompress(stored))
    references = []
    for multiplier in (1, hi, lo):
        for k in ("KVH_STEP_K", "KVH_STEP_V"):
            monkeypatch.setenv(k, str(2 * multiplier))
        plain = ref.KVCompressor(None, None)
        references.append(plain.decompress(encode(plain, kv, scores)))

    nsink, ntail = obj["nsink"], obj["ntail"]
    mask = np.unpackbits(obj["mask"].numpy(), axis=1)[:, :n - nsink].reshape(L, H, n - nsink)
    flags = []
    for l in range(L):
        assert torch.equal(decoded[l][2], references[0][l][2])
        for h in range(H):
            positions = np.flatnonzero(mask[l, h]) + nsink
            body = positions[:len(positions) - ntail]
            rank = sorted(range(len(body)), key=lambda i: -scores[l, h, body[i]].item())
            high = set(rank[:math.floor(f * len(body) + 0.5)])
            flags.extend(i in high for i in range(len(body)))
            for j in (0, 1):
                expected = references[0][l][j][0, h].clone()
                for i in range(len(body)):
                    arm = 1 if i in high else 2
                    expected[nsink + i] = references[arm][l][j][0, h, nsink + i]
                assert torch.equal(decoded[l][j][0, h], expected)
    high_step, low_step, bits = obj["tiers"]
    assert (high_step, low_step) == (hi, lo)
    assert np.array_equal(bits.numpy().ravel(), np.packbits(np.asarray(flags, dtype=bool)))
    if n == 105:
        assert 0 < sum(flags) < len(flags)


def test_dump_matches_rans_and_measures_tier_bytes(tmp_path, monkeypatch, capsys):
    n, layers, heads, dim = 4096, 1, 2, 128
    assets = tmp_path / "assets.pt"
    assets_dict(assets, l=layers, h=heads, d=dim)
    for k, v in dict(ASSETS=assets, STEP_K=2., STEP_V=2., KEEP=.2, TIERS="0.25:0.7:1.1262478804",
                     DUMP=tmp_path / "dump-{item}.pt", LOG=tmp_path / "streams.jsonl").items():
        monkeypatch.setenv("KVH_" + k, str(v))
    kv = make_kv(n, l=layers, h=heads, d=dim)
    scores = torch.randn(layers, heads, n, generator=torch.Generator().manual_seed(13))
    comp = v10.KVCompressor(None, None)
    obj = encode(comp, kv, scores)
    payload = serialized(obj)
    size = len(payload)
    path = tmp_path / "dump-0.pt"
    dump = torch.load(path, mmap=True, weights_only=True)
    assert dump["archive_bytes"] == size
    assert dump["log"] == json.loads((tmp_path / "streams.jsonl").read_text())
    monkeypatch.delenv("KVH_DUMP")
    assert serialized(encode(comp, kv, scores)) == payload
    syms, groups = [], []
    keep = np.unpackbits(obj["mask"].numpy(), axis=1)[:, :n - obj["nsink"]].sum(1).astype(int)
    nb = int(keep.sum()) - heads * obj["ntail"]
    assert obj["tiers"][2].numel() == (nb + 7) // 8
    for j, kind in enumerate(("K", "V")):
        b = dump["blocks"][0, kind]
        assert b["q"].dtype == torch.int16
        assert b["kept_rows"] == keep.tolist()
        assert b["width"] == dim and b["group"].min() >= 25 * j and b["group"].max() < 25 * (j + 1)
        h, r, c = (b[k].long() for k in ("head", "row", "col"))
        address = (h * n + r) * dim + c
        assert (address[1:] > address[:-1]).all()
        syms.append(b["q"])
        groups.append(b["group"])
    assert torch.equal(v10.tcoder.decode(obj["rans"], torch.cat(groups)), torch.cat(syms))
    ctx_entropy.report([path])
    stdout = capsys.readouterr().out
    assert f"Total serialized archive bytes={size}" in stdout
    assert "tail (estimated)" in stdout and "body_bits_per_coefficient=" in stdout
    bitmap = obj["tiers"][2].numel()
    no_tiers = {k: v for k, v in obj.items() if k != "tiers"}
    print(f"{nb} body rows, {bitmap} bitmap bytes / {size} archive bytes = {bitmap / size:.4%}; "
          f"{size - len(serialized(no_tiers))} bytes including tier metadata and alignment")


def test_contexts_use_adjacent_kept_coordinates_and_reset_per_head():
    # The missing column and missing row in head zero supply a zero context.
    b = dict(q=torch.tensor([-2, 1, -1, -32768, 2, 1], dtype=torch.int16),
             group=torch.tensor([3] * 6), head=torch.tensor([0, 0, 0, 0, 1, 1]),
             row=torch.tensor([0, 0, 1, 3, 0, 1]), col=torch.tensor([0, 2, 2, 2, 2, 2]),
             kept_rows=[4, 2], width=3)
    counts, coeffs = ctx_entropy.block_counts(b, 1)
    assert coeffs == 12
    assert counts == {(3, 0, 0, 0, 65534): 1, (3, 0, 0, 0, 1): 1, (3, 1, 0, 0, 65535): 1,
                      (3, 0, 0, 1, 32768): 1, (3, 0, 0, 0, 2): 1, (3, 2, 0, 1, 1): 1}

    # Both neighbor buckets are needed to predict XOR. Group 4 is constant.
    parity = {(3, p, c, 0, p ^ c): 2 for p in (0, 1) for c in (0, 1)}
    parity[4, 2, 2, 1, 7] = 40
    bits, body_bits = ctx_entropy.entropy_bits(parity)
    assert bits.tolist() == [8., 8., 8., 0.] and body_bits == 8.


def test_report_pools_layers_within_item_and_weights_by_archive_bytes(tmp_path, capsys):
    def block(value):
        return dict(q=torch.full((4,), value, dtype=torch.int16), group=torch.zeros(4, dtype=torch.uint8),
                    head=torch.zeros(4, dtype=torch.int16), row=torch.zeros(4, dtype=torch.int32),
                    col=torch.arange(4, dtype=torch.int16), kept_rows=[1], width=4)

    paths = []
    for i, size in enumerate((64, 192)):
        path = tmp_path / f"{i}.pt"
        torch.save(dict(ntail=0, log=None, archive_bytes=size,
                        blocks={(0, "K"): block(i), (1, "K"): block(1)}), path)
        paths.append(path)
    ctx_entropy.report(paths)
    report = capsys.readouterr().out
    # In item zero, left=0 occurs five times (four zeros, one one). Item one is constant.
    col_bits = 4 * math.log2(5 / 4) + math.log2(5)
    assert f"K n=16 group=0.500000 group+prev_row=0.500000 group+prev_col={col_bits / 16:.6f}" in report
    assert f"group+both potential saving={(8 - col_bits) / (8 * 256):.4%}" in report
