import io
import json
import zipfile

import pytest
import torch

from test_pack_v10 import v10
from test_v10_pred import case, compress, fit_pred, serialize, standalone_roundtrip
from tools import bytes_probe


@pytest.mark.parametrize("kind", ["random", "sparse", "clustered", "empty", "tail", "broken_tail"])
def test_mask_roundtrip(kind):
    g = torch.Generator().manual_seed(231)
    n = 0 if kind == "empty" else 2053
    rows = 11
    mask = torch.rand(rows, n, generator=g) < (0.12 if kind == "sparse" else 0.5)
    ntail = 0
    if kind == "clustered":
        mask = mask[:, :129].repeat_interleave(16, dim=1)[:, :n].clone()
        mask[1::2] = mask[::2][:-1]
        ntail = 9
        mask[:, -ntail:] = True
    if kind in ("tail", "broken_tail"):
        ntail = n
        mask.fill_(True)
        if kind == "broken_tail":
            mask[2, -1] = False
    raw = v10.pack_mask(mask)
    coded = v10._encode_mask2(raw, n, ntail)
    if kind in ("random", "broken_tail"):
        assert torch.equal(raw, coded)
    if kind in ("sparse", "clustered", "tail"):
        assert coded.ndim == 1 and coded.nbytes < raw.nbytes
    assert torch.equal(v10._decode_mask2(coded, rows, n, ntail), mask)


def check_cache(expected, actual):
    assert len(expected) == len(actual)
    for a, b in zip(expected, actual):
        assert len(a) == len(b) == 3
        for x, y in zip(a, b):
            assert x.shape == y.shape and x.dtype == y.dtype
            assert torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))


@pytest.mark.parametrize("predict", [False, True])
def test_archive_and_standalone(case, tmp_path, predict):
    paths, packed, (kv, scores, _), _ = case
    args, flags = [], []
    if predict:
        weights = tmp_path / "weights.pt"
        fit_pred.main([*paths, "--order", "VK", "--layers", "independent", "--out", str(weights)])
        args, flags = ["--pred", str(weights)], ["KVH_PRED=int"]
    plain = packed("plain", []).KVCompressor(None, None)
    baseline = compress(plain, kv, scores)
    default = packed("default", args, flags).KVCompressor(None, None)
    off = packed("off", args, [*flags, "KVH_PACK2=0"]).KVCompressor(None, None)
    old = compress(off, kv, scores)
    assert serialize(old) == serialize(compress(default, kv, scores))
    assert "pack2" not in old

    packed("enabled", args, [*flags, "KVH_PACK2=1"])
    archive, restored = standalone_roundtrip(tmp_path / "enabled", kv, scores)
    check_cache(plain.decompress(baseline), restored)
    check_cache(off.decompress(old), off.decompress(archive))
    wire = serialize(archive)
    with zipfile.ZipFile(io.BytesIO(wire)) as z:
        assert sum("/data/" in entry for entry in z.namelist()) == 1
    assert bytes_probe.account(old)["archive_bytes"] > len(wire)


@pytest.mark.parametrize(("blob", "tables", "layout"), [(315, 300, "mask"), (275, 275, "blob"), (310, 220, "tables")])
def test_packer_uses_measured_totals(case, tmp_path, blob, tables, layout):
    _, packed, (kv, scores, _), _ = case
    path = tmp_path / "probe.jsonl"
    rows = [dict(arm="plain", id="a", decoded_bit_identical=True,
                 archive_variants=dict(mask=100, blob=75, blob_tables=75)),
            dict(arm="plain", id="b", decoded_bit_identical=True,
                 archive_variants=dict(mask=200, blob=blob - 75, blob_tables=tables - 75))]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    mod = packed("chosen", ["--bytes-probe", str(path)], ["KVH_PACK2=1"])
    assert mod.PACK2_LAYOUT == layout
    codec = mod.KVCompressor(None, None)
    obj = compress(codec, kv, scores)
    assert ("pack2" in obj) == (layout != "mask")
    control = packed("plain", []).KVCompressor(None, None)
    check_cache(control.decompress(compress(control, kv, scores)), codec.decompress(obj))


def test_probe_stream_accounting():
    rans = dict(n=11, freq=torch.zeros(12, dtype=torch.int16), alpha=torch.zeros(5, dtype=torch.uint8),
                used=torch.zeros(5, dtype=torch.uint8), states=torch.zeros(8, dtype=torch.int32),
                words=torch.zeros(5, dtype=torch.int16), esc=torch.zeros(2, dtype=torch.int16))
    obj = dict(rans=rans, mask=torch.zeros(4, dtype=torch.uint8), sink={"k": [torch.zeros(2)]},
               mu=torch.zeros(5), s=torch.zeros(3), rn=None, steps=torch.ones(3, dtype=torch.int64))
    report = bytes_probe.account(obj)
    total = len(serialize(obj))
    assert report["tensors"] == 11 and report["archive_bytes"] == total
    assert report["parts"] == dict(rans_payload=14, rans_states=32, rans_tables=34, mask=4, sink=8,
                                   mu=20, s=12, rn=0, other_tensors=24, pickle_zip=total - 148)
    stream, = report["streams"]
    assert (stream["words"], stream["esc"], stream["symbols"], stream["lanes"]) == (10, 4, 11, 8)
    assert (stream["payload_bytes"], stream["table_bytes"], stream["header_bytes"]) == (14, 34, 66)


@pytest.mark.parametrize("compact", [False, True])
def test_table_choice_includes_directory_and_padding(compact):
    g = torch.Generator().manual_seed(8321)
    n = v10.NGRP
    if compact:
        # All groups use the same normalized table, including zero counts.
        freq = torch.tensor([2047, 2048, 1, 0], dtype=torch.int16).repeat(n)
        alpha = torch.ones(n, dtype=torch.uint8)
        used = torch.ones_like(alpha)
    else:
        # High-entropy bytes exercise the raw-table fallback.
        freq = torch.randint(32768, (128,), generator=g, dtype=torch.int16)
        alpha, used = torch.randint(256, (2, n), generator=g, dtype=torch.uint8)
    rans = dict(alpha=alpha, used=used, freq=freq)
    obj = dict(mu=torch.zeros(3, dtype=torch.float16), rans=rans)
    raw = v10._pack2_blob(obj, compact_tables=False)
    chosen = v10._pack2_blob(obj)
    if compact:
        assert len(serialize(chosen)) < len(serialize(raw))
    else:
        assert torch.equal(chosen["pack2"], raw["pack2"])
    restored = v10._unpack2_blob(chosen["pack2"])
    for name, value in rans.items():
        assert torch.equal(restored["rans"][name], value)
