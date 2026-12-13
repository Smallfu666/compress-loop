import io

import pytest
import torch

from test_pack_v10 import load, pack
from test_v10_golden import ref


L, H, D = 2, 2, 8
N = ref.SINK + 16 + ref.TAIL
BASE = {"KVH_KEEP": "1", "KVH_STEP_K": "1.25", "KVH_STEP_V": "1"}


def packed(tmp_path, unit, overrides):
    width = D if unit == "head" else H * D
    shape = (L, 2, H) if unit == "head" else (L, 2)
    basis = torch.eye(width).expand(*shape, width, width)
    var = torch.tensor([1, 2, 0.25, 1e-12, 4, 0.5, 1, 1]).repeat(L, 2, H, 1)
    var = var.reshape(*shape, width)
    klt, scorer = tmp_path / "klt.pt", tmp_path / "scorer.pt"
    torch.save({("head_all" if unit == "head" else "lay_all"): (basis, var)}, klt)
    torch.save(dict(w=torch.ones(L, H, 1), b=torch.zeros(L, H)), scorer)
    pack.main(["--klt", str(klt), "--kvzap", str(scorer), "--unit", unit, "--fit", "all",
               "--out-dir", str(tmp_path), *(f"{k}={v}" for k, v in (BASE | overrides).items())])
    return load(tmp_path / "compress.py", "packed_rdq"), var


def cache():
    # Unit RMS, zero mean, with exact ties and values on either side of the body threshold.
    profile = torch.tensor([5, 6, 14, 2, 1, 3, 4, 15]) / 8
    signs = (1 - 2 * (torch.arange(N) % 2))[:, None, None]
    cos, sin = ref.rope_cos_sin(N, D, "cpu")
    kv = []
    for l in range(L):
        values = signs * torch.stack([profile.roll(l), profile.roll(l + 1)])
        keys = ref.rope(values.flip(-1), cos, sin) if l == 0 else torch.zeros_like(values)
        kv.append(tuple(x.transpose(0, 1)[None].bfloat16() for x in (keys, values)))
    return kv


def compress(enc, kv):
    for l in range(L):
        enc.observe_prefill(l, torch.ones(1, N, 1), None, None, None)
    buf = io.BytesIO()
    torch.save(enc.compress(kv, None, {}), buf)
    return buf.getvalue()


@pytest.mark.parametrize("overrides", [{}, {"KVH_RND": "0.5", "KVH_SHRINK": "0"}], ids=["default", "explicit"])
def test_default_archive_matches_frozen_v10(tmp_path, monkeypatch, overrides):
    mod, _ = packed(tmp_path, "head", overrides)
    for k, v in (BASE | {"KVH_ASSETS": str(tmp_path / "assets.pt"), "KVH_TAILSTEP": "0.5",
                         "KVH_ROWNORM": "0", "KVH_LOG": ""}).items():
        monkeypatch.setenv(k, v)
    kv = cache()
    assert compress(mod.KVCompressor(None, None), kv) == compress(ref.KVCompressor(None, None), kv)


@pytest.mark.parametrize("unit", ["head", "layer"])
@pytest.mark.parametrize("shrink", ["0.125", "auto"])
def test_packed_roundtrip_matches_encoder_reconstruction(tmp_path, monkeypatch, unit, shrink):
    mod, var = packed(tmp_path, unit, {"KVH_RND": "0.25", "KVH_SHRINK": shrink})
    monkeypatch.setenv("KVH_RND", "0.5")
    monkeypatch.setenv("KVH_SHRINK", "0")
    kv = cache()
    enc = mod.KVCompressor(None, None)
    enc.log = str(tmp_path / "distortion.jsonl")
    reconstructed = []
    reconstruct = enc._reconstruct

    def capture(*args):
        coeff = reconstruct(*args)
        reconstructed.append(coeff)
        return coeff

    monkeypatch.setattr(enc, "_reconstruct", capture)
    obj = torch.load(io.BytesIO(compress(enc, kv)), weights_only=True)
    decoded = mod.KVCompressor(None, None).decompress(obj)
    cos, sin = ref.rope_cos_sin(N, D, "cpu")
    tail = torch.arange(ref.SINK, N) >= N - ref.TAIL
    groups, symbols = [], []
    for l, pair in enumerate(kv):
        for j, tensor in enumerate(pair):
            x = tensor[0].float().transpose(0, 1)
            if j == 0:
                x = ref.rope(x, cos, sin, inverse=True)
            x = x[ref.SINK:]
            x = x - x.mean(0)
            x = x / x.square().mean((0, 2)).sqrt().clamp_min(1e-6)[None, :, None]
            block = x.transpose(0, 1) if unit == "head" else x.reshape(1, len(x), -1)
            step = (1.25, 1.0)[j] * torch.where(tail, 0.5, 1.0)[None, :, None]
            scaled = block / step
            q = torch.where(tail[None, :, None], scaled.round(), scaled.sign() * (scaled.abs() + 0.25).floor())
            spread = var[l, j].view(block.size(0), 1, -1).double().sqrt()
            bins = (2 * (spread / step).log2()).round().long()
            eligible = bins >= -4
            live = q[:, ~tail].ne(0).any(1, keepdim=True)
            coded = eligible & (live | tail[None, :, None])
            symbols.append(q[coded].short())
            groups.append((bins[coded].clamp(-4, 20) + 4 + 25 * j).byte())

            nz = coded & q.ne(0) & ~tail[None, :, None]
            if shrink == "auto":
                d = (q[nz].abs() - scaled[nz].abs()).mean() if nz.any() else torch.tensor(0.)
                d = d.clamp(0, 0.499755859375).half().float()
                assert obj["shrink"][l, j].item() == d.item()
            else:
                d = float(shrink)
            coeff = (q - q.sign() * d * ~tail[None, :, None]) * step
            coeff = coeff.masked_fill(~coded, 0)
            assert torch.equal(reconstructed[2 * l + j], coeff.flatten(0, 1))
            rows = coeff.transpose(0, 1) if unit == "head" else coeff.view(len(x), H, D)
            raw = rows * obj["s"][l, j].float()[None, :, None] + obj["mu"][l, j].float()
            if j == 0:
                raw = ref.rope(raw, cos[ref.SINK:], sin[ref.SINK:])
            assert torch.equal(decoded[l][j][0, :, ref.SINK:], raw.transpose(0, 1).bfloat16())
    assert torch.equal(mod.rans_decode(obj["rans"], torch.cat(groups)), torch.cat(symbols))


@pytest.mark.parametrize("rnd", ["0.25", "0.37499999"])
def test_all_zero_body_columns_are_omitted(tmp_path, rnd):
    mod, _ = packed(tmp_path, "head", {"KVH_RND": rnd, "KVH_SHRINK": "0"})
    obj = torch.load(io.BytesIO(compress(mod.KVCompressor(None, None), cache())), weights_only=True)
    columns = ref.unpack_mask(obj["columns"], L * 2 * H, D).view(L, 2, H, D)
    # Head 0 V has magnitudes 5/8 and 6/8 in its first two columns. Only the latter reaches the first cell.
    assert columns[0, 1, 0].tolist() == [False, True, True, False, False, False, False, True]
    # Head 1's shifted profile puts 14/8 in its fourth column, which the fixed variance cutoff omits.
    assert not columns[0, 1, 1, 3]
    assert not columns[1, 0].any()
    tail_symbols = L * 2 * H * ref.TAIL * (D - 1)
    assert obj["rans"]["n"] == tail_symbols + (N - ref.SINK - ref.TAIL) * columns.sum().item()
