import io
import json

import pytest
import torch

from test_v10_golden import make_kv, ref, same
from test_v10_rdq import BASE, D, H, L, cache, compress, packed


@pytest.mark.parametrize("overrides", [{}, {"KVH_NORM_K": "0", "KVH_NORM_V": "0"}])
def test_off_archive_is_byte_identical(tmp_path, monkeypatch, overrides):
    mod, _ = packed(tmp_path, "head", overrides)
    for key, value in (BASE | {"KVH_ASSETS": str(tmp_path / "assets.pt"), "KVH_ROWNORM": "0",
                               "KVH_TAILSTEP": "0.5", "KVH_LOG": ""}).items():
        monkeypatch.setenv(key, value)
    kv = cache()
    assert compress(mod.KVCompressor(None, None), kv) == compress(ref.KVCompressor(None, None), kv)


def run(enc, kv, scores):
    enc.seen = dict(enumerate(scores))
    stream = io.BytesIO()
    torch.save(enc.compress(kv, None, {}), stream)
    stream.seek(0)
    return torch.load(stream, weights_only=True)


@pytest.mark.parametrize("unit", ["head", "layer"])
@pytest.mark.parametrize("modes", [("head", "row"), ("row", "head")])
@pytest.mark.parametrize("rownorm", [False, True])
def test_stored_norms_and_encoder_decoder_agree(tmp_path, monkeypatch, unit, modes, rownorm):
    n, sink, tail = 60, 2, 6
    mod, _ = packed(tmp_path, unit, {"KVH_NORM_K": modes[0], "KVH_NORM_V": modes[1],
                                     "KVH_KEEP": "0.48", "KVH_STEP_K": "1.6", "KVH_STEP_V": "2.5",
                                     "KVH_ROWNORM": str(int(rownorm)), "KVH_SHRINK": "auto", "KVH_RND": "0.372"})
    monkeypatch.setattr(mod, "SINK", sink)
    monkeypatch.setattr(mod, "TAIL", tail)
    for key in ("KVH_NORM_K", "KVH_NORM_V"):
        monkeypatch.setenv(key, "0")
    enc = mod.KVCompressor(None, None)
    assert enc.norm == modes
    kv = make_kv(n, seed=7, l=L, h=H, d=D)
    scores = torch.randn(L, H, n, generator=torch.Generator().manual_seed(8))
    scores[0, 0] -= 100
    baseline = mod.KVCompressor(None, None)
    baseline.norm = ("0", "0")
    plain = baseline.decompress(run(baseline, kv, scores))

    log_file = tmp_path / "norm.jsonl"
    enc.log = str(log_file)
    before, after = [], []
    restore = enc._restore_norm

    def capture(raw, *args):
        before.append(raw.clone())
        count = restore(raw, *args)
        after.append(raw.clone())
        return count

    monkeypatch.setattr(enc, "_restore_norm", capture)
    obj = run(enc, kv, scores)
    decoded = mod.KVCompressor(None, None).decompress(obj)
    mask = mod.unpack_mask(obj["mask"], L * H if unit == "head" else L, n - sink)
    mask = mask.view(L, -1, n - sink).expand(-1, H, -1)
    cos, sin = ref.rope_cos_sin(n, D, "cpu")
    offset = [0, 0]
    expected_rms_bytes = 0
    for l, pair in enumerate(kv):
        assert torch.equal(plain[l][2], decoded[l][2])
        for j, tensor in enumerate(pair):
            orig = tensor[0].float().transpose(0, 1)
            if j == 0:
                orig = ref.rope(orig, cos, sin, inverse=True)
            assert torch.equal(plain[l][j][:, :, :sink], decoded[l][j][:, :, :sink])
            base = before[l * 2 + j]
            corrected = after[l * 2 + j]
            stream = obj["norm"][j]
            assert stream.dtype == (torch.int8 if modes[j] == "row" else torch.float16)
            counts = mask[l].sum(1).tolist()
            body_rows = sum(m - tail for m in counts)
            if modes[j] == "row":
                codes = stream[offset[j]:offset[j] + body_rows]
                offset[j] += body_rows
                if unit == "layer":
                    codes = codes.view(-1, H).T
                else:
                    codes = codes.split([m - tail for m in counts])
            else:
                gains = stream[offset[j]:offset[j] + H]
                offset[j] += H
            start = 0
            for h, count in enumerate(counts):
                pos = sink + mask[l, h].nonzero().flatten()
                m = count - tail
                sl = slice(start, start + count) if unit == "head" else slice(0, count)
                col = 0 if unit == "head" else h
                raw = base[sl, col]
                out = corrected[sl, col]
                true = orig[pos[:m], h]
                if modes[j] == "head":
                    expected = (true.square().sum() / raw[:m].square().sum()).sqrt().half() if m else 1.
                    assert gains[h] == expected
                    assert torch.equal(out[:m], raw[:m] * gains[h].float())
                else:
                    mean, scale = obj["mu"][l, j, h].float(), obj["s"][l, j, h].float()
                    reference = (mean.square().sum() + D * scale.square()).sqrt()
                    target = reference * 2**(codes[h].float() / 16)
                    torch.testing.assert_close(out[:m].norm(dim=-1), target, rtol=3e-7, atol=0)
                    assert torch.all((target / true.norm(dim=-1)).log2().abs() <= 1 / 32 + 1e-6)
                assert torch.equal(out[m:], raw[m:])
                expected = ref.rope(out, cos[pos, 0], sin[pos, 0]) if j == 0 else out
                actual = decoded[l][j][0, h, sink:sink + count]
                assert torch.equal(actual, expected.bfloat16())
                assert torch.equal(actual[m:], plain[l][j][0, h, sink + m:sink + count])
                start += count
            transform_rows = sum(counts) if unit == "head" else counts[0]
            rms_tail = H * tail if unit == "head" else tail
            expected_rms_bytes += rms_tail if modes[j] == "row" else transform_rows
    assert offset == [t.numel() for t in obj["norm"]]
    if rownorm:
        assert obj["rn"].numel() == expected_rms_bytes
    else:
        assert obj["rn"] is None
    stats = json.loads(log_file.read_text())
    assert stats["norm_bytes"] == sum(t.numel() * t.element_size() for t in obj["norm"])
    assert stats["norm_checked_kv"] == [offset[j] if m == "row" else 0 for j, m in enumerate(modes)]


def test_zero_reconstruction_and_zero_target(tmp_path, monkeypatch, capsys):
    mod, _ = packed(tmp_path, "head", {"KVH_NORM_V": "row", "KVH_STEP_V": "100"})
    monkeypatch.setattr(mod, "TAIL", 2)
    n = mod.SINK + 8
    v = torch.ones(1, H, n, D)
    v[:, :, 1::2] = -1
    v[:, :, mod.SINK:mod.SINK + 2] = 0
    kv = [(torch.zeros_like(v), v) for _ in range(L)]
    enc = mod.KVCompressor(None, None)
    enc.log = str(tmp_path / "zeros.jsonl")
    obj = run(enc, kv, torch.zeros(L, H, n))
    assert obj["norm"][0] is None
    codes = obj["norm"][1]
    assert (codes == -128).sum() == 2 * L * H
    assert codes.numel() == 6 * L * H
    out = mod.KVCompressor(None, None).decompress(obj)
    for layer in out:
        assert torch.count_nonzero(layer[1][:, :, mod.SINK:-2]) == 0
    stats = json.loads((tmp_path / "zeros.jsonl").read_text())
    assert stats["norm_zero_kv"] == stats["norm_checked_kv"] == [0, 6 * L * H]
    assert f"norm_zero_kv={[0, 6 * L * H]}" in capsys.readouterr().out


def test_all_tail_has_no_norm_payload(tmp_path):
    mod, _ = packed(tmp_path, "head", {"KVH_NORM_K": "row", "KVH_NORM_V": "head", "KVH_ROWNORM": "1"})
    enc = mod.KVCompressor(None, None)
    kv = make_kv(16, l=L, h=H, d=D)
    scores = torch.zeros(L, H, 16)
    obj = run(enc, kv, scores)
    enc.norm = ("0", "0")
    same(obj, run(enc, kv, scores))
