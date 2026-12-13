import io

import pytest
import torch

from test_v10_golden import make_kv, ref
from test_v10_rdq import D, H, L, packed


def run(enc, kv, scores):
    enc.seen = dict(enumerate(scores))
    stream = io.BytesIO()
    torch.save(enc.compress(kv, None, {}), stream)
    return stream.getvalue()


@pytest.mark.parametrize("alpha", [1.0, 0.5])
def test_qk_is_decoder_only_and_scales_k_rows(tmp_path, monkeypatch, alpha):
    n, sink, tail = 60, 2, 6
    mod, _ = packed(tmp_path, "head", {"KVH_KEEP": "0.48", "KVH_STEP_K": "1.6", "KVH_STEP_V": "2.5"})
    monkeypatch.setattr(mod, "SINK", sink)
    monkeypatch.setattr(mod, "TAIL", tail)
    kv = make_kv(n, seed=3, l=L, h=H, d=D)
    scores = torch.randn(L, H, n, generator=torch.Generator().manual_seed(4))
    u = torch.rand(L, D, generator=torch.Generator().manual_seed(5)) + 0.5

    plain = mod.KVCompressor(None, None)
    qk = mod.KVCompressor(None, None)
    qk.qk, qk.qk_u = alpha, u
    blob = run(plain, kv, scores)
    assert run(qk, kv, scores) == blob  # the encoder never reads the gain
    obj = torch.load(io.BytesIO(blob), weights_only=True)
    a, b = plain.decompress(obj), qk.decompress(obj)
    cos, sin = ref.rope_cos_sin(n, D, "cpu")
    mask = mod.unpack_mask(obj["mask"], L * H, n - sink).view(L, H, n - sink)
    moved = 0
    for l in range(L):
        assert torch.equal(a[l][1], b[l][1]) and torch.equal(a[l][2], b[l][2])
        assert torch.equal(a[l][0][:, :, :sink], b[l][0][:, :, :sink])
        for h in range(H):
            # Kept rows sit packed after the sinks, each rotated at its original position.
            pos = sink + mask[l, h].nonzero().flatten()
            x = a[l][0][0, h, sink:sink + pos.numel()].float()
            y = b[l][0][0, h, sink:sink + pos.numel()].float()
            pre = ref.rope(x[:, None], cos[pos], sin[pos], inverse=True)[:, 0]
            gain = (pre.square() * u[l]).mean(-1).rsqrt().clamp(0.5, 2.0).pow(alpha)
            torch.testing.assert_close(y, x * gain[:, None], rtol=1e-2, atol=1e-3)
            moved = max(moved, float((gain - 1).abs().max()))
    assert moved > 1e-2  # the case exercises a real rescale


def test_pack_requires_and_embeds_u(tmp_path):
    with pytest.raises(SystemExit, match="KVH_QK needs --qk"):
        packed(tmp_path, "head", {"KVH_QK": "1"})
