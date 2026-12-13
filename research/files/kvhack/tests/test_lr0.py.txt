"""CPU contract for solutions/lr0.py: python -m pytest tests/test_lr0.py -q"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import solutions.lr0 as lr0  # noqa: E402
import tools.fit_basis as fit  # noqa: E402

L, H, D, R, N = 2, 2, 8, 4, 64


def synthetic(rank=R, n=N, seed=0):
    """KV whose standardized joined rows are exactly `rank`-dimensional, plus the basis that spans them."""
    g = torch.Generator().manual_seed(seed)
    u = torch.randn(n, rank, generator=g)
    u = u - u.mean(0, keepdim=True)  # the codec centers over tokens, so the shared coefficients must be centered
    cos, sin = lr0.rope_cos_sin(n, D, "cpu")
    kv, blocks = [], []
    for layer in range(L):
        bk = torch.randn(H * D, rank, generator=g) * torch.linspace(1, 0.3, rank)
        bv = torch.randn(H * D, rank, generator=g) * torch.linspace(1, 0.3, rank)
        # The empirical RMS of each layer's centered block scales its slice of the joined row.
        sk = (u @ bk.T).pow(2).mean().sqrt()
        sv = (u @ bv.T).pow(2).mean().sqrt()
        blocks += [bk / sk, bv / sv]
        mk = torch.randn(H * D, generator=g) * 2
        mv = torch.randn(H * D, generator=g) * 2
        k = (mk + 3.0 * sk * (u @ (bk / sk).T)).reshape(n, H, D)
        v = (mv + 5.0 * sv * (u @ (bv / sv).T)).reshape(n, H, D)
        kv.append((lr0.rope(k, cos, sin).transpose(0, 1)[None].bfloat16(), v.transpose(0, 1)[None].bfloat16()))
    basis, _ = torch.linalg.qr(torch.cat(blocks, 0))
    return kv, basis


def write_basis(tmp_path, basis, monkeypatch, **env):
    path = tmp_path / "basis.pt"
    torch.save({"basis": basis.half(), "layers": L, "heads": H, "dim": D}, path)
    monkeypatch.setenv("KVH_BASIS", str(path))
    for k, v in {"KVH_HEAD": 0, **env}.items():
        monkeypatch.setenv(k, str(v))
    return lr0.KVCompressor(None, None)


def rel_err(out, kv):
    num = sum((o[0].float() - k.float()).pow(2).sum() + (o[1].float() - v.float()).pow(2).sum()
              for o, (k, v) in zip(out, kv))
    den = sum(k.float().pow(2).sum() + v.float().pow(2).sum() for k, v in kv)
    return float(num / den)




def test_rope_round_trip():
    torch.manual_seed(0)
    x = torch.randn(H, 37, 128)
    cos, sin = lr0.rope_cos_sin(37, 128, "cpu")
    x = x.transpose(0, 1)  # [tokens, heads, dim]: the layout every call site uses
    y = lr0.rope(x, cos, sin)
    assert (lr0.rope(y, cos, sin, inverse=True) - x).abs().max() < 1e-3
    assert (y - x).abs().max() > 1e-2, "the rotation must actually move the vectors"
    # RoPE is a rotation: norms survive, so a key-norm restoration cannot see it.
    assert (y.norm(dim=-1) - x.norm(dim=-1)).abs().max() < 1e-3


def test_low_rank_restore(tmp_path, monkeypatch):
    kv, basis = synthetic()
    comp = write_basis(tmp_path, basis, monkeypatch, KVH_RANK=R)
    out = comp.decompress(comp.compress(kv, None, {}))
    assert len(out) == L and out[0][0].shape == (1, H, N, D)
    assert rel_err(out, kv) < 1e-2

    # With half the rank the same data cannot be restored: the measurement is not trivially zero.
    comp2 = write_basis(tmp_path, basis, monkeypatch, KVH_RANK=R // 2)
    assert rel_err(comp2.decompress(comp2.compress(kv, None, {})), kv) > 5e-2


def test_patch_keeps_original_tokens(tmp_path, monkeypatch):
    kv, basis = synthetic()
    comp = write_basis(tmp_path, basis, monkeypatch, KVH_RANK=R // 2, KVH_PATCH=20)
    c = comp.compress(kv, None, {})
    idx = c["patch"]["idx"]
    assert idx.numel() == round(0.2 * N)
    out = comp.decompress(c)
    for layer, (k, v) in enumerate(kv):
        assert torch.equal(out[layer][0][0][:, idx], k[0][:, idx])
        assert torch.equal(out[layer][1][0][:, idx], v[0][:, idx])


def test_head_and_tail_are_exact_and_left_out_of_the_statistics(tmp_path, monkeypatch):
    kv, basis = synthetic()
    spiked = [(k.clone(), v.clone()) for k, v in kv]
    for k, v in spiked:
        k[0, :, :2] *= 50  # a sink-like first token must not move the mean or the scale of the rest
        v[0, :, -3:] *= 50
    comp = write_basis(tmp_path, basis, monkeypatch, KVH_RANK=R, KVH_HEAD=2, KVH_TAIL=3)
    c = comp.compress(spiked, None, {})
    assert c["patch"]["idx"].tolist() == [0, 1, N - 3, N - 2, N - 1]
    out = comp.decompress(c)
    for o, (k, v) in zip(out, spiked):
        assert torch.equal(o[0][0, :, :2], k[0, :, :2]) and torch.equal(o[1][0, :, -3:], v[0, :, -3:])
    assert rel_err(out, spiked) < 1e-2


def test_passthrough_control_and_own_basis(tmp_path, monkeypatch):
    kv, basis = synthetic()
    comp = write_basis(tmp_path, basis, monkeypatch, KVH_PASS=1)
    assert rel_err(comp.decompress(comp.compress(kv, None, {})), kv) < 1e-3
    monkeypatch.setenv("KVH_PASS", "0")
    comp = write_basis(tmp_path, basis, monkeypatch, KVH_OWN=1, KVH_RANK=R)
    assert rel_err(comp.decompress(comp.compress(kv, None, {})), kv) < 1e-2


def test_rounded_basis_and_rounded_coefficients(tmp_path, monkeypatch):
    kv, basis = synthetic()
    log = tmp_path / "log.jsonl"
    comp = write_basis(tmp_path, basis, monkeypatch, KVH_RANK=R, KVH_BQ=8, KVH_CQ=0.05, KVH_LOG=log)
    c = comp.compress(kv, None, {})
    assert c["q"].dtype == torch.int16 and "coef" not in c
    assert rel_err(comp.decompress(c), kv) < 2e-2
    row = json.loads(log.read_text())
    assert row["kept_k"] > 0.98 and row["kept_v"] > 0.98 and 2 < row["coef_bits"] < 16
    b = comp._device_basis(torch.device("cpu"))
    assert (b.T @ b - torch.eye(R)).abs().max() < 1e-4


def test_rsvd_subspace_matches_full_svd():
    g = torch.Generator().manual_seed(0)
    u = torch.linalg.qr(torch.randn(120, 40, generator=g))[0]
    v = torch.linalg.qr(torch.randn(40, 40, generator=g))[0]
    x = (u * torch.logspace(0, -4, 40)) @ v.T
    for name, fn in (("lr0", lr0.rsvd), ("fit_basis", fit.rsvd)):
        basis, svals = fn(x.half(), 8, seed=1)
        _, s, vh = torch.linalg.svd(x, full_matrices=False)
        proj = basis[:, :8] @ basis[:, :8].T
        ref = vh[:8].T @ vh[:8]
        assert (proj - ref).abs().max() < 1e-2, name
        assert (svals[:8] - s[:8]).abs().max() < 1e-2 * s[0], name
