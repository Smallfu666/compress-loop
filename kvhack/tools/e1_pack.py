"""Pack a fitted global basis into the two E1 arms and measure what the stored bytes actually cost.

    python tools/e1_pack.py --basis basis_e1.pt --out-dir out --json out/e1_assets.json

Arm A: rank 1400, int8, one scale per direction.  Arm B: rank 2250, 4-bit packed, one scale per direction.
The levels are Lloyd-Max points fitted on the normalised basis entries at pack time and stored, so the decoder
reconstructs with the same table the encoder used; nothing is re-orthonormalised (unlike lr0.KVH_BQ, which
rounds, then throws the rounded basis away and uses a QR of it).
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from solutions.e1 import unpack_basis  # noqa: E402


def lloyd_max(x, bits, iters=60):
    """1-D Lloyd-Max centroids for x, ascending.  Deterministic: equal-mass init, no random start."""
    k = 2 ** bits
    e = torch.quantile(x, torch.linspace(0, 1, k + 1, dtype=torch.float32))
    c = (e[:-1] + e[1:]) / 2
    for _ in range(iters):
        idx = torch.bucketize(x, (c[:-1] + c[1:]) / 2)
        for j in range(k):
            m = idx == j
            if bool(m.any()):
                c[j] = x[m].mean()
    return c


def pack(basis, bits, rank):
    """basis [D, R] float -> assets dict for the top `rank` directions, plus the quantiser's own error."""
    b = basis[:, :rank].float().contiguous()
    if bits == 8:  # one step per direction, from that direction's largest entry
        sc = b.abs().amax(0).clamp_min(1e-12) / 127
        q = (b / sc[None, :]).round().clamp(-127, 127).to(torch.int8)
        levels = None
    elif bits == 4:  # one scale per direction (its RMS), one Lloyd-Max table fitted on the pooled entries
        sc = b.pow(2).mean(0).sqrt().clamp_min(1e-12)
        u = b / sc[None, :]
        sub = u.reshape(-1)[::max(1, u.numel() // 2_000_000)]
        levels = lloyd_max(sub, 4)
        idx = torch.bucketize(u.contiguous(), (levels[:-1] + levels[1:]) / 2).to(torch.uint8)
        hi, lo = idx[:, 1::2], idx[:, 0::2]
        q = ((hi << 4) | lo).contiguous()
    else:
        raise ValueError(bits)
    a = dict(q=q, scale=sc.half(), bits=bits, rank=rank,
             layers=36, heads=8, dim=128)
    if levels is not None:
        a["levels"] = levels.float()
    w = unpack_basis(a)  # exactly what the codec will hold
    rel = (w - b).pow(2).sum() / b.pow(2).sum()
    return a, dict(rank=rank, bits=bits, rel_basis_error=float(rel),
                   bytes=int(sum(v.numel() * v.element_size() for v in a.values() if torch.is_tensor(v))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--basis", required=True)
    ap.add_argument("--out-dir", default="out")
    ap.add_argument("--json", default="")
    ap.add_argument("--a-rank", type=int, default=1400)
    ap.add_argument("--b-rank", type=int, default=2250)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    d = torch.load(a.basis, map_location="cpu")
    basis = d["basis"].float() if "basis" in d else d.float()
    print(f"fitted basis {tuple(basis.shape)} from {a.basis}", flush=True)
    out = {"source": a.basis, "shape": list(basis.shape), "arms": {}}
    for name, bits, rank in (("A", 8, a.a_rank), ("B", 4, a.b_rank)):
        assets, info = pack(basis, bits, rank)
        path = os.path.join(a.out_dir, f"assets_e1{name.lower()}.pt")
        torch.save(assets, path)
        info["file"] = path
        info["file_bytes"] = os.path.getsize(path)
        info["MiB"] = round(os.path.getsize(path) / 2**20, 2)
        assert info["file_bytes"] <= 100 * 2**20, f"arm {name} assets over 100 MiB"
        out["arms"][name] = info
        print(f"arm {name}: rank {rank} {bits}-bit  {info['MiB']} MiB  "
              f"stored-basis rel error {info['rel_basis_error']:.3e}", flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
