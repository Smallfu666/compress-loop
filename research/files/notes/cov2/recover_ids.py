"""COV2 step 1 (3060, CPU): recover the 4096 token ids behind captured/generic4k.pt.

Layer-0 K is a per-token function of the id (de-RoPE it and the context cancels), so matching the 4096
captured rows against the whole vocabulary recovers the ids exactly.  Writes out/cov2/ids.npy plus the
layer-0 KVzap scores, which need no forward pass at all: h_0 = input_layernorm(embed(id)).
"""
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "kvhack", "solutions"))
from v10 import rope, rope_cos_sin  # noqa: E402

CAP = os.path.expanduser("~/tmp/compress-hackathon-prep/kv1211/autocache-search/captured/generic4k.pt")
ASSETS = os.path.expanduser("~/tmp/compress-hackathon-prep/kv1211/autocache-search/captured/assets_kvzap.pt")
MODEL = os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3-8B")
OUT = os.path.join(ROOT, "out", "cov2")
N_CTX, N_HEAD, DIM = 4096, 8, 128
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def shard1():
    for snap in os.listdir(os.path.join(MODEL, "snapshots")):
        p = os.path.join(MODEL, "snapshots", snap, "model-00001-of-00005.safetensors")
        if os.path.exists(p):
            return p
    raise SystemExit("Qwen3-8B shard 1 not found")


def rms(x, w, eps=1e-6):
    return x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def main():
    os.makedirs(OUT, exist_ok=True)
    from safetensors import safe_open

    with safe_open(shard1(), framework="pt") as f:
        emb = f.get_tensor("model.embed_tokens.weight").float()
        ln = f.get_tensor("model.layers.0.input_layernorm.weight").float()
        wk = f.get_tensor("model.layers.0.self_attn.k_proj.weight").float()
        kn = f.get_tensor("model.layers.0.self_attn.k_norm.weight").float()
    log("shard pieces loaded", tuple(emb.shape))

    cap = torch.load(CAP, map_location="cpu", weights_only=False)
    k0 = cap["layers"][0][0][0].float()  # [H, n, D]
    cos, sin = rope_cos_sin(N_CTX, DIM, "cpu")
    kd = rope(k0.permute(1, 0, 2).contiguous(), cos, sin, inverse=True)  # [n, H, D]

    wk0 = wk.view(N_HEAD, DIM, 4096)[0]
    target = kd[:, 0, :]
    tn = (target ** 2).sum(1)
    best_d = torch.full((N_CTX,), float("inf"))
    best_i = torch.zeros(N_CTX, dtype=torch.long)
    for a in range(0, emb.shape[0], 16384):
        h = rms(emb[a:a + 16384], ln)
        kp = rms(h @ wk0.T, kn)
        d = tn[None, :] + (kp ** 2).sum(1)[:, None] - 2.0 * (kp @ target.T)
        m, idx = d.min(0)
        better = m < best_d
        best_d = torch.where(better, m, best_d)
        best_i = torch.where(better, idx + a, best_i)
        del h, kp, d
    ids = best_i

    h = rms(emb[ids], ln)
    kfull = rms((h @ wk.T).view(N_CTX, N_HEAD, DIM), kn)
    rel = ((kfull - kd).pow(2).sum(-1).sqrt() / kd.pow(2).sum(-1).sqrt().clamp_min(1e-9))
    log("ids recovered, unique", int(ids.unique().numel()), "median rel err", float(rel.median()))

    a = torch.load(ASSETS, map_location="cpu", weights_only=False)
    w, b = a["w"], a["b"]
    # the deployed path: bf16 matmul, widened afterwards (v16.observe_prefill)
    s0 = torch.nn.functional.linear(h.to(torch.bfloat16), w[0].to(torch.bfloat16),
                                   b[0].to(torch.bfloat16)).float()  # [n, H]
    np.save(os.path.join(OUT, "ids.npy"), ids.numpy().astype(np.int64))
    np.save(os.path.join(OUT, "scores_layer0.npy"), s0.T.contiguous().numpy())  # [H, n]
    json.dump({
        "capture": CAP, "assets": ASSETS, "assets_source": a.get("source"),
        "n": N_CTX, "unique_ids": int(ids.unique().numel()),
        "match_median_rel_err": float(rel.median()), "match_max_rel_err": float(rel.max()),
        "bf16_floor": float(2 ** -8), "seconds": time.time() - T0,
        "layer0_score": {"mean": float(s0.mean()), "std": float(s0.std()),
                         "min": float(s0.min()), "max": float(s0.max())},
    }, open(os.path.join(OUT, "recover.json"), "w"), indent=1)
    log("wrote", OUT)


if __name__ == "__main__":
    main()
