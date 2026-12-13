"""Fit u = 1 / w^2 of Qwen3's per-layer key RMSNorm from calibration keys, for v10's KVH_QK.  On a GPU node:

    python tools/fit_qk.py --out qk.pt

Every pre-RoPE key row k (after k_norm, before RoPE) has mean(k^2 * u) = 1 up to the norm's eps, so u is the
least-squares solution of (k^2) u = dim over many rows. About 5% of Qwen3-8B's key channels have a near-zero norm
weight: they carry almost nothing in k, so their share of the constraint is unobservable. Those channels get u = 0
(found from the data as channels whose key RMS is under DEAD x the layer's median) and the fit on the rest absorbs
their average share; the held-out error printed at the end is the precision the decoder can expect. The keys come from prefilling public WikiText-103 (fit_basis.py's
first source; never RULER, MRCR or LongBench); the module weights are not read.
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solutions.v10 import rope, rope_cos_sin  # noqa: E402  the decoder de-rotates with the same two
from tools.fit_basis import FILES, MODEL, MREV, cache_kv, texts  # noqa: E402

DEAD = 0.05


def solve(gram, rhs, alive):
    # Least squares on the live channels, dropping any that come out non-positive until none do.
    u = torch.zeros_like(rhs)
    live = alive.clone()
    while live.any():
        idx = live.nonzero().flatten()
        sub = torch.linalg.solve(gram[idx][:, idx], rhs[idx])
        if (sub > 0).all():
            u[idx] = sub
            break
        live[idx[sub <= 0]] = False
    return u


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--segments", type=int, default=6, help="calibration segments, the last one held out")
    p.add_argument("--length", type=int, default=6144, help="context tokens per segment")
    args = p.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

    tok = AutoTokenizer.from_pretrained(MODEL, revision=MREV)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=MREV, dtype=torch.bfloat16, device_map="cuda",
                                                 attn_implementation="sdpa")
    msgs = [{"role": "user", "content": "\u2063"}]
    prefix = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                     enable_thinking=False).split("\u2063")[0]
    pre, buf, segs = tok(prefix, add_special_tokens=False).input_ids, [], []
    for text in texts(*FILES[0]):
        buf += tok(text, add_special_tokens=False).input_ids
        if len(buf) >= args.length:
            segs.append((pre + buf[:args.length], None))
            buf = []
            if len(segs) == args.segments:
                break
    gram = rhs = None
    held = []
    for i, (ids, _) in enumerate(segs):
        cache = DynamicCache()
        with torch.no_grad():
            model.model(input_ids=torch.tensor([ids], device="cuda"), past_key_values=cache, use_cache=True)
        cos, sin = rope_cos_sin(len(ids), model.config.head_dim, "cuda")
        sq = [rope(K[0].float().transpose(0, 1), cos, sin, inverse=True).square().flatten(0, 1).double()
              for K, _ in cache_kv(cache)]  # per layer [tokens * heads, dim]
        del cache
        if i == len(segs) - 1:
            held = sq
            break
        g = torch.stack([x.T @ x for x in sq])
        r = torch.stack([x.sum(0) * x.shape[1] for x in sq])
        gram, rhs = (g, r) if gram is None else (gram + g, rhs + r)
    power = gram.diagonal(dim1=1, dim2=2).sqrt()  # [layers, dim], RMS of k^2 per channel up to a constant
    alive = power.sqrt() >= DEAD * power.sqrt().median(1, keepdim=True).values
    u = torch.stack([solve(g, r, a) for g, r, a in zip(gram, rhs, alive)])
    print(f"channels with u = 0 per layer: {(u == 0).sum(1).tolist()}")
    err = torch.stack([(x @ ul / x.shape[1]).sub(1).abs() for x, ul in zip(held, u)])
    print(f"held-out |mean(k^2 u) - 1|: median {err.median():.2e} p99 {err.quantile(0.99):.2e} max {err.max():.2e}; "
          f"u min {u.min():.3g} max {u.max():.3g}")
    if not (u.isfinite() & (u >= 0)).all() or ((u > 0).sum(1) < u.shape[1] // 2).any():
        raise SystemExit("fitted u is not finite and non-negative on most channels")
    torch.save({"u": u.float().cpu()}, args.out)


if __name__ == "__main__":
    main()
