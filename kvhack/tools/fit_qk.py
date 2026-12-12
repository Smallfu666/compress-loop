"""Fit u = 1 / w^2 of Qwen3's per-layer key RMSNorm from calibration keys, for v10's KVH_QK.  On a GPU node:

    python tools/fit_qk.py --out qk.pt

Every pre-RoPE key row k (after k_norm, before RoPE) has mean(k^2 * u) = 1 up to the norm's eps, so u is the
least-squares solution of (k^2) u = dim over many rows. The keys come from prefilling public WikiText-103 (fit_basis.py's
first source; never RULER, MRCR or LongBench); the module weights are not read.
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solutions.v10 import rope, rope_cos_sin  # noqa: E402  the decoder de-rotates with the same two
from tools.fit_basis import FILES, MODEL, MREV, cache_kv, texts  # noqa: E402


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
    u = torch.linalg.solve(gram, rhs.unsqueeze(-1)).squeeze(-1)
    err = torch.stack([(x @ ul / x.shape[1]).sub(1).abs() for x, ul in zip(held, u)])
    print(f"held-out |mean(k^2 u) - 1|: median {err.median():.2e} p99 {err.quantile(0.99):.2e} max {err.max():.2e}; "
          f"u min {u.min():.3g} max {u.max():.3g}")
    if not (u.isfinite() & (u > 0)).all():
        raise SystemExit("fitted u is not finite and positive")
    torch.save({"u": u.float().cpu()}, args.out)


if __name__ == "__main__":
    main()
