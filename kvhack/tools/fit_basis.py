"""Fit the shared low-rank basis that solutions/lr0.py projects onto.  Run once on a GPU node:

    python tools/fit_basis.py --out basis.pt

Basis rows are layer-major: for each layer the 8x128 keys, then the 8x128 values, so a row has
36*2048 = 73,728 numbers.  Each segment's K and V are centered and scaled per layer before joining,
which is what lets one basis describe every layer.  Only public text is used, never RULER/MRCR/LongBench.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solutions.lr0 import rope, rope_cos_sin, rsvd  # noqa: E402  the codec must use the same two

REV = {
    "Salesforce/wikitext": "b08601e04326c79dfdd32d625aee71d232d685c3",
    "HuggingFaceFW/fineweb-edu": "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9",
    "HuggingFaceH4/ultrachat_200k": "8049631c405ae6576f93f445c6b8166f76f5505a",
}
FILES = [
    ("Salesforce/wikitext", "wikitext-103-raw-v1/train-00000-of-00002.parquet", "text"),
    ("HuggingFaceFW/fineweb-edu", "data/CC-MAIN-2013-20/train-00000-of-00014.parquet", "text"),
    ("HuggingFaceH4/ultrachat_200k", "data/train_gen-00000-of-00003-a6c9fb894be3e50b.parquet", None),
]
MODEL = "Qwen/Qwen3-8B"
MREV = "b968826d9c46dd6066d109eabc6255188de91218"


def segments(repo, path, col, tok, budget, rng, lo=4096, hi=16384):
    """Yield (token_ids, sampled_positions) from one source until `budget` tokens are sampled."""
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    f = hf_hub_download(repo, path, repo_type="dataset", revision=REV[repo])
    buf, left = [], budget
    for batch in pq.ParquetFile(f).iter_batches(batch_size=8):
        for row in batch.to_pylist():
            if col is None:
                msgs = [{"role": m["role"], "content": m["content"]} for m in row["messages"]]
            else:
                msgs = [{"role": "user", "content": row[col] or " "}]
            try:
                text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                               enable_thinking=False)
            except TypeError:  # templates without the Qwen3-only kwarg
                text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            buf += tok(text, add_special_tokens=False).input_ids
            while len(buf) >= hi and left > 0:
                n = int(rng.integers(lo, hi + 1))
                seg, buf[:] = buf[:n], buf[n:]
                k = min(n, left)
                left -= k
                yield seg, rng.choice(n, size=k, replace=False)
                if left <= 0:
                    return


def plan(tok, tokens, seed):
    rng = np.random.default_rng(seed)
    per = tokens // len(FILES)
    out = []
    for repo, path, col in FILES:
        out += list(segments(repo, path, col, tok, per, rng))
    return out


def cache_kv(cache):
    if hasattr(cache, "layers"):
        return [(layer.keys, layer.values) for layer in cache.layers]
    return list(cache)


def build(segs, model, tok, unrope, cap_fit, cap_hold, layers, heads, dim):
    """Prefill every segment, standardize, join; returns fit rows, holdout rows and the key-norm CV."""
    from transformers import DynamicCache

    D, hd = 2 * layers * heads * dim, heads * dim
    x = torch.empty(cap_fit, D, dtype=torch.float16, device="cuda")
    xh = torch.empty(cap_hold, D, dtype=torch.float16, device="cuda")
    nf = nh = 0
    cv = torch.zeros(layers, heads)
    for ids, keep in segs:
        n = len(ids)
        cos, sin = rope_cos_sin(n, dim, "cuda")
        cache = DynamicCache()
        with torch.no_grad():
            model.model(input_ids=torch.tensor([ids], device="cuda"), past_key_values=cache, use_cache=True)
        rows = torch.empty(n, D, dtype=torch.float16, device="cuda")
        for l, (K, V) in enumerate(cache_kv(cache)):
            k = K[0].float().transpose(0, 1)  # [tokens, heads, dim]
            nrm = k.norm(dim=-1)  # a rotation does not change it, so this is the pre-RoPE norm too
            cv[l] += nrm.std(0) / nrm.mean(0)
            if unrope:
                k = rope(k, cos, sin, inverse=True)
            v = V[0].float().transpose(0, 1)
            mk, mv = k.mean(0), v.mean(0)
            k, v = k - mk, v - mv
            rk, rv = k.pow(2).mean().sqrt().clamp_min(1e-8), v.pow(2).mean().sqrt().clamp_min(1e-8)
            rows[:, l * 2 * hd:(l + 1) * 2 * hd] = torch.cat(
                [(k / rk).reshape(-1, hd), (v / rv).reshape(-1, hd)], 1).half()
        del cache
        h = max(0, min(round(0.1 * keep.size), cap_hold - nh))
        f = max(0, min(keep.size - h, cap_fit - nf))
        xh[nh:nh + h] = rows[keep[:h]]
        x[nf:nf + f] = rows[keep[h:h + f]]
        nh, nf = nh + h, nf + f
        del rows
    return x[:nf], xh[:nh], cv / max(1, len(segs))


def resid(xh, coef, basis, idx, r, rows=2048):
    """Fraction of the energy of block `idx` that rank r does not explain."""
    sub = basis[idx, :r]
    num = tot = 0.0
    for a in range(0, xh.shape[0], rows):
        ref = xh[a:a + rows][:, idx].float()
        num += (ref - coef[a:a + rows] @ sub.T).pow(2).sum().item()
        tot += ref.pow(2).sum().item()
    return num / tot


def report(xh, basis, layers, heads, dim, ranks, rows=2048):
    hd = heads * dim
    kidx = torch.cat([torch.arange(l * 2 * hd, l * 2 * hd + hd, device=xh.device) for l in range(layers)])
    vidx = kidx + hd
    tot = {k: xh[:, i].float().pow(2).sum().item() for k, i in (("K", kidx), ("V", vidx))}
    out = {"share": {k: v / (tot["K"] + tot["V"]) for k, v in tot.items()}, "kept": {}}
    for r in ranks:
        r = min(r, basis.shape[1])
        coef = torch.zeros(xh.shape[0], r, dtype=torch.float32, device=xh.device)
        for a in range(0, xh.shape[0], rows):
            coef[a:a + rows] = xh[a:a + rows].float() @ basis[:, :r]
        out["kept"][r] = {k: 1.0 - resid(xh, coef, basis, i, r) for k, i in (("K", kidx), ("V", vidx))}
        del coef
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="basis.pt")
    ap.add_argument("--dump", default="", help="also write the printed measurements as json here")
    ap.add_argument("--tokens", type=int, default=150_000)
    ap.add_argument("--rank", type=int, default=2800)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--revision", default=MREV)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    kw = dict(revision=args.revision, device_map="cuda", attn_implementation="sdpa")
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, **kw)
    except TypeError:  # transformers before 4.56 names the kwarg torch_dtype
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, **kw)
    model.eval()
    cfg = model.config
    layers, heads, dim = cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim

    segs = plan(tok, args.tokens, args.seed)
    total = sum(int(keep.size) for _, keep in segs)
    hold = round(0.1 * total)
    print(f"{len(segs)} segments, {total} sampled tokens ({total - hold} fit / {hold} held out)")

    saved = {}
    for unrope in (True, False):
        name = "no-rope-removal" if unrope else "keep-rope"
        x, xh, cv = build(segs, model, tok, unrope, total - hold, hold, layers, heads, dim)
        basis, svals = rsvd(x, args.rank, seed=args.seed)
        rep = report(xh, basis, layers, heads, dim, [256, 700, 1400, 2800])
        print(f"\n[{name}] key-norm CV mean {cv.mean():.3f} (min {cv.min():.3f}, max {cv.max():.3f})")
        print(f"  energy share  K {rep['share']['K']:.4f}  V {rep['share']['V']:.4f}")
        for r, v in rep["kept"].items():
            print(f"  rank {r:5d}  energy kept  K {v['K']:.4f}  V {v['V']:.4f}"
                  f"   residual  K {1 - v['K']:.4f}  V {1 - v['V']:.4f}")
        saved[name] = dict(cv=cv.tolist(), share=rep["share"], kept=rep["kept"], svals=svals[:8].tolist())
        if unrope:
            torch.save(dict(basis=basis.half(), svals=svals, layers=layers, heads=heads, dim=dim,
                            rank=int(basis.shape[1]), seed=args.seed, tokens=dict(fit=int(x.shape[0]),
                            holdout=int(xh.shape[0])), revision=dict(model=args.revision, data=REV),
                            report=saved[name]), args.out)
            print(f"  wrote {args.out} ({basis.shape[1]} directions)")
        del x, xh
        torch.cuda.empty_cache()
    if args.dump:
        Path(args.dump).write_text(json.dumps(saved, indent=1))


if __name__ == "__main__":
    main()
