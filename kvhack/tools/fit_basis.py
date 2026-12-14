"""Fit the shared low-rank basis that solutions/lr0.py projects onto.  Run once on a GPU node:

    python tools/fit_basis.py --out basis.pt --dump fit.json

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


DEV = "cuda" if torch.cuda.is_available() else "cpu"
HEAD = 4  # the template tokens at the start are sinks; lr0 stores them verbatim and so never projects them


def texts(repo, path, col):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    f = hf_hub_download(repo, path, repo_type="dataset", revision=REV[repo])
    for batch in pq.ParquetFile(f).iter_batches(batch_size=64, columns=[col or "messages"]):
        for row in batch.to_pylist():
            if col:
                yield row[col] or ""
            else:
                yield "\n\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in row["messages"]) + "\n\n"


def plan(tok, n_segs, per_seg, seed, lo=4096, hi=16384):
    """[(token_ids, sampled_positions)]: one user turn of running text per segment, like a contest context."""
    rng = np.random.default_rng(seed)
    msgs = [{"role": "user", "content": "\u2063"}]
    prefix = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                     enable_thinking=False).split("\u2063")[0]
    pre = tok(prefix, add_special_tokens=False).input_ids
    out = []
    for repo, path, col in FILES:
        buf, got = [], 0
        for text in texts(repo, path, col):
            buf += tok(text, add_special_tokens=False).input_ids
            while len(buf) >= hi and got < n_segs // len(FILES):
                n = int(rng.integers(lo, hi + 1)) - len(pre)
                seg, buf = pre + buf[:n], buf[n:]
                out.append((seg, HEAD + rng.choice(len(seg) - HEAD, size=per_seg, replace=False)))
                got += 1
            if got >= n_segs // len(FILES):
                break
    return out


def cache_kv(cache):
    if hasattr(cache, "layers"):
        return [(layer.keys, layer.values) for layer in cache.layers]
    return list(cache)


def build(segs, model, layers, heads, dim, hold_every=10):
    """Prefill every segment, standardize, join.  Returns {with/without RoPE removal: (fit rows, held-out rows)},
    the key-norm CV, and how far the de-rotated cached key is from the key before RoPE."""
    from transformers import DynamicCache

    D, hd = 2 * layers * heads * dim, heads * dim
    per = segs[0][1].size
    nh = len(range(hold_every - 1, len(segs), hold_every))
    if nh == 0:
        raise SystemExit(f"{len(segs)} segments leave nothing to hold out; use at least {hold_every}")
    x = {u: [torch.empty((len(segs) - nh) * per, D, dtype=torch.float16, device=DEV),
             torch.empty(nh * per, D, dtype=torch.float16, device=DEV), 0, 0] for u in (True, False)}
    cv = torch.zeros(layers, heads)
    grab = {}
    probe = model.model.layers[layers // 2].self_attn.k_norm.register_forward_hook(
        lambda mod, a, o: grab.__setitem__("k", o.detach()))
    rope_err = []
    for i, (ids, keep) in enumerate(segs):
        n = len(ids)
        cos, sin = rope_cos_sin(n, dim, DEV)
        cache = DynamicCache()
        with torch.no_grad():
            model.model(input_ids=torch.tensor([ids], device=DEV), past_key_values=cache, use_cache=True)
        rows = {u: torch.empty(per, D, dtype=torch.float16, device=DEV) for u in x}
        for l, (K, V) in enumerate(cache_kv(cache)):
            kr = K[0].float().transpose(0, 1)  # [tokens, heads, dim]
            nrm = kr[HEAD:].norm(dim=-1)  # a rotation does not change it, so this is the pre-RoPE norm too
            cv[l] += (nrm.std(0) / nrm.mean(0)).cpu()
            v = V[0].float().transpose(0, 1)[HEAD:]
            v = v - v.mean(0)
            v = v / v.pow(2).mean().sqrt().clamp_min(1e-8)
            for u in x:
                k = rope(kr, cos, sin, inverse=True) if u else kr
                if u and l == layers // 2:
                    ref = grab["k"][0].float()  # [tokens, heads, dim], after k_norm and before RoPE
                    rope_err.append(float((k - ref).norm() / ref.norm()))
                k = k[HEAD:] - k[HEAD:].mean(0)
                k = k / k.pow(2).mean().sqrt().clamp_min(1e-8)
                rows[u][:, l * 2 * hd:(l + 1) * 2 * hd] = torch.cat(
                    [k.reshape(-1, hd), v.reshape(-1, hd)], 1)[keep - HEAD].half()
        del cache
        held = i % hold_every == hold_every - 1
        for u, slot in x.items():
            at = slot[3] if held else slot[2]
            slot[1 if held else 0][at:at + per] = rows[u]
            slot[3 if held else 2] = at + per
        del rows
    probe.remove()
    return {u: (s[0], s[1]) for u, s in x.items()}, cv / len(segs), max(rope_err)


def block_spectra(x, xh, layers, hd, ranks=(32, 64, 128, 256)):
    """Per layer and kind: the held-out energy kept by that block's own top-m directions (fitted on x)."""
    out = {m: [] for m in ranks}
    for blk in range(2 * layers):
        s = slice(blk * hd, (blk + 1) * hd)
        a = x[:, s].float()
        _, vec = torch.linalg.eigh(a.T @ a)
        h = xh[:, s].float()
        c = (h @ vec.flip(1)).pow(2).sum(0).cumsum(0) / h.pow(2).sum()
        for m in ranks:
            out[m].append(float(c[m - 1]))
    return out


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
    ap.add_argument("--segments", type=int, default=120)
    ap.add_argument("--per-segment", type=int, default=2000)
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

    segs = plan(tok, args.segments, args.per_segment, args.seed)
    print(f"{len(segs)} segments of {min(len(s) for s, _ in segs)}-{max(len(s) for s, _ in segs)} tokens, "
          f"{args.per_segment} sampled tokens each; every 10th segment is held out whole", flush=True)
    data, cv, rope_err = build(segs, model, layers, heads, dim)
    del model
    torch.cuda.empty_cache()
    print(f"de-rotated cached key vs the key before RoPE: worst relative error {rope_err:.2e}")
    print(f"key-norm CV per layer and head: mean {cv.mean():.3f} (min {cv.min():.3f}, max {cv.max():.3f})")

    saved = {"rope_err": rope_err, "cv": cv.tolist()}
    for unrope in (True, False):
        name = "rope-removed" if unrope else "rope-kept"
        x, xh = data.pop(unrope)
        basis, svals = rsvd(x, args.rank, seed=args.seed)
        rep = report(xh, basis, layers, heads, dim, [256, 700, 1400, 2800])
        print(f"\n[{name}] fit {x.shape[0]} rows, held out {xh.shape[0]}")
        print(f"  energy share  K {rep['share']['K']:.4f}  V {rep['share']['V']:.4f}")
        for r, v in rep["kept"].items():
            print(f"  rank {r:5d}  held-out energy kept  K {v['K']:.4f}  V {v['V']:.4f}")
        saved[name] = dict(share=rep["share"], kept=rep["kept"], svals=svals.tolist())
        if unrope:
            saved["block"] = block_spectra(x, xh, layers, heads * dim)
            for m, v in saved["block"].items():
                k, vv = v[0::2], v[1::2]
                print(f"  per-block rank {m:4d}  held-out energy kept  K {sum(k) / layers:.4f}  V {sum(vv) / layers:.4f}")
            torch.save(dict(basis=basis.half(), svals=svals, layers=layers, heads=heads, dim=dim,
                            rank=int(basis.shape[1]), seed=args.seed, tokens=dict(fit=int(x.shape[0]),
                            holdout=int(xh.shape[0])), revision=dict(model=args.revision, data=REV),
                            report=saved[name]), args.out)
            print(f"  wrote {args.out} ({basis.shape[1]} directions)", flush=True)
        del x, xh, basis
        torch.cuda.empty_cache()
    if args.dump:
        Path(args.dump).write_text(json.dumps(saved))


if __name__ == "__main__":
    main()
