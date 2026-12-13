"""p1_fit: fit and analyse the cross-layer block PCA of Qwen3-8B KV that solutions/p1_pca.py codes.

fit: prefill public text (WikiText-103 train, fineweb-edu, ultrachat_200k -- never RULER, LongBench or MRCR), capped
     at --maxtok tokens per document, with the harness's question-agnostic chat prefix. Per block (two passes, one block
     each so two 18,432^2 fp32 covariances fit next to the model): de-RoPE K; standardise each (layer, head) slice by a
     shift / rms fixed from the first document; accumulate sum and X^T X in fp32 on GPU; tokens 0..3 are skipped (sink
     outliers). Then eigh on GPU and save assets: per (block, kind) off = shift + scale * mean, scale, the top-r basis
     as int8 with one fp32 scale per column, and the eigenvalues.
an:  held-out documents: truncation error vs r, entropy (B/token) vs step f at the given ranks, and the step that hits
     the target B/token.
"""
import argparse
import json
import math
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "solutions"))
import p1_pca as P  # noqa: E402

REV = "b968826d9c46dd6066d109eabc6255188de91218"
SKIP = 4
BLOCKS = [list(range(0, 18)), list(range(18, 36))]
MODEL = "Qwen/Qwen3-8B"

# (repo, file, column, revision, documents): the same pinned public shards tools/fit_basis.py uses.
SOURCES = [
    ("Salesforce/wikitext", "wikitext-103-raw-v1/train-00000-of-00002.parquet", "text",
     "b08601e04326c79dfdd32d625aee71d232d685c3", 26),
    ("HuggingFaceFW/fineweb-edu", "data/CC-MAIN-2013-20/train-00000-of-00014.parquet", "text",
     "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9", 20),
    ("HuggingFaceH4/ultrachat_200k", "data/train_gen-00000-of-00003-a6c9fb894be3e50b.parquet", None,
     "8049631c405ae6576f93f445c6b8166f76f5505a", 10),
]
HOLD = 2  # documents held out per source, used by `an` only


def rows(repo, path, col, rev):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    f = hf_hub_download(repo, path, repo_type="dataset", revision=rev)
    for batch in pq.ParquetFile(f).iter_batches(batch_size=64, columns=[col or "messages"]):
        for row in batch.to_pylist():
            if col:
                yield row[col] or ""
            else:
                yield "\n\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in row["messages"]) + "\n\n"


def prefix_ids(tok):
    msgs = [{"role": "user", "content": "\u2063"}]
    pre = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tok(pre.split("\u2063")[0], add_special_tokens=False).input_ids


def documents(tok, maxtok):
    """[(source, index, ids)]: one user turn of running public text, the harness's prefix + maxtok-1 tokens."""
    pre = prefix_ids(tok)
    out = []
    for repo, path, col, rev, n in SOURCES:
        name = repo.split("/")[-1]
        buf, got, idx = [], 0, 0
        for text in rows(repo, path, col, rev):
            if not text:
                continue
            buf.extend(tok(text, add_special_tokens=False).input_ids)
            while len(buf) >= maxtok and got < n:
                body = buf[:maxtok - len(pre)]
                buf = buf[maxtok - len(pre):]
                out.append((name, idx, torch.tensor([pre + body], dtype=torch.long)))
                got, idx = got + 1, idx + 1
            if got >= n:
                break
        if got < n:
            raise SystemExit(f"{name}: only {got} documents of {maxtok} tokens, wanted {n}")
        print(f"{name}: {got} documents", flush=True)
    return out


def load_model():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, dtype=torch.bfloat16, device_map="cuda",
                                                 attn_implementation="sdpa").eval()
    return tok, model


@torch.no_grad()
def prefill(model, ids):
    from transformers import DynamicCache
    cache = DynamicCache()
    model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    return [(layer.keys, layer.values) for layer in cache.layers]


def quantise(u):
    """fp32 basis [D, r] -> int8 q and one fp32 scale per column."""
    scale = u.abs().amax(0).clamp_min(1e-30) / 127
    q = (u / scale).round().clamp(-127, 127).to(torch.int8)
    return q, scale


@torch.no_grad()
def accumulate(a, docs, model):
    """One (block, kind) at a time, X in 2048-token chunks: the covariance is 1.36 GiB on top of the model."""
    torch.backends.cuda.matmul.allow_tf32 = False
    stats = {}
    for b, layers in enumerate(BLOCKS):
        for j in (0, 1):
            shift = scale = S = sm = None
            cnt = 0
            t0 = time.time()
            for i, (src, idx, ids) in enumerate(docs):
                ids = ids.cuda()
                n = ids.shape[1]
                kv = prefill(model, ids)
                cos, sin = P.rope_cos_sin(n, 128, ids.device)
                if shift is None:  # the first document fixes the shift / rms, as in the original fit
                    s1 = torch.zeros(18 * 8 * 128, dtype=torch.float64, device="cuda")
                    s2 = torch.zeros_like(s1)
                    for lo in range(SKIP, n, 2048):
                        hi = min(n, lo + 2048)
                        X = P.block_matrix([(K[:, :, lo:hi], V[:, :, lo:hi]) for K, V in kv], layers, j,
                                           cos[lo:hi], sin[lo:hi]).double()
                        s1 += X.sum(0)
                        s2 += X.pow(2).sum(0)
                        cnt += hi - lo
                        del X
                    mu = s1 / cnt
                    rms = (s2 / cnt - mu.pow(2)).clamp_min(1e-8).view(-1, 128).mean(1).sqrt().clamp_min(1e-4)
                    shift, scale = mu.float(), rms.repeat_interleave(128).float()
                    S = torch.zeros(shift.numel(), shift.numel(), dtype=torch.float32, device="cuda")
                    sm = torch.zeros(shift.numel(), dtype=torch.float64, device="cuda")
                    cnt = 0
                    del s1, s2, mu, rms
                for lo in range(SKIP, n, 2048):
                    hi = min(n, lo + 2048)
                    X = P.block_matrix([(K[:, :, lo:hi], V[:, :, lo:hi]) for K, V in kv], layers, j,
                                       cos[lo:hi], sin[lo:hi])
                    X.sub_(shift).div_(scale)
                    S.addmm_(X.T, X)
                    sm += X.double().sum(0)
                    cnt += hi - lo
                    del X
                del kv
                if i % 10 == 0:
                    print(f"b{b} {'KV'[j]} doc {i}/{len(docs)} {src}:{idx} n={n} tokens={cnt} {time.time() - t0:.0f}s",
                          flush=True)
            m = (sm / cnt).float()
            C = (S.cuda() / cnt) - torch.outer(m.cuda(), m.cuda())
            C = (C + C.T) / 2
            stats[(b, j)] = {"C": C.cpu(), "m": m.cpu(), "shift": shift.cpu(), "scale": scale.cpu(), "cnt": cnt}
            del S, sm, C, m
            torch.cuda.empty_cache()
            print(f"b{b} {'KV'[j]} accumulated {cnt} tokens {time.time() - t0:.0f}s", flush=True)
    return stats


@torch.no_grad()
def basis(a, stats):
    """eigh with the model off the card: the input, the eigenvector matrix and the workspace are 4 GiB together."""
    mats = []
    for b, layers in enumerate(BLOCKS):
        for j in (0, 1):
            st = stats[(b, j)]
            t1 = time.time()
            C = st["C"].cuda()
            lam, U = torch.linalg.eigh(C)
            lam, U = lam.flip(0), U.flip(1)
            del C
            ev = lam.clamp_min(0)
            tot = float(ev.sum())
            cum = (ev.cumsum(0) / tot).cpu()
            print(f"eigh b{b} {'KV'[j]} {time.time() - t1:.0f}s trace/D={tot / lam.numel():.3f} energy@r "
                  + " ".join(f"{r}:{float(cum[r - 1]):.4f}" for r in (64, 128, 256, 512, 768, 1024, 1536, 2048) if r <= len(cum)),
                  flush=True)
            off = st["shift"] + st["scale"] * st["m"]
            r = min([a.rk, a.rv, a.rk, a.rv][2 * b + j], U.shape[1])
            Uc = U[:, :r].float().cpu()
            q, sc = quantise(Uc)
            rel = float((q.float() * sc[None, :] - Uc).pow(2).sum().sqrt() / Uc.pow(2).sum().sqrt())
            print(f"basis b{b} {'KV'[j]} r={r} int8 rel err {rel:.2e}", flush=True)
            mats.append({"off": off.float(), "scale": st["scale"].float(), "Uq": q, "Us": sc,
                         "lam": lam.float().cpu()})
            del U, Uc, lam
            torch.cuda.empty_cache()
    return mats


@torch.no_grad()
def analyse(a, docs, tok, model):
    torch.backends.cuda.matmul.allow_tf32 = False
    A = torch.load(a.assets, map_location="cpu", weights_only=True)
    # the coded ranks, which may be narrower than the stored basis (a wider basis serves several rate points)
    rk = int(a.rk) if a.rk else int(A["rk"])
    rv = int(a.rv) if a.rv else int(A["rv"])
    if rk > A["mats"][0]["Uq"].shape[1] or rv > A["mats"][1]["Uq"].shape[1]:
        raise SystemExit(f"coded ranks {rk}/{rv} exceed the stored basis")
    print(f"coded ranks rk={rk} rv={rv}, stored {A['rk']}/{A['rv']}", flush=True)
    rs = [rk, rv, rk, rv]
    mats = [P.dequant(m) for m in A["mats"]]
    mats = [{"off": m["off"].cuda(), "scale": m["scale"].cuda(), "U": m["U"].cuda()} for m in mats]
    H = []
    for src, idx, ids in docs:
        ids = ids.cuda()
        n = ids.shape[1]
        kv = prefill(model, ids)
        cos, sin = P.rope_cos_sin(n, 128, ids.device)
        rec = {"id": f"{src}:{idx}", "n": n, "c": [], "z2": []}
        for b, layers in enumerate(BLOCKS):
            for j in (0, 1):
                m = 2 * b + j
                M = mats[m]
                X = P.block_matrix([(K[:, :, 1:], V[:, :, 1:]) for K, V in kv], layers, j, cos[1:], sin[1:])
                Z = (X - M["off"]) / M["scale"]
                rec["c"].append((Z @ M["U"][:, :rs[m]]).cpu())
                rec["z2"].append(float(Z.pow(2).sum()))
                del X, Z
        del kv
        H.append(rec)
    out = {"docs": [h["id"] for h in H], "rk": rk, "rv": rv, "trunc": {}, "sweep": [], "targets": {}}
    names = ["b0K", "b0V", "b1K", "b1V"]
    for m in range(4):
        row = {}
        for r in (64, 128, 256, 512, 768, 1024):
            if r > H[0]["c"][m].shape[1]:
                continue
            e = sum(h["z2"][m] - float(h["c"][m][:, :r].double().pow(2).sum()) for h in H)
            row[r] = math.sqrt(max(e, 0) / sum(h["z2"][m] for h in H))
        out["trunc"][names[m]] = row
        print(f"trunc rel err {names[m]}: " + " ".join(f"r{r}={v:.3f}" for r, v in row.items()), flush=True)
    ntok = sum(h["n"] for h in H)

    def rate(f):
        bits, err, den = 0.0, [0.0] * 4, [0.0] * 4
        for h in H:
            for m in range(4):
                c = h["c"][m].cuda()
                q = torch.round(c / f).to(torch.int32)
                bits += P.entropy_bits(q)
                err[m] += float((c - q.float() * f).double().pow(2).sum())
                den[m] += h["z2"][m]
                del c, q
        return bits / 8 / ntok, [math.sqrt(max(e, 0) / dn) for e, dn in zip(err, den)]

    grid = [round(0.05 * 1.25 ** k, 4) for k in range(20)]
    for f in grid:
        bpt, err = rate(f)
        out["sweep"].append({"f": f, "Bpt": bpt, "err": err})
        print(f"f={f:.4f} B/token={bpt:8.1f} err {' '.join(f'{e:.3f}' for e in err)}", flush=True)
    for target in [int(t) for t in a.targets.split(",")]:
        lo, hi = 0.02, 20.0  # B/token falls with f
        for _ in range(24):
            mid = math.sqrt(lo * hi)
            if rate(mid)[0] > target:
                lo = mid
            else:
                hi = mid
        f = math.sqrt(lo * hi)
        bpt, err = rate(f)
        out["targets"][str(target)] = {"f": f, "Bpt": bpt, "err": err}
        print(f"TARGET {target}: f={f:.4f} B/token={bpt:.1f} err {err}", flush=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print("wrote", a.out, flush=True)
    if a.write_steps:
        steps = {t: float(v["f"]) for t, v in out["targets"].items()}
        A["steps"] = {**{str(k): float(v) for k, v in (A.get("steps") or {}).items()}, **steps}
        A["step_ranks"] = {"rk": rk, "rv": rv}
        torch.save(A, a.assets)
        print("steps in assets", A["steps"], "assets", os.path.getsize(a.assets), "B", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["fit", "an"])
    ap.add_argument("--assets", required=True)
    ap.add_argument("--maxtok", type=int, default=8192)
    ap.add_argument("--rk", type=int, default=1024)
    ap.add_argument("--rv", type=int, default=512)
    ap.add_argument("--out", default="p1_an.json")
    ap.add_argument("--targets", default="983")
    ap.add_argument("--min-free", type=float, default=22.0, help="GiB that must be free before loading the model")
    ap.add_argument("--no-write-steps", dest="write_steps", action="store_false", help="do not add the step table to the assets")
    a = ap.parse_args()
    free, total = torch.cuda.mem_get_info()
    print(f"gpu free {free / 2**30:.1f} of {total / 2**30:.1f} GiB", flush=True)
    if free < a.min_free * 2**30:  # a co-tenant on the same card leaves too little; fail in seconds, not at minute 15
        print(f"GATE_GPU_BUSY free={free / 2**30:.1f} GiB want {a.min_free} GiB", flush=True)
        raise SystemExit(3)
    tok, model = load_model()
    docs = documents(tok, a.maxtok)
    held = [d for d in docs if any(d[0] == s[0].split("/")[-1] and d[1] >= s[4] - HOLD for s in SOURCES)]
    fit_docs = [d for d in docs if (d[0], d[1]) not in {(h[0], h[1]) for h in held}]
    assert held and fit_docs, "held-out / fit split is empty"
    print(f"fit {len(fit_docs)} documents, held out {[h[0] + ':' + str(h[1]) for h in held]}", flush=True)
    if a.mode == "fit":
        stats = accumulate(a, fit_docs, model)
        model.to("cpu")  # free the card before eigh
        torch.cuda.empty_cache()
        mats = basis(a, stats)
        del model
        obj = {"blocks": BLOCKS, "mats": mats, "skip": SKIP, "maxtok": a.maxtok, "rk": a.rk, "rv": a.rv,
               "model_revision": REV, "sources": [s[0] for s in SOURCES],
               "docs": [f"{s}:{i}" for s, i, _ in fit_docs], "tokens": stats[(0, 0)]["cnt"]}
        torch.save(obj, a.assets)
        print("saved", a.assets, os.path.getsize(a.assets), "B", flush=True)
    else:
        analyse(a, held, tok, model)


if __name__ == "__main__":
    main()
