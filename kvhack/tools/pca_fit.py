"""#155: fit and analyse the cross-layer block PCA of Qwen3-8B KV used by solutions/pca.py.

fit: prefill non-panel items (b2test-le12k + mrtest-le12k minus panel50 ids; last 4 held out), capped at --maxtok
     tokens, with the harness's question-agnostic chat prefix. Per block (two passes, one block each so two 18,432^2
     fp32 covariances fit next to the model): de-RoPE K; standardise each (layer, head) slice by a shift / rms fixed
     from the first item; accumulate sum and X^T X in fp32 on GPU; tokens 0..3 are skipped (sink outliers).
     Then eigh on GPU and save assets: per (block, kind) off = shift + scale * mean, scale, U [D, rmax] fp16, eigenvalues.
an:  held-out items: truncation error vs r, entropy (B/token) and quantised error vs step f at the given ranks,
     the steps hitting the target B/token, and the entropy drop when each component's mean is conditioned on the
     token id (per-id means fitted on the fit items).
"""
import argparse
import importlib.util
import json
import math
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
spec = importlib.util.spec_from_file_location("pca_sol", os.path.join(ROOT, "solutions", "pca.py"))
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)

REV = "b968826d9c46dd6066d109eabc6255188de91218"
SKIP = 4
BLOCKS = [list(range(0, 18)), list(range(18, 36))]


def items(maxtok):
    data = os.path.join(ROOT, "data", "sub4090")
    panel = {json.loads(l)["id"].split("|", 1)[1] for l in open(os.path.join(data, "panel50.jsonl"))}
    lb = [json.loads(l) for l in open(os.path.join(data, "b2test-le12k.jsonl"))]
    mr = [json.loads(l) for l in open(os.path.join(data, "mrtest-le12k.jsonl"))]
    lb = [r for r in lb if r["id"] not in panel]
    mr = [r for r in mr if r["id"] not in panel]
    hold = lb[-2:] + mr[-2:]
    fit = lb[:-2] + mr[:-2]
    assert not ({r["id"] for r in fit + hold} & panel)
    return fit, hold


def ctx_ids(tok, item, maxtok):
    sep = "⁣KVHSPLIT⁣"
    msgs = [{"role": "user", "content": item["context"] + sep + item["question"]}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pre = prompt.split(sep)[0]
    ids = tok(pre, return_tensors="pt", add_special_tokens=False).input_ids[:, :maxtok]
    return ids.cuda()


def load_model():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", revision=REV)
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", revision=REV, dtype=torch.bfloat16,
                                                 device_map="cuda", attn_implementation="sdpa").eval()
    return tok, model


@torch.no_grad()
def prefill(model, ids):
    from transformers import DynamicCache
    cache = DynamicCache()
    model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    return [(layer.keys, layer.values) for layer in cache.layers]


@torch.no_grad()
def fit(a):
    torch.backends.cuda.matmul.allow_tf32 = False
    tok, model = load_model()
    fit_items, hold = items(a.maxtok)
    print(f"fit items {len(fit_items)} held-out {[r['id'][:40] for r in hold]}", flush=True)
    stats = {}
    for b, layers in enumerate(BLOCKS):
        S = [None, None]
        sm = [None, None]
        shift = [None, None]
        scale = [None, None]
        cnt = 0
        t0 = time.time()
        for i, it in enumerate(fit_items):
            ids = ctx_ids(tok, it, a.maxtok)
            n = ids.shape[1]
            kv = prefill(model, ids)
            cos, sin = P.rope_cos_sin(n, 128, ids.device)
            for j in (0, 1):
                X = P.block_matrix(kv, layers, j, cos, sin)[SKIP:]
                if shift[j] is None:
                    mu = X.mean(0)
                    rms = (X - mu).view(X.shape[0], -1, 128).pow(2).mean((0, 2)).sqrt().clamp_min(1e-4)
                    shift[j], scale[j] = mu, rms.repeat_interleave(128)
                    D = X.shape[1]
                    S[j] = torch.zeros(D, D, dtype=torch.float32, device="cuda")
                    sm[j] = torch.zeros(D, dtype=torch.float64, device="cuda")
                Z = (X - shift[j]) / scale[j]
                del X
                for lo in range(0, Z.shape[0], 2048):
                    z = Z[lo:lo + 2048]
                    S[j].addmm_(z.T, z)
                sm[j] += Z.double().sum(0)
                del Z
            cnt += n - SKIP
            del kv
            if i % 10 == 0:
                print(f"block {b} item {i} n={n} tokens={cnt} {time.time() - t0:.0f}s", flush=True)
        for j in (0, 1):
            stats[(b, j)] = dict(S=S[j].cpu(), sm=sm[j].cpu(), shift=shift[j].cpu(), scale=scale[j].cpu(), cnt=cnt)
        del S, sm
        torch.cuda.empty_cache()
        print(f"block {b} done tokens={cnt} {time.time() - t0:.0f}s", flush=True)
    del model
    torch.cuda.empty_cache()
    mats = []
    for b in range(len(BLOCKS)):
        for j in (0, 1):
            st = stats[(b, j)]
            n = st["cnt"]
            m = (st["sm"] / n).float()
            C = (st["S"].cuda() / n) - torch.outer(m.cuda(), m.cuda())
            C = (C + C.T) / 2
            t0 = time.time()
            lam, U = torch.linalg.eigh(C)
            lam, U = lam.flip(0), U.flip(1)
            del C
            ev = lam.clamp_min(0)
            tot = float(ev.sum())
            cum = (ev.cumsum(0) / tot).cpu()
            print(f"eigh b{b} {'KV'[j]} {time.time() - t0:.0f}s  trace/D={tot / lam.numel():.3f}  energy@r "
                  + " ".join(f"{r}:{float(cum[r - 1]):.4f}" for r in (64, 128, 256, 512, 768, 1024, 1536, 2048)),
                  flush=True)
            off = st["shift"] + st["scale"] * m
            mats.append({"off": off.float(), "scale": st["scale"].float(), "U": U[:, :a.rmax].half().cpu(),
                         "lam": lam.float().cpu(), "tokens": n})
            del U
            torch.cuda.empty_cache()
    torch.save({"blocks": BLOCKS, "mats": mats, "skip": SKIP, "maxtok": a.maxtok,
                "fit_ids": [r["id"] for r in fit_items], "hold_ids": [r["id"] for r in hold]}, a.assets)
    print("saved", a.assets, flush=True)


def ent_cols(q):
    return P.entropy_bits(q)


@torch.no_grad()
def analyse(a):
    torch.backends.cuda.matmul.allow_tf32 = False
    A = torch.load(a.assets, map_location="cpu", weights_only=True)
    tok, model = load_model()
    fit_items, hold = items(a.maxtok)
    mats = [{"off": m["off"].cuda(), "scale": m["scale"].cuda(), "U": m["U"].cuda().float()} for m in A["mats"]]
    lam = [m["lam"] for m in A["mats"]]
    rmax = A["mats"][0]["U"].shape[1]
    # rank split: top rtot of the merged K / V spectra of both blocks (all standardised per (layer, head)),
    # one (rk, rv) shared by both blocks, each capped at the stored basis
    merged = torch.cat([lam[0][:rmax] + 0, lam[1][:rmax], lam[2][:rmax], lam[3][:rmax]])
    top = merged.topk(2 * a.rtot).indices
    kind = (top // rmax) % 2
    rk = min(rmax, int(round((kind == 0).sum().item() / 2)))
    rv = min(rmax, a.rtot - rk)
    rk = a.rtot - rv
    if a.rk:
        rk, rv = a.rk, a.rv
    print(f"rank split for {a.rtot} per block: rk={rk} rv={rv}", flush=True)
    rs = [rk, rv, rk, rv]
    # per-token-id means of coefficients on (a subset of) the fit items
    V = len(tok)
    tc = a.tokcomp
    sums = torch.zeros(4, V, tc, dtype=torch.float32, device="cuda")
    cnts = torch.zeros(V, dtype=torch.float32, device="cuda")
    t0 = time.time()
    for i, it in enumerate(fit_items[::a.tokevery]):
        ids = ctx_ids(tok, it, a.maxtok)
        n = ids.shape[1]
        kv = prefill(model, ids)
        cos, sin = P.rope_cos_sin(n, 128, ids.device)
        tid = ids[0, SKIP:]
        for b, layers in enumerate(BLOCKS):
            for j in (0, 1):
                M = mats[2 * b + j]
                X = P.block_matrix(kv, layers, j, cos, sin)[SKIP:]
                c = ((X - M["off"]) / M["scale"]) @ M["U"][:, :tc]
                sums[2 * b + j].index_add_(0, tid, c)
                del X, c
        cnts.index_add_(0, tid, torch.ones_like(tid, dtype=torch.float32))
        del kv
    print(f"token-id means from {int(cnts.sum())} tokens, {int((cnts > 0).sum())} ids, {time.time() - t0:.0f}s",
          flush=True)
    # held-out coefficients
    H = []
    for it in hold:
        ids = ctx_ids(tok, it, a.maxtok)
        n = ids.shape[1]
        kv = prefill(model, ids)
        cos, sin = P.rope_cos_sin(n, 128, ids.device)
        rec = {"id": it["id"], "n": n, "tid": ids[0, 1:], "c": [], "z2": [], "x2": []}
        for b, layers in enumerate(BLOCKS):
            for j in (0, 1):
                M = mats[2 * b + j]
                X = P.block_matrix([(K[:, :, 1:], V_[:, :, 1:]) for K, V_ in kv], layers, j, cos[1:], sin[1:])
                Z = (X - M["off"]) / M["scale"]
                rec["c"].append((Z @ M["U"]).cpu())
                rec["z2"].append(float(Z.pow(2).sum()))
                del X, Z
        del kv
        H.append(rec)
    model = None
    torch.cuda.empty_cache()
    out = {"hold": [h["id"] for h in H], "rk": rk, "rv": rv, "trunc": {}, "sweep": [], "targets": {}}
    names = ["b0K", "b0V", "b1K", "b1V"]
    # truncation error (standardised space) vs r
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

    def rate(f, cond=False):
        bits, err, den = 0.0, [0.0] * 4, [0.0] * 4
        for h in H:
            tid = h["tid"].cuda()
            for m in range(4):
                c = h["c"][m][:, :rs[m]].cuda()
                if cond:
                    k = min(tc, rs[m])
                    cn = cnts[tid]
                    mu = torch.where((cn >= 2)[:, None], sums[m][tid, :k] / cn.clamp_min(1)[:, None],
                                     torch.zeros_like(c[:, :k]))
                    c = c.clone()
                    c[:, :k] -= mu
                q = torch.round(c / f).to(torch.int32)
                bits += P.entropy_bits(q)
                trunc = h["z2"][m] - float(c.double().pow(2).sum()) if not cond else 0.0
                err[m] += trunc + float((c - q.float() * f).double().pow(2).sum())
                den[m] += h["z2"][m]
        return bits / 8 / ntok, [math.sqrt(max(e, 0) / dn) for e, dn in zip(err, den)]

    grid = [round(0.05 * 1.25 ** k, 4) for k in range(20)]
    for f in grid:
        bpt, err = rate(f)
        bpt_c, _ = rate(f, cond=True)
        out["sweep"].append({"f": f, "Bpt": bpt, "Bpt_tokcond": bpt_c, "err": err})
        print(f"f={f:.4f} B/token={bpt:8.1f} tokcond={bpt_c:8.1f} ({100 * (1 - bpt_c / bpt):.1f}% less) "
              f"err {' '.join(f'{e:.3f}' for e in err)}", flush=True)
    for target in [int(t) for t in a.targets.split(",")]:
        lo, hi = 0.02, 20.0  # B/token falls with f
        for _ in range(30):
            mid = math.sqrt(lo * hi)
            if rate(mid)[0] > target:
                lo = mid
            else:
                hi = mid
        f = math.sqrt(lo * hi)
        bpt, err = rate(f)
        bpt_c, _ = rate(f, cond=True)
        out["targets"][str(target)] = {"f": f, "Bpt": bpt, "Bpt_tokcond": bpt_c, "err": err}
        print(f"TARGET {target}: f={f:.4f} B/token={bpt:.1f} tokcond={bpt_c:.1f} err {err}", flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["fit", "an"])
    ap.add_argument("--assets", required=True)
    ap.add_argument("--maxtok", type=int, default=8192)
    ap.add_argument("--rmax", type=int, default=1024)
    ap.add_argument("--rk", type=int, default=0)
    ap.add_argument("--rv", type=int, default=0)
    ap.add_argument("--rtot", type=int, default=1280)
    ap.add_argument("--tokcomp", type=int, default=256)
    ap.add_argument("--tokevery", type=int, default=1)
    ap.add_argument("--out", default="pca_an.json")
    ap.add_argument("--targets", default="2048,1024,819")
    a = ap.parse_args()
    fit(a) if a.mode == "fit" else analyse(a)
