#!/usr/bin/env python3
"""S2 CPU screen: is the gradient of the NTP loss w.r.t. the KV cache a different eviction signal from a
KVzap-shaped linear probe of the hidden state?

Pre-registered in notes/s2/cpu-prereg.md (written before this ran).  CPU only, no GPU, no submission.

Phases
  A  3 RULER items: one forward with every layer's K/V detached to leaves, one backward -> |dL/dk|, |dL/dv|
     per (layer, head, token); attention mass at layer 0; finite-difference check of the analytic gradient.
  B  KVzap-shaped probes: per-layer Linear(hidden -> n_kv_heads) at KVzap's tap point, fitted with kernel ridge.
     probe->grad on held-out *items* (upper bound on any linear hidden read), probe->damage on held-out rows.
  C  Measured removal damage at layer 0 on one item: per-row damages and joint 3 % set removals.
  D  Verdict per the pre-registered rules.

Writes out/s2/cpu/results.json after every phase.
"""
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
torch.set_num_threads(int(os.environ.get("S2_THREADS", "2")))

MODEL = os.environ.get("S2_MODEL", "Qwen/Qwen3-0.6B")
REV = os.environ.get("S2_REV", "") or None
OUT = os.environ.get("S2_OUT", "out/s2/cpu")
NTOK = int(os.environ.get("S2_NTOK", "512"))
ABL_LAYER = int(os.environ.get("S2_ABL_LAYER", "0"))
KEEP = float(os.environ.get("S2_KEEP", "0.03"))
BATCH = int(os.environ.get("S2_BATCH", "4"))
N_UNIF = int(os.environ.get("S2_NUNIF", "64"))
N_RAND_SETS = int(os.environ.get("S2_NRAND", "12"))
N_FD = int(os.environ.get("S2_NFD", "3"))
FD_EPS = float(os.environ.get("S2_FDEPS", "0.01"))
BUDGET_S = float(os.environ.get("S2_BUDGET_S", "1500"))
ITEMS = [tuple(x.split(":")) for x in os.environ.get(
    "S2_ITEMS", "niah_single_1:0,vt:0,qa_1:0").split(",")]
ITEMS = [(t, int(i)) for t, i in ITEMS]
DTYPE = torch.float32
DEV = "cpu"

os.makedirs(OUT, exist_ok=True)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# ------------------------------------------------------------------ attention hook
ST = {"mode": "fwd", "kv": {}, "hidden": {}, "abl": None, "mass": None, "mass_layer": 0, "fd": None}


def attn_mass(module, query, key):
    """Attention received by each KV row at this layer: sum over query heads and query positions of softmax."""
    with torch.no_grad():
        b, hq, n, d = query.shape
        hk = key.shape[1]
        rep = hq // hk
        q = query.detach().reshape(b, hk, rep, n, d)
        s = torch.einsum("bhrnd,bhsd->bhrns", q, key.detach()) * module.scaling
        cm = torch.ones(n, n, dtype=torch.bool).tril()
        s = s.masked_fill(~cm[None, None, None], float("-inf"))
        return s.softmax(-1).sum(2).sum(-2)  # [b, hk, n]: sum over query heads (2) and query positions (-2)


def s2_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None,
                 position_bias=None, **kw):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    li = int(module.layer_idx)
    mode = ST["mode"]
    if mode == "grad":
        # Detaching makes K/V leaves without changing the loss or the gradient w.r.t. q, so dL/dk and dL/dv are exact.
        key = key.detach().requires_grad_(True)
        value = value.detach().requires_grad_(True)
        ST["kv"][li] = (key, value)
        if li == ST["mass_layer"]:
            ST["mass"] = attn_mass(module, query, key)
        return sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout,
                                      scaling=scaling, is_causal=is_causal, **kw)
    if mode in ("fd", "fdv") and li == ST["fd"][0]:
        _, h, t, dim, delta = ST["fd"]
        if mode == "fd":
            key = key.clone()
            key[0, h, t, dim] += delta
        else:
            value = value.clone()
            value[0, h, t, dim] += delta
        return sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout,
                                      scaling=scaling, is_causal=is_causal, **kw)
    if mode == "abl" and li == ABL_LAYER:
        k0, v0, keep = ST["abl"]
        b, hq, n, _ = query.shape
        causal = torch.ones(n, n, dtype=torch.bool).tril()
        m = torch.zeros(b, k0.shape[1], n, n, dtype=query.dtype)
        m.masked_fill_(~(causal[None, None] & keep[:, :, None, :]), -1e9)  # a_t = exp(-1e9 - max) = 0 exactly
        rep = hq // k0.shape[1]
        m = m[:, :, None].expand(b, k0.shape[1], rep, n, n).reshape(b, hq, n, n)
        o = F.scaled_dot_product_attention(query, k0.expand(b, -1, -1, -1), v0.expand(b, -1, -1, -1),
                                           attn_mask=m, scale=module.scaling, is_causal=False, enable_gqa=True)
        return o.transpose(1, 2).contiguous(), None
    return sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout,
                                  scaling=scaling, is_causal=is_causal, **kw)


def build():
    from transformers.masking_utils import AttentionMaskInterface, sdpa_mask
    from transformers.modeling_utils import AttentionInterface
    AttentionInterface.register("s2", s2_attention)
    AttentionMaskInterface.register("s2", sdpa_mask)


# ------------------------------------------------------------------ stats
def spearman(a, b):
    a = np.asarray(a.detach().cpu() if torch.is_tensor(a) else a, np.float64).ravel()
    b = np.asarray(b.detach().cpu() if torch.is_tensor(b) else b, np.float64).ravel()
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if a.size < 3:
        return float("nan")
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    d = float(np.sqrt((ra * ra).sum() * (rb * rb).sum()))
    return float((ra * rb).sum() / d) if d > 0 else float("nan")


def ntp_loss(logits, ids):
    lg = logits[:, :-1].float()
    return F.cross_entropy(lg.reshape(-1, lg.shape[-1]), ids[:, 1:].reshape(-1))


def kernel_ridge(Xtr, Ytr, Xte, lam):
    """Kernel ridge with centring, so n < d is fine. Returns the prediction on Xte."""
    mx, my = Xtr.mean(0), Ytr.mean(0)
    A, B = Xtr - mx, Xte - mx
    K = A @ A.T
    K += lam * torch.eye(K.shape[0], dtype=K.dtype)
    alpha = torch.linalg.solve(K, Ytr - my)
    return (B @ A.T) @ alpha + my


# ------------------------------------------------------------------ data
def load_items():
    import pyarrow.parquet as pq
    data = os.environ.get("KVH_DATA", "")
    if not data:
        import glob
        g = sorted(glob.glob(os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"),
                                          "huggingface", "hub",
                                          "datasets--simonjegou--ruler", "snapshots", "*", "")))
        data = g[-1].rstrip("/") if g else ""
    if not data or not os.path.isdir(data):
        raise SystemExit(f"KVH_DATA={data!r} is not a directory")
    rows = pq.read_table(f"{data}/{os.environ.get('S2_LEN', '4096')}/test-00000-of-00001.parquet").to_pylist()
    return [[r for r in rows if r["task"] == t][i] for t, i in ITEMS]


def main():
    build()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, dtype=DTYPE, attn_implementation="s2")
    model = model.to(DEV).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    L = len(model.model.layers)
    H = model.config.num_key_value_heads
    log(f"model loaded: {MODEL}, L={L} H={H} hidden={model.config.hidden_size} ntok={NTOK} threads={torch.get_num_threads()}")

    results = dict(model=MODEL, revision=REV, ntok=NTOK, abl_layer=ABL_LAYER, keep=KEEP, dtype=str(DTYPE),
                   device="cpu", nlayers=L, nheads=H, n_threads=torch.get_num_threads(),
                   items_requested=[f"{t}:{i}" for t, i in ITEMS], phases={})
    items = load_items()
    J = lambda name, obj: (results.__setitem__(name, obj), json.dump(results, open(f"{OUT}/results.json", "w"), indent=1))

    # ---------------- phase A: gradients, mass, per-layer correlations
    per_item = []
    for it, item in enumerate(items):
        rec, st = gradient_pass(model, tok, item, L, H, fd_check=(it == 0))
        per_item.append(st)
        results.setdefault("items", []).append(rec)
        json.dump(results, open(f"{OUT}/results.json", "w"), indent=1)
        log(f"item {it} ({item['task']}): n={rec['n']} loss={rec['loss']:.5f} "
            f"rho(grad,norm)={rec['rho_grad_norm_l0']:+.3f} rho(grad,mass)={rec['rho_grad_mass_l0']:+.3f} "
            f"rho(grad,wanda)={rec['rho_grad_wanda_l0']:+.3f}")

    # ---------------- phase B: KVzap-shaped probes, held-out *items*
    probes = probe_holdout_item(per_item, L, H)
    results["phases"]["probes"] = {k: v for k, v in probes.items() if not k.startswith("_")}
    J("phases", results["phases"])
    log(f"probe->grad held-out rho: {[round(x, 3) for x in probes['probe_to_grad_rho_heldout']]} "
        f"mean={probes['probe_to_grad_rho_heldout_mean']:+.3f}  (lambda {probes['lam_grad']}, "
        f"in-sample {[round(x, 3) for x in probes['probe_to_grad_rho_insample']]})")

    # ---------------- phase C: measured damage at ABL_LAYER on item 0
    st0 = per_item[0]
    dmg = damage_phase(model, tok, items[0], st0, probes, L, H)
    results["phases"]["damage"] = dmg
    J("phases", results["phases"])
    log("damage: " + json.dumps({k: dmg[k] for k in dmg if not isinstance(dmg[k], (list, dict))}, indent=0))

    # ---------------- phase D: verdict
    results["verdict"] = verdict(results, probes, dmg)
    results["wall_s"] = round(time.time() - T0, 1)
    json.dump(results, open(f"{OUT}/results.json", "w"), indent=1)
    log("verdict", results["verdict"]["label"], "-", results["verdict"]["why"])
    log("wrote", f"{OUT}/results.json")


# ------------------------------------------------------------------ phase A
def gradient_pass(model, tok, item, L, H, fd_check=False):
    sep = "\u2063S2SPLIT\u2063"
    msgs = [{"role": "user", "content": item["context"] + sep + item["question"]}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pre = prompt.split(sep)[0]
    ids = tok(pre, return_tensors="pt", add_special_tokens=False).input_ids[:, :NTOK].to(DEV)
    n = ids.shape[1]

    hooks = [ly.self_attn.register_forward_pre_hook(
        lambda mod, args, kw, i=i: ST["hidden"].__setitem__(i, kw["hidden_states"]), with_kwargs=True)
        for i, ly in enumerate(model.model.layers)]
    ST.update(mode="grad", kv={}, hidden={}, mass=None, mass_layer=ABL_LAYER)
    with torch.enable_grad():
        logits = model(input_ids=ids, use_cache=False).logits
    loss = ntp_loss(logits, ids)
    del logits
    hidden = {li: ST["hidden"].pop(li)[0].detach().clone() for li in range(L)}
    mass = ST["mass"][0].detach().clone() if ST["mass"] is not None else None
    loss.backward()
    gk = {li: ST["kv"][li][0].grad.clone() for li in range(L)}
    gv = {li: ST["kv"][li][1].grad.clone() for li in range(L)}
    kv = {li: (ST["kv"][li][0].detach().clone(), ST["kv"][li][1].detach().clone()) for li in range(L)}
    ST.update(mode="fwd", kv={}, hidden={}, mass=None)
    for h in hooks:
        h.remove()
    base_loss = float(loss.detach())
    log(f"  n={n} loss={base_loss:.5f}")

    per_layer, scores_l0 = {}, None
    for li in range(L):
        k, v = kv[li]
        g_k, g_v = gk[li], gv[li]
        g2 = (g_k.pow(2).sum(-1) + g_v.pow(2).sum(-1)).sqrt()[0]          # [H, n]
        wanda = ((g_k.abs() * k.abs()).sum(-1) + (g_v.abs() * v.abs()).sum(-1))[0]
        norm = (k.pow(2).sum(-1) + v.pow(2).sum(-1)).sqrt()[0]
        if li == ABL_LAYER:
            scores_l0 = dict(g2=g2, wanda=wanda, norm=norm,
                             mass=mass if mass is not None else torch.zeros_like(g2))
        per_layer[str(li)] = dict(
            rho_grad2_norm=spearman(g2, norm), rho_grad2_wanda=spearman(g2, wanda))
        del g2, wanda, norm
    rec = dict(task=item["task"], n=n, loss=base_loss, per_layer=per_layer,
               rho_grad_norm_l0=per_layer[str(ABL_LAYER)]["rho_grad2_norm"],
               rho_grad_wanda_l0=per_layer[str(ABL_LAYER)]["rho_grad2_wanda"],
               rho_grad_mass_l0=spearman(scores_l0["g2"], scores_l0["mass"]) if mass is not None else None,
               rho_grad_norm_mean_all_layers=float(np.nanmean([per_layer[str(i)]["rho_grad2_norm"] for i in range(L)])),
               rho_grad_wanda_mean_all_layers=float(np.nanmean([per_layer[str(i)]["rho_grad2_wanda"] for i in range(L)])))

    if fd_check:
        rec["fd_check"] = fd_check_grad(model, ids, gk, gv, base_loss, L, H, n)
        log(f"  FD check: max rel err {rec['fd_check']['max_rel_err']:.3e} on {rec['fd_check']['n_probes']} probes")

    st = dict(task=item["task"], ids=ids, n=n, loss=base_loss, scores=scores_l0, hidden0=hidden[ABL_LAYER],
              kv0=kv[ABL_LAYER], gk0=gk[ABL_LAYER], gv0=gv[ABL_LAYER])
    # free the rest
    for li in range(L):
        if li != ABL_LAYER:
            kv[li] = None
            gk[li] = None
            gv[li] = None
    return rec, st


def fd_check_grad(model, ids, gk, gv, base_loss, L, H, n):
    """Central finite difference through the same forward, on the largest-|dL/dk| and |dL/dv| entries.

    Random entries are useless here: a typical |dL/dkv| is ~1e-6 and one fp32 loss evaluation carries ~4e-7 of
    roundoff, so a random probe measures noise. The largest entries are the only ones with headroom above it, and
    they are also the ones the ranking is built from.
    """
    out = []
    for kind, grads in (("k", gk), ("v", gv)):
        G = grads[ABL_LAYER][0].abs().reshape(-1)
        top = torch.topk(G, N_FD).indices.tolist()
        for flat in top:
            h, rem = divmod(flat, 128 * n)
            t, dim = divmod(rem, 128)
            if t == 0:
                continue
            ls = {}
            for sgn in (+1, -1):
                ST.update(mode="fd" if kind == "k" else "fdv", fd=(ABL_LAYER, h, t, dim, sgn * FD_EPS))
                with torch.no_grad():
                    ls[sgn] = float(ntp_loss(model(input_ids=ids, use_cache=False).logits, ids))
            ST.update(mode="fwd", fd=None)
            fd = (ls[+1] - ls[-1]) / (2 * FD_EPS)
            an = float((gk if kind == "k" else gv)[ABL_LAYER][0, h, t, dim])
            out.append(dict(kind=kind, head=int(h), token=int(t), dim=int(dim), analytic=an, finite_diff=fd,
                            rel_err=abs(fd - an) / max(abs(an), 1e-12),
                            loss_delta=abs(ls[+1] - ls[-1]), fp32_noise_floor=1.2e-7 * base_loss))
    return dict(probes=out, n_probes=len(out), eps=FD_EPS,
                max_rel_err=max(p["rel_err"] for p in out) if out else None,
                median_rel_err=float(np.median([p["rel_err"] for p in out])) if out else None)


# ------------------------------------------------------------------ phase B
def probe_holdout_item(per_item, L, H):
    """Fit Linear(hidden0 -> H) with kernel ridge on 2 items, score on the held-out item, for every held-out item."""
    lams = [1e-4, 1e-2, 1e-1, 1e0, 1e1, 1e2, 1e3]
    res = {"lam_grad": None, "probe_to_grad_rho_heldout": [], "rows": [], "probe_to_grad_rho_insample": []}
    # pick lambda by leave-one-out over items, then report the held-out rho at that lambda
    best = None
    for lam in lams:
        rhos = []
        for k in range(len(per_item)):
            tr = [per_item[i] for i in range(len(per_item)) if i != k]
            te = per_item[k]
            Xtr = torch.cat([s["hidden0"] for s in tr], 0).double()
            Ytr = torch.cat([s["scores"]["g2"].T for s in tr], 0).double()   # [n, H]
            pred = kernel_ridge(Xtr, Ytr, te["hidden0"].double(), lam).float()
            rhos.append(spearman(pred, te["scores"]["g2"].T))
        m = float(np.nanmean(rhos))
        res["rows"].append(dict(lam=lam, rho_heldout=rhos, mean=m))
        if best is None or m > best[1]:
            best = (lam, m, rhos)
    res["lam_grad"], res["probe_to_grad_rho_heldout_mean"], res["probe_to_grad_rho_heldout"] = best
    # in-sample ceiling at the same lambda, to show the fit is not simply broken
    lam = best[0]
    ins = []
    for k in range(len(per_item)):
        s = per_item[k]
        pred = kernel_ridge(s["hidden0"].double(), s["scores"]["g2"].T.double(), s["hidden0"].double(), lam).float()
        ins.append(spearman(pred, s["scores"]["g2"].T))
    res["probe_to_grad_rho_insample"] = ins
    res["_train_items"] = per_item[1:]  # for the item-0 damage phase the probe must be fitted without item 0
    res["note"] = ("probe->grad is fitted to the gradient itself, so it is an upper bound on what any linear read of "
                   "the hidden state (KVzap's shape) can reproduce; 1536 training rows is far less than KVzap's 1.2M")
    return res


# ------------------------------------------------------------------ phase C
def damage_phase(model, tok, item, st, probes, L, H):
    n, kv0 = st["n"], st["kv0"]
    k0, v0 = kv0
    ids = st["ids"]
    nrow = H * n
    nsel = max(1, int(round(KEEP * nrow)))
    S = st["scores"]

    def topk(flat, k=nsel, gen=None, uniform=False):
        f = flat.clone().reshape(-1).float()
        f[(torch.arange(nrow) % n) == 0] = float("-inf")
        idx = (torch.randperm(nrow, generator=gen)[:k] if uniform else torch.topk(f, k).indices)
        return idx.cpu().numpy()

    gen = torch.Generator().manual_seed(1234)
    sets = dict(
        grad=topk(S["g2"]), norm=topk(S["norm"]), mass=topk(S["mass"]), wanda=topk(S["wanda"]),
        uniform=topk(None if False else S["g2"], k=min(N_UNIF, nrow - 8), gen=gen, uniform=True),
    )
    # probe set on item 0, fitted on items 1,2 only (held out from this item), so no leakage into the damage number
    lam = probes["lam_grad"]
    tr = probes.get("_train_items", [])
    if tr:
        Xtr = torch.cat([s["hidden0"] for s in tr], 0).double()
        Ytr = torch.cat([s["scores"]["g2"].T for s in tr], 0).double()
        pred = kernel_ridge(Xtr, Ytr, st["hidden0"].double(), lam).float()
        sets["probe_grad"] = topk(pred.T.contiguous())
    else:
        sets["probe_grad"] = None

    def rows_of(idx):
        return np.stack(np.divmod(idx, n), 1)

    def damage(variants, tag=""):
        out = []
        for a in range(0, len(variants), BATCH):
            part = variants[a:a + BATCH]
            b = len(part)
            keep = torch.ones(b, H, n, dtype=torch.bool)
            for i, r in enumerate(part):
                keep[i, r[:, 0], r[:, 1]] = False
            ST.update(mode="abl", abl=(k0, v0, keep))
            with torch.no_grad():
                lg = model(input_ids=ids.expand(b, -1), use_cache=False).logits
                l = F.cross_entropy(lg[:, :-1].float().reshape(-1, lg.shape[-1]),
                                    ids[:, 1:].expand(b, -1).reshape(-1), reduction="none").view(b, n - 1).mean(1)
            ST.update(mode="abl", abl=None)
            out += [float(x) for x in l]
            del lg, l
        return np.array(out)

    t_start = time.time()
    base = float(damage([np.zeros((0, 2), np.int64)])[0])
    null = damage([np.zeros((0, 2), np.int64)] * 8)
    noise_sd = float(null.std(ddof=1))
    log(f"  abl-path loss {base:.6f} (grad path {st['loss']:.6f}), noise sd {noise_sd:.2e}, "
        f"rows {nrow}, sel {nsel}")

    # per-row damage: gradient top-3 %, probe top-3 %, uniform
    uni_rows = rows_of(sets["uniform"])
    d_uni = damage([r[None] for r in uni_rows]) - base
    d_grad = damage([r[None] for r in rows_of(sets["grad"])]) - base
    cov_grad = float(d_grad.sum() / (nrow * d_uni.mean())) if d_uni.mean() > 0 else float("nan")

    # joint set removals
    set_rows = [rows_of(sets["grad"]), rows_of(sets["norm"]), rows_of(sets["mass"]), rows_of(sets["wanda"])]
    names = ["grad", "norm", "mass", "wanda"]
    if sets["probe_grad"] is not None:
        set_rows.append(rows_of(sets["probe_grad"]))
        names.append("probe_grad")
    rand_sets = [rows_of(topk(S["g2"], gen=gen, uniform=True)) for _ in range(N_RAND_SETS)]
    set_rows += rand_sets
    sl = damage(set_rows) - base
    sd = {nm: float(sl[i]) for i, nm in enumerate(names)}
    rand = sl[len(names):]
    sd["random_mean"] = float(rand.mean())
    sd["random_sd"] = float(rand.std(ddof=1))
    sd["n_random_sets"] = len(rand)
    over = {nm: (sd[nm] / sd["random_mean"] if sd["random_mean"] else float("nan")) for nm in names}
    sec_per_fwd = (time.time() - t_start) / (9 + 2 * len(uni_rows) + 2 * nsel + len(set_rows))
    return dict(
        task=item["task"], n=n, nrow=nrow, nsel=nsel, keep=KEEP, base_loss=base, grad_path_loss=st["loss"],
        noise_sd=noise_sd, sec_per_forward=round(sec_per_fwd, 3),
        d_uniform_mean=float(d_uni.mean()), d_uniform_sem=float(d_uni.std(ddof=1) / np.sqrt(len(d_uni))),
        d_uniform_n=int(len(d_uni)),
        d_grad_mean=float(d_grad.mean()), d_grad_sem=float(d_grad.std(ddof=1) / np.sqrt(len(d_grad))),
        d_grad_n=int(len(d_grad)),
        cov_grad=cov_grad, cov_random_expect=float(nsel) / nrow,
        d_grad_over_uniform=float(d_grad.mean() / d_uni.mean()) if d_uni.mean() else float("nan"),
        set_damage=sd, set_over_random=over,
        rho_grad_damage_selfconsistency=spearman(np.concatenate([S["g2"].reshape(-1)[sets["grad"]],
                                                                 S["g2"].reshape(-1)[sets["uniform"]]]),
                                                 np.concatenate([d_grad, d_uni])),
    )


# ------------------------------------------------------------------ phase D
def verdict(results, probes, dmg):
    rho_probe = probes["probe_to_grad_rho_heldout_mean"]
    cov = dmg["cov_grad"]
    set_ratio = dmg["set_over_random"]["grad"]
    if rho_probe > 0.8:
        return dict(label="DEAD", rule="rho(probe->grad, gradient) > 0.8",
                    why=f"a linear hidden-state read reproduces the gradient ranking at rho={rho_probe:+.3f}; "
                        "the gradient is a hidden-state linear functional, i.e. KVzap's shape, not a new axis",
                    rho_probe_to_grad=rho_probe, cov_grad=cov, set_grad_over_random=set_ratio)
    if rho_probe < 0.5 and cov > 0.40:
        return dict(label="PROMISING", rule="rho < 0.5 and cov_grad > 0.40",
                    why=f"probe->grad rho={rho_probe:+.3f}, gradient top-3 % covers {cov:.2f} of the additive damage",
                    rho_probe_to_grad=rho_probe, cov_grad=cov, set_grad_over_random=set_ratio)
    if rho_probe < 0.5 and cov < 0.20:
        return dict(label="DEAD", rule="rho < 0.5 and cov_grad < 0.20",
                    why=f"the ranking is not a hidden-state read (rho={rho_probe:+.3f}) but the top 3 % only covers "
                        f"{cov:.2f} of the additive damage", rho_probe_to_grad=rho_probe, cov_grad=cov,
                    set_grad_over_random=set_ratio)
    return dict(label="UNCLEAR", rule="otherwise",
                why=f"rho(probe->grad)={rho_probe:+.3f}, cov_grad={cov:.3f}, set_grad/random={set_ratio:.2f}",
                rho_probe_to_grad=rho_probe, cov_grad=cov, set_grad_over_random=set_ratio)


if __name__ == "__main__":
    main()
