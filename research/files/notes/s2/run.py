#!/usr/bin/env python3
"""S2: is the gradient of the NTP loss w.r.t. the KV cache a different eviction signal from KVzap?

One forward over the context with every layer's K/V detached to leaves, one backward, then
|dL/dk| and |dL/dv| per (layer, head, token).  Compared against the KVzap-Linear probe score on the
same tokens, and against the exact loss damage of removing a row (measured, not differentiated).

Pre-registered in notes/s2.md before the run.  Writes out/s2/results.json after every item.
"""
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

MODEL = os.environ.get("S2_MODEL", "Qwen/Qwen3-8B")
REV = os.environ.get("S2_REV", "b968826d9c46dd6066d109eabc6255188de91218")
DEV = os.environ.get("S2_DEV", "cuda")
OUT = os.environ.get("S2_OUT", "out/s2")
NTOK = int(os.environ.get("S2_NTOK", "512"))
ABL_LAYER = int(os.environ.get("S2_ABL_LAYER", "0"))
BATCH = int(os.environ.get("S2_BATCH", "8"))
N_UNIFORM = int(os.environ.get("S2_NUNIF", "256"))
N_RAND_SETS = int(os.environ.get("S2_NRAND", "12"))
KEEP = float(os.environ.get("S2_KEEP", "0.03"))
ITEMS = [tuple(x.split(":")) for x in os.environ.get(
    "S2_ITEMS", "niah_single_1:0,vt:0,qa_1:0").split(",")]
ITEMS = [(t, int(i)) for t, i in ITEMS]
DTYPE = torch.float32 if DEV == "cpu" else torch.bfloat16

os.makedirs(OUT, exist_ok=True)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# ---------------------------------------------------------------- attention hook
ST = {"mode": "fwd", "kv": {}, "hidden": {}, "abl": None}


def s2_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None,
                 position_bias=None, **kw):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    li = int(module.layer_idx)
    if ST["mode"] == "grad":
        # Detaching makes K/V leaves without changing the loss or the gradient w.r.t. q, so dL/dk and dL/dv are exact.
        key = key.detach().requires_grad_(True)
        value = value.detach().requires_grad_(True)
        ST["kv"][li] = (key, value)
        return sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout,
                                      scaling=scaling, is_causal=is_causal, **kw)
    if ST["mode"] == "abl" and li == ABL_LAYER:
        k0, v0, keep = ST["abl"]
        b, hq, n, _ = query.shape
        hk = k0.shape[1]
        if attention_mask is not None and attention_mask.dim() == 4:
            base = attention_mask.to(torch.bool).expand(b, -1, n, n)
        else:
            base = torch.ones(n, n, dtype=torch.bool, device=query.device).tril()[None, None]
        m = base & keep[:, :, None, :]
        m = m[:, :, None].expand(b, hk, hq // hk, n, n).reshape(b, hq, n, n)
        o = F.scaled_dot_product_attention(query, k0.expand(b, -1, -1, -1), v0.expand(b, -1, -1, -1),
                                           attn_mask=m, scale=module.scaling, enable_gqa=True)
        return o.transpose(1, 2).contiguous(), None
    return sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout,
                                  scaling=scaling, is_causal=is_causal, **kw)


def build():
    from transformers.masking_utils import AttentionMaskInterface, sdpa_mask
    from transformers.modeling_utils import AttentionInterface
    AttentionInterface.register("s2", s2_attention)
    AttentionMaskInterface.register("s2", sdpa_mask)


# ---------------------------------------------------------------- scoring
def spearman(a, b):
    a = np.asarray(a.detach().cpu() if torch.is_tensor(a) else a, np.float64)
    b = np.asarray(b.detach().cpu() if torch.is_tensor(b) else b, np.float64)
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


def load_items():
    if os.environ.get("S2_FAKE_DATA") == "1":  # code-path dry run only; never used for a number
        txt = " ".join(f"record{i} alpha beta gamma delta epsilon zeta eta theta iota kappa"
                       for i in range(400))
        log("S2_FAKE_DATA=1: synthetic context")
        return [dict(task=t, context=txt, question="What is record7?", answer_prefix="The answer is ") for t, _ in ITEMS]
    import pyarrow.parquet as pq
    data = os.environ["KVH_DATA"]
    rows = pq.read_table(f"{data}/{os.environ.get('S2_LEN', '4096')}/test-00000-of-00001.parquet").to_pylist()
    return [[r for r in rows if r["task"] == t][i] for t, i in ITEMS]


def kvzap_weights(nlayers, nheads):
    store = os.environ.get("S2_KVZAP", "")
    if not store:
        for c in (os.path.join(os.environ.get("XDG_CACHE_HOME", "/nonexistent"), "kvh-lowrank", "assets_kvzap.pt"),
                  os.path.expanduser("~/.cache/kvh-lowrank/assets_kvzap.pt")):
            if os.path.isfile(c):
                store = c
                break
    if store and os.path.isfile(store):
        a = torch.load(store, map_location="cpu", weights_only=False)
        zw, zb = a["w"].float(), a["b"].float()
        log(f"KVzap from {store} {tuple(zw.shape)}")
    else:
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        sd = load_file(hf_hub_download("nvidia/KVzap-linear-Qwen3-8B", "model.safetensors", revision="bfb0a917"))
        zw = torch.stack([sd[f"layers.{i}.weight"] for i in range(36)]).float()
        zb = torch.stack([sd[f"layers.{i}.bias"] for i in range(36)]).float()
        log(f"KVzap downloaded {tuple(zw.shape)}")
    if tuple(zw.shape[:2]) != (nlayers, nheads):
        raise SystemExit(f"KVzap {tuple(zw.shape)} does not match this model ({nlayers} layers, {nheads} heads)")
    return zw.to(DEV), zb.to(DEV)


def main():
    build()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    data = os.environ.get("KVH_DATA", "")
    if not data:
        import glob
        g = sorted(glob.glob(os.path.join(os.environ.get("XDG_CACHE_HOME", ""), "huggingface", "hub",
                                          "datasets--simonjegou--ruler", "snapshots", "*", "")))
        data = g[-1].rstrip("/") if g else ""
    if os.environ.get("S2_FAKE_DATA") != "1" and (not data or not os.path.isdir(data)):
        raise SystemExit(f"KVH_DATA={data!r} is not a directory")
    os.environ["KVH_DATA"] = data
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, dtype=DTYPE, attn_implementation="s2")
    model = model.to(DEV).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    L, H = len(model.model.layers), model.config.num_key_value_heads
    gpu = torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu"
    log(f"model loaded, {gpu}, L={L} H={H}")
    zw, zb = kvzap_weights(L, H)

    hooks = [ly.self_attn.register_forward_pre_hook(
        lambda mod, args, kw, i=i: ST["hidden"].__setitem__(i, kw["hidden_states"]), with_kwargs=True)
        for i, ly in enumerate(model.model.layers)]

    results = dict(model=MODEL, revision=REV, ntok=NTOK, abl_layer=ABL_LAYER, keep=KEEP, dtype=str(DTYPE),
                   device=gpu, nlayers=L, nheads=H, items=[])
    for it, item in enumerate(load_items()):
        rec = run_item(model, tok, item, zw, zb, L, H)
        results["items"].append(rec)
        json.dump(results, open(f"{OUT}/results.json", "w"), indent=1)
        log(f"item {it} ({item['task']}): rho={rec['rho_grad_kvzap_l0']:+.4f} "
            f"cov_grad={rec['cov_grad']:.3f} grad/rand={rec['set_grad_over_random']:.2f} "
            f"zap/rand={rec['set_kvzap_over_random']:.2f} norm/rand={rec['set_norm_over_random']:.2f}")
    for h in hooks:
        h.remove()
    results["wall_s"] = round(time.time() - T0, 1)
    json.dump(results, open(f"{OUT}/results.json", "w"), indent=1)
    log("wrote", f"{OUT}/results.json")


def run_item(model, tok, item, zw, zb, L, H):
    sep = "\u2063S2SPLIT\u2063"
    msgs = [{"role": "user", "content": item["context"] + sep + item["question"]}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pre = prompt.split(sep)[0]
    ids = tok(pre, return_tensors="pt", add_special_tokens=False).input_ids[:, :NTOK].to(DEV)
    n = ids.shape[1]

    # ---- 1. forward with K/V as leaves, KVzap scores, then one backward
    ST.update(mode="grad", kv={}, hidden={})
    with torch.enable_grad():
        logits = model(input_ids=ids, use_cache=False).logits
    loss = ntp_loss(logits, ids)
    del logits
    zs = {}
    for li in range(L):
        h = ST["hidden"].pop(li)
        zs[li] = F.linear(h[0].detach(), zw[li].to(h.dtype), zb[li].to(h.dtype)).float().T.contiguous()  # [H, n]
    loss.backward()
    gk = {li: ST["kv"][li][0].grad.float() for li in range(L)}
    gv = {li: ST["kv"][li][1].grad.float() for li in range(L)}
    kv = {li: (ST["kv"][li][0].detach(), ST["kv"][li][1].detach()) for li in range(L)}
    base_loss = float(loss.detach())
    ST.update(mode="fwd", kv={}, hidden={})
    log(f"  n={n} loss={base_loss:.5f}")

    # ---- 2. per-row scores, every layer
    def scores(li):
        k, v = kv[li]
        g_k, g_v = gk[li], gv[li]
        g2 = (g_k.pow(2).sum(-1) + g_v.pow(2).sum(-1)).sqrt()
        wanda = (g_k.abs() * k.float().abs()).sum(-1) + (g_v.abs() * v.float().abs()).sum(-1)
        norm = (k.float().pow(2).sum(-1) + v.float().pow(2).sum(-1)).sqrt()
        return g2, wanda, norm

    per_layer = {}
    g2_l0 = norm_l0 = None
    for li in range(L):
        a, b, c = scores(li)
        z = zs[li]
        per_layer[str(li)] = dict(
            rho_grad2_kvzap=spearman(a.reshape(-1), z.reshape(-1)),
            rho_grad2_norm=spearman(a.reshape(-1), c.reshape(-1)),
            rho_kvzap_norm=spearman(z.reshape(-1), c.reshape(-1)),
            rho_wanda_kvzap=spearman(b.reshape(-1), z.reshape(-1)))
        if li == ABL_LAYER:
            g2_l0, norm_l0 = a.clone(), c.clone()
        del a, b, c
    log(f"  per-layer rho done; l0 rho={per_layer[str(ABL_LAYER)]['rho_grad2_kvzap']:+.4f}")

    # ---- 3. exact removal damage at layer ABL_LAYER
    k0, v0 = kv[ABL_LAYER]
    nrow = H * n
    nsel = max(1, int(round(KEEP * nrow)))

    def topk(flat):
        idx = torch.topk(flat.reshape(-1), nsel).indices.cpu().numpy()
        return np.stack(np.divmod(idx, n), 1)  # [nsel, 2] = (head, token)

    Sg = topk(g2_l0)
    Sz = topk(zs[ABL_LAYER])
    Sn = topk(norm_l0)
    g = torch.Generator().manual_seed(1234)
    Su = np.stack(np.divmod(torch.randperm(nrow, generator=g)[:min(N_UNIFORM, nrow)].numpy(), n), 1)
    Sr = [np.stack(np.divmod(torch.randperm(nrow, generator=g)[:nsel].numpy(), n), 1) for _ in range(N_RAND_SETS)]

    def damage(variants, chunk=BATCH):
        res = []
        for a in range(0, len(variants), chunk):
            part = variants[a:a + chunk]
            b = len(part)
            keep = torch.ones(b, H, n, dtype=torch.bool, device=k0.device)
            for i, rows in enumerate(part):
                keep[i, rows[:, 0], rows[:, 1]] = False
            ST.update(mode="abl", abl=(k0, v0, keep))
            with torch.no_grad():
                lg = model(input_ids=ids.expand(b, -1), use_cache=False).logits
                l = F.cross_entropy(lg[:, :-1].float().reshape(-1, lg.shape[-1]),
                                    ids[:, 1:].expand(b, -1).reshape(-1), reduction="none").view(b, n - 1).mean(1)
            ST.update(mode="abl", abl=None)
            res += [float(x) for x in l]
            del lg, l
        return np.array(res)

    d_full = damage([np.zeros((0, 2), np.int64)])
    # Noise floor: BATCH copies of the same all-keep mask, so the sd is batch-to-batch nondeterminism alone.
    null = damage([np.zeros((0, 2), np.int64)] * BATCH)
    noise_sd = float(null.std(ddof=1)) if len(null) > 1 else 0.0
    log(f"  ablation-path loss {d_full[0]:.6f} (grad path {base_loss:.6f}), noise sd {noise_sd:.2e}")

    one = [np.array([[h, t]]) for h, t in np.concatenate([Sg, Su])]
    d = damage(one) - d_full[0]
    dg, uni = d[:nsel], d[nsel:]
    D_total = float(nrow * uni.mean())
    cov_grad = float(dg.sum() / D_total) if D_total else float("nan")
    setl = damage([Sg, Sz, Sn] + Sr) - d_full[0]
    rand = setl[3:]
    rec = dict(
        task=item["task"], n=n, loss=base_loss, abl_loss=float(d_full[0]), nrow=nrow, nsel=nsel,
        rho_grad_kvzap_l0=per_layer[str(ABL_LAYER)]["rho_grad2_kvzap"],
        rho_grad_kvzap_mean_all_layers=float(np.nanmean([per_layer[str(i)]["rho_grad2_kvzap"] for i in range(L)])),
        rho_grad_norm_l0=per_layer[str(ABL_LAYER)]["rho_grad2_norm"],
        rho_kvzap_norm_l0=per_layer[str(ABL_LAYER)]["rho_kvzap_norm"],
        rho_wanda_kvzap_l0=per_layer[str(ABL_LAYER)]["rho_wanda_kvzap"],
        per_layer=per_layer,
        cov_grad=cov_grad, cov_random_expect=float(nsel) / nrow,
        d_uniform_mean=float(uni.mean()),
        d_uniform_sem=float(uni.std(ddof=1) / np.sqrt(len(uni))) if len(uni) > 1 else None,
        d_grad_mean=float(dg.mean()),
        d_grad_sem=float(dg.std(ddof=1) / np.sqrt(len(dg))) if len(dg) > 1 else None,
        noise_sd=noise_sd,
        set_grad=float(setl[0]), set_kvzap=float(setl[1]), set_norm=float(setl[2]),
        set_random_mean=float(rand.mean()), set_random_sd=float(rand.std(ddof=1)) if len(rand) > 1 else None,
        set_grad_over_random=float(setl[0] / rand.mean()) if rand.mean() else float("nan"),
        set_kvzap_over_random=float(setl[1] / rand.mean()) if rand.mean() else float("nan"),
        set_norm_over_random=float(setl[2] / rand.mean()) if rand.mean() else float("nan"),
        overlap_grad_kvzap_l0=float(len({(int(a), int(b)) for a, b in Sg} & {(int(a), int(b)) for a, b in Sz}) / nsel),
        overlap_grad_norm_l0=float(len({(int(a), int(b)) for a, b in Sg} & {(int(a), int(b)) for a, b in Sn}) / nsel),
    )
    del gk, gv, kv, g2_l0, norm_l0
    if DEV == "cuda":
        torch.cuda.empty_cache()
    return rec


if __name__ == "__main__":
    main()
