"""Bytes check for a fixed per-layer transform codec, without generation.

Fit: prefill generic public text, score every slot with KVzap-Linear, and accumulate covariances of the
standardized K (RoPE removed) and V, per head (128) and per layer (1024), over all tokens and over kept ones.
Probe: on dev contexts, find for each layer the step at which the transform codec makes the same relative error as
K3/V2 (Hadamard, row RMS, Lloyd-Max), and report the entropy-coded bits per value of both.

    python tools/klt_probe.py --assets kvzap.pt --store klt.pt --out probe.json
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solutions.lr0 import rope, rope_cos_sin  # noqa: E402
from tools.fit_basis import DEV, HEAD, MODEL, MREV, cache_kv, plan  # noqa: E402

LM = {2: [0.4528, 1.5104], 3: [0.2451, 0.7560, 1.3440, 2.1520]}
TAIL = 128


def hadamard(n, dev):
    h = torch.ones(1, 1, device=dev)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / math.sqrt(n)


def entropy_bits(sym):
    """Total bits of an ideal coder with one table for all of `sym` (any integer tensor)."""
    if sym.numel() == 0:
        return 0.0
    _, c = sym.reshape(-1).unique(return_counts=True)
    p = c.double() / c.sum()
    return float(-(c.double() * p.log2()).sum())


def prefill(model, ids, w, b):
    """-> (K de-rotated, V) per layer as [tokens, heads, dim] float32 without the first HEAD tokens,
    raw post-RoPE K likewise, and the KVzap scores [layers, heads, tokens]."""
    from transformers import DynamicCache

    scores, hooks = {}, []
    for i, layer in enumerate(model.model.layers):
        def pre(mod, a, kw, i=i):
            h = kw["hidden_states"]
            scores[i] = F.linear(h[0], w[i].to(h), b[i].to(h)).float().T
        hooks.append(layer.self_attn.register_forward_pre_hook(pre, with_kwargs=True))
    cache = DynamicCache()
    with torch.no_grad():
        model.model(input_ids=torch.tensor([ids], device=DEV), past_key_values=cache, use_cache=True)
    for h in hooks:
        h.remove()
    out = []
    for K, V in cache_kv(cache):
        cos, sin = rope_cos_sin(len(ids), K.shape[-1], DEV)
        kr = K[0].float().transpose(0, 1)
        out.append((rope(kr, cos, sin, inverse=True)[HEAD:], V[0].float().transpose(0, 1)[HEAD:], kr[HEAD:]))
    S = torch.stack([scores[i] for i in range(len(out))])[:, :, HEAD:]
    S[:, :, -TAIL:] = float("inf")
    return out, S


def masks(S, keep):
    """Slot mask [layers, heads, tokens] and token mask [layers, tokens], each keeping `keep` of its units."""
    if keep >= 1:
        return torch.ones_like(S, dtype=torch.bool), torch.ones_like(S[:, 0], dtype=torch.bool)
    thr = S.flatten().kthvalue(max(1, int((1 - keep) * S.numel()))).values
    T = S.amax(1)
    thr_t = T.flatten().kthvalue(max(1, int((1 - keep) * T.numel()))).values
    return S > thr, T > thr_t


def standardize(x):
    """[tokens, heads, dim] -> centered and scaled per head, with the mean and the scale."""
    mu = x.mean(0)
    c = x - mu
    s = c.pow(2).mean((0, 2), keepdim=True).sqrt().clamp_min(1e-8)
    return c / s, mu, s


def fit(model, segs, w, b, keep):
    cfg = model.config
    L, H, d = cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim
    z = lambda *s: torch.zeros(*s, dtype=torch.float64, device=DEV)
    C = dict(lay_all=z(L, 2, H * d, H * d), lay_kept=z(L, 2, H * d, H * d), head_kept=z(L, 2, H, d, d))
    N = dict(lay_all=z(L), lay_kept=z(L), head_kept=z(L, H))
    for ids, _ in segs:
        kv, S = prefill(model, ids, w, b)
        slot, tokm = masks(S, keep)
        for l, (k, v, _) in enumerate(kv):
            for j, x in enumerate((k, v)):
                x = standardize(x)[0]
                f = x.reshape(-1, H * d).double()
                C["lay_all"][l, j] += f.T @ f
                fk = f[tokm[l]]
                C["lay_kept"][l, j] += fk.T @ fk
                for h in range(H):
                    xh = x[slot[l, h], h].double()
                    C["head_kept"][l, j, h] += xh.T @ xh
            N["lay_all"][l] += k.shape[0]
            N["lay_kept"][l] += tokm[l].sum()
            N["head_kept"][l] += slot[l].sum(1)
        del kv
    out = {}
    for name in C:
        cnt = N[name][:, None, :, None, None] if name == "head_kept" else N[name][:, None, None, None]
        cov = C[name] / cnt.clamp_min(1)
        if name == "lay_all":
            idx = torch.arange(H, device=DEV)
            blocks = cov.reshape(L, 2, H, d, H, d)[:, :, idx, :, idx].permute(1, 2, 0, 3, 4)
            val, vec = torch.linalg.eigh(blocks)
            out["head_all"] = (vec.flip(-1).float(), val.flip(-1).clamp_min(1e-12).float())
        val, vec = torch.linalg.eigh(cov)
        out[name] = (vec.flip(-1).float(), val.flip(-1).clamp_min(1e-12).float())
    return out


def k3v2(xraw, bits, Hm):
    """v7/v8's quantizer on rows [m, 128] (already centered): reconstruction and its coded bits."""
    y = xraw @ Hm
    rms = y.pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-6).half().float()
    pos = torch.tensor(LM[bits], device=y.device)
    lev = torch.cat([-pos.flip(0), pos])
    q = torch.bucketize(y / rms, (lev[1:] + lev[:-1]) / 2)
    return (lev[q] * rms) @ Hm.T, entropy_bits(q) + 16 * y.shape[0]


def klt(x, basis, var, step, rownorm, want_bits=True):
    """x [m, D] standardized rows -> reconstruction and coded bits at a uniform step.
    Coordinates share a table when their fixed spread is in the same half-octave relative to the step."""
    bits = 0.0
    g = None
    if rownorm:
        code = (x.pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-6).log2() * 8).round().clamp(-128, 127)
        g = torch.exp2(code / 8)
        x = x / g
        bits += 8 * x.shape[0]
    q = (x @ basis / step).round()
    rec = (q * step) @ basis.T
    if want_bits:
        grp = (2 * (var.sqrt() / step).log2()).round().clamp(-6, 20).long()
        for t in grp.unique():
            bits += entropy_bits(q[:, grp == t])
    return (rec * g if rownorm else rec), bits


def match(fn, target, lo=1e-3, hi=8.0, iters=14):
    """Largest step whose squared error stays at or below target."""
    for _ in range(iters):
        mid = math.sqrt(lo * hi)
        if fn(mid, False)[0] <= target:
            lo = mid
        else:
            hi = mid
    return (lo,) + fn(lo, True)


def probe_item(kv, S, bases, keep, layers, Hm):
    """Per kind: K3/V2 bits and error, and for every transform variant the bits at that same error."""
    slot, tokm = masks(S, keep)
    H, d = kv[0][0].shape[1:]
    res = {}

    def add(key, bits, err, den, rowrel, nval):
        r = res.setdefault(key, dict(bits=0.0, err=0.0, den=0.0, rowrel=0.0, rows=0, nval=0))
        r["bits"] += bits
        r["err"] += err
        r["den"] += den
        r["rowrel"] += float(rowrel.sum())
        r["rows"] += rowrel.numel()
        r["nval"] += nval

    for l in layers:
        k, v, kr = kv[l]
        for j, (x, raw, b) in enumerate(((k, kr, 3), (v, v, 2))):
            kind = "KV"[j]
            xs, mu, s = standardize(x)
            ref = raw - raw.mean(0)
            # (a) per-head slots, the unit v8 evicts
            for h in range(H):
                m = slot[l, h]
                if not bool(m.any()):
                    continue
                rows, norm = ref[m, h], raw[m, h].pow(2).sum(1)
                rec, bits = k3v2(rows, b, Hm)
                e = (rec - rows).pow(2).sum(1)
                add(f"{kind} k3v2", bits, float(e.sum()), float(norm.sum()), e / norm, rows.numel())
                target = float(e.sum())
                for fitset in ("head_all", "head_kept"):
                    if keep >= 1 and fitset == "head_kept":
                        continue
                    B, var = bases[fitset][0][l, j, h], bases[fitset][1][l, j, h]
                    for rn in (False, True):
                        def run(step, want):
                            rec, bits = klt(xs[m, h], B, var, step, rn, want)
                            e = ((rec - xs[m, h]) * s[0, h]).pow(2).sum(1)
                            return float(e.sum()), bits, e
                        _, err, bits, e = match(run, target)
                        add(f"{kind} {fitset}{'_rn' if rn else ''}", bits, err, float(norm.sum()), e / norm, rows.numel())
            # (b) whole tokens of the layer, all eight heads in one 1024-value row
            m = tokm[l]
            norm = raw[m].pow(2).sum((1, 2))
            e3 = torch.zeros_like(norm)
            bits3 = 0.0
            for h in range(H):
                rec, bits = k3v2(ref[m, h], b, Hm)
                e3 += (rec - ref[m, h]).pow(2).sum(1)
                bits3 += bits
            add(f"{kind} k3v2_tok", bits3, float(e3.sum()), float(norm.sum()), e3 / norm, int(m.sum()) * H * d)
            flat = xs[m].reshape(-1, H * d)
            for fitset in ("lay_all", "lay_kept"):
                if keep >= 1 and fitset == "lay_kept":
                    continue
                B, var = bases[fitset][0][l, j], bases[fitset][1][l, j]
                for rn in (False, True):
                    def run(step, want):
                        rec, bits = klt(flat, B, var, step, rn, want)
                        e = ((rec - flat).reshape(-1, H, d) * s).pow(2).sum((1, 2))
                        return float(e.sum()), bits, e
                    _, err, bits, e = match(run, float(e3.sum()))
                    add(f"{kind} {fitset}{'_rn' if rn else ''}", bits, err, float(norm.sum()), e / norm, flat.numel())
    return res


def contexts(tok, per_set):
    import harness

    sets = {"ruler": harness.load_items([4096, 8192, 16384], 1, "kvh", 0)}
    for name, path in (("mrcr", "data/mrcr/mrcr-dev.jsonl"), ("lb", "data/bench2/bench2-dev.jsonl")):
        sets[name] = [json.loads(line) for line in open(path) if line.strip()]
    for name, items in sets.items():
        for it in items[::max(1, len(items) // per_set)][:per_set]:
            msgs = [{"role": "user", "content": it["context"] + "⁣"}]
            pre = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                          enable_thinking=False).split("⁣")[0]
            yield name, tok(pre, add_special_tokens=False).input_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", required=True, help="KVzap-Linear weights from tools/make_kvzap_assets.py")
    ap.add_argument("--store", required=True, help="where the fitted bases go (large)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--segments", type=int, default=60)
    ap.add_argument("--keep", type=float, default=0.2)
    ap.add_argument("--per-set", type=int, default=8)
    ap.add_argument("--layer-step", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL, revision=MREV)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=MREV, dtype=torch.bfloat16, device_map="cuda",
                                                 attn_implementation="sdpa").eval()
    z = torch.load(a.assets, map_location=DEV)
    w, b = z["w"].float(), z["b"].float()
    bases = fit(model, plan(tok, a.segments, 1, a.seed), w, b, a.keep)
    torch.save({k: (v[0].half().cpu(), v[1].cpu()) for k, v in bases.items()} | dict(keep=a.keep, segments=a.segments),
               a.store)
    for name, (_, val) in bases.items():
        c = val.cumsum(-1) / val.sum(-1, keepdim=True)
        D = val.shape[-1]
        print(f"fit {name:10s} energy in the top 1/8, 1/4, 1/2 of the coordinates: "
              + " ".join(f"{float(c[..., D // f - 1].mean()):.3f}" for f in (8, 4, 2)), flush=True)

    Hm = hadamard(128, DEV)
    layers = list(range(0, len(model.model.layers), a.layer_step))
    rows = []
    for name, ids in contexts(tok, a.per_set):
        kv, S = prefill(model, ids, w, b)
        for keep in (1.0, a.keep):
            res = probe_item(kv, S, bases, keep, layers, Hm)
            rows.append(dict(set=name, n=len(ids), keep=keep, res=res))
        del kv
        print(f"probed {name} n={len(ids)}", flush=True)
    Path(a.out).write_text(json.dumps(rows))

    for keep in (1.0, a.keep):
        print(f"\nkeep {keep}: bits per value at the K3/V2 error of the same rows "
              f"(saving vs K3/V2; mean per-row relative error)")
        tot = {}
        for r in rows:
            if r["keep"] != keep:
                continue
            for key, v in r["res"].items():
                t = tot.setdefault(key, dict(bits=0.0, nval=0, rowrel=0.0, rows=0))
                for f in t:
                    t[f] += v[f]
        for key in sorted(tot):
            t = tot[key]
            base = tot[key[0] + (" k3v2_tok" if " lay_" in key or "_tok" in key else " k3v2")]
            bpv, ref = t["bits"] / t["nval"], base["bits"] / base["nval"]
            print(f"  {key:22s} {bpv:6.3f}  ({100 * (1 - bpv / ref):5.1f} %)  rowrel {t['rowrel'] / t['rows']:.4f}")


if __name__ == "__main__":
    main()
