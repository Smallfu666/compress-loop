"""Offline probes for three KV methods on Qwen3-8B, scored by attention-block output error on the item's real
question queries (used for evaluation only; every compression decision is question-agnostic).

Per item: prefill the context (observe_prefill for KVzap scores, the last W context queries kept), feed the
question tail through the original cache to collect its queries, then per layer compare
  y = sum_h W_O[h] softmax(q K^T / sqrt d) V   over cache positions
between the original cache and simulated v10-like codecs:
  de-RoPE K, per-head mean / RMS normalisation, per-head KLT fitted on the kept rows, uniform step
  (tail rows half step), rate = per-column empirical entropy of the symbols (both arms equally optimistic).
Arms
  (1) query-weighted transform: K scaled per RoPE pair by sqrt(E|q|^2) of the context queries, V by
      (sum_h W_O[h]^T W_O[h])^(1/2); KLT and quantisation in the weighted space, inverted after decoding.
  (2) merge: evicted V folded into the nearest kept row, weights exp(KVzap score), K untouched.
  (3) Expected Attention selection: closed-form expected attention of future queries (mean / covariance of
      the last W context queries, RoPE averaged over 512 future positions) times ||v||, global budget.
usage: python qprobe.py OUT set=spec[@every] ...
"""
import json, math, os, sys
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "solutions"))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
import harness
from harness import ST, load_solution, check_hooks
from fp import items_for, prefill, REV
import v10 as V

W_CTX = 1024
STEP = (1.6, 1.5)
SCALES = (0.7, 1.0, 1.4)
NFUT = 512


def entropy_bits(q, cols):
    """sum over columns of n * H(column) for integer symbols q [rows, cols]."""
    if q.numel() == 0:
        return 0.0
    q = q.clamp(-200, 200).long() + 200
    idx = torch.arange(cols, device=q.device)[None].expand_as(q) * 401 + q
    cnt = torch.bincount(idx.reshape(-1), minlength=cols * 401).view(cols, 401).double()
    tot = cnt.sum(1, keepdim=True)
    nz = cnt > 0
    return float(-(cnt[nz] * torch.log2(cnt[nz] / tot.expand_as(cnt)[nz])).sum())


def codec(x, keep, nsink, tail_from, T, step, merge_w=None):
    """x [n, H, d] (K de-RoPEd or V), keep [H, n] bool over all positions. Returns decoded [n, H, d], bits."""
    n, H, d = x.shape
    body = x[nsink:]
    mu = body.mean(0)
    s = (body - mu).pow(2).mean((0, 2)).sqrt().clamp_min(1e-6)
    out = x.clone()
    bits = 0.0
    for h in range(H):
        rows = keep[h].nonzero().squeeze(1)
        rows = rows[rows >= nsink]
        if rows.numel() == 0:
            continue
        z = (x[rows, h] - mu[h]) / s[h]
        if merge_w is not None:
            z = merge_w[h](z, x, mu[h], s[h])
        zt = z @ T[h].T if T is not None else z
        C = zt.T @ zt / zt.shape[0]
        evals, B = torch.linalg.eigh(C)
        B = B.flip(1)
        c = zt @ B
        st = torch.where(rows >= tail_from, step / 2, step)[:, None]
        q = torch.round(c / st)
        bits += entropy_bits(q[rows < tail_from], d) + entropy_bits(q[rows >= tail_from], d)
        zh = (q * st) @ B.T
        if T is not None:
            zh = torch.linalg.solve(T[h], zh.T).T
        out[rows, h] = zh * s[h] + mu[h]
    return out, bits


def layer_out(Qt, K, Vv, Wo, keep=None):
    """Qt [32, T, d] post-RoPE, K/V [H, n, d], Wo [hidden, 32*d]. Returns y [T, hidden] and per-q-head attention."""
    Hq, T, d = Qt.shape
    g = Hq // K.shape[0]
    Kx = K.repeat_interleave(g, 0); Vx = Vv.repeat_interleave(g, 0)
    logits = Qt @ Kx.transpose(1, 2) / math.sqrt(d)
    if keep is not None:
        logits = logits.masked_fill(~keep.repeat_interleave(g, 0)[:, None, :], float("-inf"))
    A = torch.softmax(logits, -1)
    o = A @ Vx                                  # [32, T, d]
    y = o.transpose(0, 1).reshape(T, Hq * d) @ Wo.T
    return y, A


@torch.no_grad()
def main():
    outp, specs = sys.argv[1], sys.argv[2:]
    tok = AutoTokenizer.from_pretrained(harness.MODEL, revision=REV)
    model = AutoModelForCausalLM.from_pretrained(harness.MODEL, revision=REV, dtype=torch.bfloat16, device_map="cuda",
                                                 attn_implementation="kvh").eval()
    comp = load_solution("solutions/v10.py", model, tok); check_hooks(model)
    Lyr = model.model.layers
    done = {json.loads(l)["id"] for l in open(outp)} if os.path.exists(outp) else set()
    f = open(outp, "a")
    dev = "cuda"
    # fixed V weighting from W_O (per KV head group), normalised to unit geometric-mean eigenvalue
    MV = []
    for l in range(len(Lyr)):
        Wo = Lyr[l].self_attn.o_proj.weight.float()
        Hq = Wo.shape[1] // 128; g = Hq // 8
        mats = []
        for h in range(8):
            G = sum(Wo[:, (h * g + i) * 128:(h * g + i + 1) * 128].T @ Wo[:, (h * g + i) * 128:(h * g + i + 1) * 128]
                    for i in range(g))
            e, U = torch.linalg.eigh(G)
            e = e.clamp_min(e.max() * 1e-6)
            e = e / e.log().mean().exp()
            mats.append(U @ torch.diag(e.sqrt()) @ U.T)
        MV.append(torch.stack(mats))
    for spec in specs:
        every = 1
        if "@" in spec:
            spec, every = spec.rsplit("@", 1); every = int(every)
        sset, src = spec.split("=", 1)
        for k_it, it in enumerate(items_for(src)):
            if k_it % every:
                continue
            iid = sset + "|" + (it["id"].split(":", 1)[1] if ":" in it["id"] else it["id"])
            if iid in done:
                continue
            ctx, kv, qctx, _ = prefill(model, tok, it, W_CTX, comp.observe_prefill)
            n = ctx.shape[1]
            Sz = comp._scores(kv).float()                       # KVzap scores [L, H, n]
            comp.seen = {}
            # question tail queries through the original cache
            sep = "⁣KVHSPLIT⁣"
            prompt = tok.apply_chat_template([{"role": "user", "content": it["context"] + sep + it["question"]}],
                                             tokenize=False, add_generation_prompt=True, enable_thinking=False)
            post = prompt.split(sep)[1] + it.get("answer_prefix", "")
            tail = tok(post, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
            cache = DynamicCache()
            for i, (K, Vv) in enumerate(kv):
                cache.update(K, Vv, i)
            ST.update(mode="prefill", W=100000, queries={}, masks={}, observe=None)
            model(input_ids=tail, position_ids=torch.arange(n, n + tail.shape[1], device=dev)[None],
                  past_key_values=cache, use_cache=True, logits_to_keep=1)
            qtail = {l: ST["queries"][l][0].float() for l in range(len(kv))}
            del cache
            L, H, d = len(kv), kv[0][0].shape[1], kv[0][0].shape[3]
            nsink = min(V.SINK, n); nbody = n - nsink; ntail = min(V.TAIL, nbody)
            tail_from = n - ntail
            cos, sin = V.rope_cos_sin(n + NFUT, d, dev)
            # Expected Attention scores
            cbar, sbar = cos[n:n + NFUT].mean(0, keepdim=True), sin[n:n + NFUT].mean(0, keepdim=True)
            eye = torch.eye(d, device=dev)[:, None, :]           # [d, 1, d] rows e_i
            Rbar = V.rope(eye, cbar, sbar)[:, 0, :].T            # [d, d]: mean future RoPE rotation
            Se = torch.empty(L, H, n, device=dev)
            wK = []
            for l in range(L):
                Qc = qctx[l][0].float()                         # [32, W, d] post-RoPE, last W context positions
                Wn = Qc.shape[1]
                Qp = V.rope(Qc.transpose(0, 1), cos[n - Wn:n], sin[n - Wn:n], inverse=True).transpose(0, 1)
                mu = Qp.mean(1)                                 # [32, d]
                Xc = Qp - mu[:, None]
                Sig = Xc.transpose(1, 2) @ Xc / Wn              # [32, d, d]
                mut = mu @ Rbar.T
                Sigt = Rbar @ Sig @ Rbar.T
                K = kv[l][0][0].float()                         # [H, n, d] post-RoPE
                g = Qc.shape[0] // H
                Kx = K.repeat_interleave(g, 0)
                s = (Kx @ mut[:, :, None]).squeeze(-1) / math.sqrt(d) + ((Kx @ Sigt) * Kx).sum(-1) / (2 * d)
                p = torch.softmax(s, -1).view(H, g, n).mean(1)
                vn = kv[l][1][0].float().norm(dim=-1)
                Se[l] = torch.log(p * vn + 1e-30)
                # query energy per RoPE pair (rotation invariant), averaged over the group's q heads
                e = Qc.pow(2).mean(1).view(H, g, d).mean(1)    # [H, d]
                e = (e[:, :d // 2] + e[:, d // 2:]) / 2
                e = torch.cat([e, e], 1).clamp_min(1e-8)
                e = e / e.log().mean(1, keepdim=True).exp()
                wK.append(torch.diag_embed(e.sqrt()))           # [H, d, d]
            masks = {}
            for name, S_, kp in (("Z16", Sz, .16), ("Z20", Sz, .20), ("E16", Se, .16), ("E20", Se, .20)):
                comp.keep = kp
                mb = comp._select(S_, nsink, nbody, ntail)      # [L, H, nbody]
                masks[name] = torch.cat([torch.ones(L, H, nsink, dtype=torch.bool, device=dev), mb], -1)
            rec = dict(id=iid, n=n, T=int(tail.shape[1]))
            # selection recall of the question's attention mass, and reference outputs
            num = {}; den = 0.0
            recall = {m: 0.0 for m in masks}
            refs = []
            for l in range(L):
                K = kv[l][0][0].float(); Vv = kv[l][1][0].float()
                Wo = Lyr[l].self_attn.o_proj.weight.float()
                y, A = layer_out(qtail[l], K, Vv, Wo)
                refs.append(y)
                for m, mk in masks.items():
                    recall[m] += float((A * mk[l].repeat_interleave(A.shape[0] // H, 0)[:, None, :]).sum(-1).mean())
                den += float(y.pow(2).sum())
            rec.update({f"recall_{m}": recall[m] / L for m in masks})
            # merge weights (KVzap scores) per layer / head: fold evicted body rows into the nearest kept row
            def make_merge(l, mk):
                fns = []
                for h in range(H):
                    def fn(z, x, mu_h, s_h, h=h):
                        keep_h = mk[h]
                        kept = keep_h.nonzero().squeeze(1); kept = kept[kept >= nsink]
                        ev = (~keep_h).nonzero().squeeze(1); ev = ev[ev >= nsink]
                        if ev.numel() == 0 or kept.numel() == 0:
                            return z
                        a = torch.exp(Sz[l, h] - Sz[l, h].max())
                        j = torch.searchsorted(kept, ev).clamp(1, kept.numel() - 1)
                        left, right = kept[j - 1], kept[j]
                        near = torch.where((ev - left) <= (right - ev), j - 1, j)
                        near = torch.where(ev < kept[0], torch.zeros_like(near), near)
                        ze = (x[ev, h] - mu_h) / s_h
                        wsum = a[kept].clone(); zsum = z * a[kept][:, None]
                        wsum.index_add_(0, near, a[ev]); zsum.index_add_(0, near, ze * a[ev][:, None])
                        return zsum / wsum[:, None].clamp_min(1e-30)
                    fns.append(fn)
                return fns
            arms = [("base", "Z16", False, False, False, SCALES), ("qw", "Z16", True, True, False, SCALES),
                    ("qwK", "Z16", True, False, False, (1.0,)), ("qwV", "Z16", False, True, False, (1.0,)),
                    ("merge", "Z16", False, False, True, (1.0,)), ("ea", "E16", False, False, False, (1.0,)),
                    ("z20", "Z20", False, False, False, (1.0,)), ("ea20", "E20", False, False, False, (1.0,))]
            for name, mname, wk, wv, mg, scales in arms:
                for sc in scales:
                    errn, bits = 0.0, 0.0
                    for l in range(L):
                        mk = masks[mname][l]
                        K = kv[l][0][0].float(); Vv = kv[l][1][0].float()
                        xk = V.rope(K.transpose(0, 1), cos[:n], sin[:n], inverse=True)
                        kd, bk = codec(xk, mk, nsink, tail_from, wK[l] if wk else None, STEP[0] * sc)
                        kd = V.rope(kd, cos[:n], sin[:n]).transpose(0, 1)
                        vd, bv = codec(Vv.transpose(0, 1), mk, nsink, tail_from, MV[l] if wv else None, STEP[1] * sc,
                                       merge_w=make_merge(l, mk) if mg else None)
                        vd = vd.transpose(0, 1)
                        Wo = Lyr[l].self_attn.o_proj.weight.float()
                        y, _ = layer_out(qtail[l], kd, vd, Wo, keep=mk)
                        errn += float((y - refs[l]).pow(2).sum()); bits += bk + bv
                    rec[f"{name}@{sc}"] = [bits, errn / den]
            f.write(json.dumps(rec) + "\n"); f.flush()
            b = rec["base@1.0"]
            print(iid, n, "recall Z16 %.3f E16 %.3f | base bits %.0fk err %.4f | " % (
                rec["recall_Z16"], rec["recall_E16"], b[0] / 8e3, b[1]) + " ".join(
                "%s %+.1f%%b %+.1f%%e" % (a, 100 * (rec[a + "@1.0"][0] / b[0] - 1), 100 * (rec[a + "@1.0"][1] / b[1] - 1))
                for a in ("qw", "qwK", "qwV", "merge", "ea", "z20")), flush=True)
            del kv, qctx, qtail, refs; torch.cuda.empty_cache()
    print("QPROBE_DONE")


main()
