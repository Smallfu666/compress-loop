"""N9 falsification: is the decode damage kept-row rounding (repairable) or dropped rows (not)?

Teacher forcing, no generation.  Per item:
  1. full 16k prefill -> exact per-layer K/V (post-RoPE) and KVzap scores   [pass A]
  2. v10's lossy part at keep 0.12 / step 2.1: select slots, de-RoPE, centre, scale, KLT, round
     (no rANS - the entropy coder is lossless and N9 does not touch it)
  3. +/-1 repair: every coded symbol picks floor or ceil of y/step, whichever makes
     ||W (xhat - x)|| smaller, W taken from the model's own weights
     (K: q_proj of the two query heads a kv head feeds; V: their o_proj columns)
  4. for a set of query windows (teacher forcing: every earlier token is exact in the reference),
     run the 36 layers over the injected cache and compare next-token argmax:
        full cache            -> reference
        compressed, rounding  -> gap_before
        compressed, repaired  -> gap_after
     Control arms at keep 1.0 (nothing dropped, same step): the part of the gap rounding alone
     causes.  N9 cannot recover more than that.

Weights are streamed from the safetensors shards one layer at a time (mmap, ~0.5 GB resident), so a
12 GB card can run the 16.4 GB model.
"""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

ROOT = os.environ.get("KVH_ROOT", os.path.expanduser("~/compress-loop-worktrees/ds-latent/kvhack"))
CAP = os.environ.get("N9_CAP", os.path.expanduser("~/tmp/compress-hackathon-prep/kv1211/autocache-search/captured"))
RULER = os.path.expanduser("~/.cache/huggingface/hub/datasets--simonjegou--ruler/snapshots")
os.environ.setdefault("KVH_DATA", os.path.join(RULER, os.listdir(RULER)[0]))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "solutions"))

import v10  # noqa: E402  the deployed codec: coordinates, RoPE, selection, layout

SINK, TAIL = v10.SINK, v10.TAIL
DT = torch.bfloat16


# ------------------------------------------------------------------ attention plumbing
ST = {"mode": "capture", "kv": None, "cap": None}


def n9_attention(module, query, key, value, attention_mask, **kw):
    li = module.layer_idx
    if ST["mode"] == "capture":                      # pass A: plain causal prefill, capture post-RoPE K/V
        ST["cap"][li] = (key.detach(), value.detach())
        out = F.scaled_dot_product_attention(query, key, value, is_causal=True, scale=module.scaling,
                                             enable_gqa=True)
        return out.transpose(1, 2).contiguous(), None
    k, v, m = ST["kv"][li]                           # teacher forcing: the cache is injected, mask by position
    out = F.scaled_dot_product_attention(query, k, v, attn_mask=m, scale=module.scaling, enable_gqa=True)
    return out.transpose(1, 2).contiguous(), None


def build_meta(path):
    from transformers import AutoConfig, AutoModelForCausalLM
    from transformers.modeling_utils import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

    AttentionInterface.register("n9", n9_attention)
    AttentionMaskInterface.register("n9", sdpa_mask)
    cfg = AutoConfig.from_pretrained(path)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg, attn_implementation="n9")
    return model, cfg


def drop_to_meta(module):
    """Give the module back to the meta device so its streamed weights leave the GPU."""
    import torch.nn as nn
    for name, p in list(module.named_parameters(recurse=True)):
        mod, key = _parent(module, name)
        mod._parameters[key] = nn.Parameter(torch.empty_like(p, device="meta"), requires_grad=False)
    for name, b in list(module.named_buffers(recurse=True)):
        mod, key = _parent(module, name)
        mod._buffers[key] = torch.empty_like(b, device="meta")


def _parent(module, dotted):
    parts = dotted.split(".")
    for q in parts[:-1]:
        module = getattr(module, q)
    return module, parts[-1]


def load_into(module, sd, device):
    module.load_state_dict({k: v.to(device=device, dtype=DT) for k, v in sd.items()}, strict=True, assign=True)
    return module


class Shards:
    """One layer's tensors out of the safetensors shards; nothing stays resident."""

    def __init__(self, path):
        import safetensors
        self.dir = path
        self.map = json.load(open(os.path.join(path, "model.safetensors.index.json")))["weight_map"]
        self.open = safetensors.safe_open
        self.h = {}

    def get(self, name, device="cpu"):
        sh = self.map[name]
        if sh not in self.h:
            self.h[sh] = self.open(os.path.join(self.dir, sh), framework="pt")
        return self.h[sh].get_tensor(name).to(device=device, dtype=DT)

    def layer(self, i):
        pre = f"model.layers.{i}."
        return {n[len(pre):]: self.get(n) for n in self.map if n.startswith(pre)}

    def single(self, name):
        return {"weight": self.get(name)}


# ------------------------------------------------------------------ the codec's lossy part
def make_codec(keep, step):
    c = object.__new__(v10.KVCompressor)
    c.keep, c.step, c.tailstep, c.rownorm, c.unit, c.log, c.seen = keep, (step, step), 0.5, False, "head", "", {}
    a = torch.load(f"{CAP}/assets_kvzap.pt", map_location="cpu", weights_only=True)
    c.w, c.b = a["w"].float(), a["b"].float()
    k = torch.load(f"{CAP}/klt_v1.pt", map_location="cpu", weights_only=False)
    c.B_all = k["head_all"][0].half()      # [36,2,8,128,128] per-head basis, orthonormal
    c.var = k["head_all"][1].float()       # [36,2,8,128] coefficient variances
    return c


def kvzap_scores(c, li, h_pre):
    w = c.w[li].to(device=h_pre.device, dtype=h_pre.dtype)
    b = c.b[li].to(device=h_pre.device, dtype=h_pre.dtype)
    return F.linear(h_pre[0], w, b).float().T.contiguous()     # [kv_heads, n], v10's own scoring


def rope_tables(n, d, device):
    c, s = v10.rope_cos_sin(n, d, device)                      # [n,1,d/2]
    return torch.cat([c, c], -1).transpose(0, 1), torch.cat([s, s], -1).transpose(0, 1)   # [1,n,d]


def target_matrices(shards, cfg, B_all, nl, H):
    """M[l][j][h] = B^T W_h^T W_h B: the Gram matrix of the decode map W_h in the codec's basis.

    K: W_h = q_proj rows of the two query heads that read kv head h, so ||W dk|| bounds the change of
       any attention logit against a unit-norm hidden state.  RoPE rotates dk (orthogonal, not applied:
       the stored key is de-RoPE'd) and q_norm is a per-token scalar (not applied).
    V: W_h = the two query heads' o_proj columns summed, since one kv head feeds both.
    """
    M = [[None] * 2 for _ in range(nl)]
    g = cfg.num_attention_heads // H                          # query heads per kv head
    for l in range(nl):
        Wq = shards.get(f"model.layers.{l}.self_attn.q_proj.weight", "cuda").float()
        Wo = shards.get(f"model.layers.{l}.self_attn.o_proj.weight", "cuda").float()
        Wq = Wq.view(cfg.num_attention_heads, cfg.head_dim, -1)
        Wo = Wo.view(-1, cfg.num_attention_heads, cfg.head_dim)
        A_k = torch.stack([sum(Wq[g * h + i] @ Wq[g * h + i].T for i in range(g)) for h in range(H)])
        C_v = torch.stack([sum(Wo[:, g * h + i, :] for i in range(g)) for h in range(H)])
        A_v = C_v.transpose(1, 2) @ C_v
        for j, A in ((0, A_k), (1, A_v)):
            B = B_all[l, j].to(A.device).float()
            M[l][j] = (B.transpose(1, 2) @ A @ B).half().contiguous()
    return M


@torch.no_grad()
def compress_layer(c, l, K, V, mask_l, steps, M_l, repair, cosc, sinc):
    """Round (and optionally re-round) one layer.  Returns the compacted cache and its positions."""
    dev = K.device
    H, n, d = K.shape[1], K.shape[2], K.shape[3]
    nsink, nbody = min(SINK, n), max(n - SINK, 0)
    ntail = min(TAIL, nbody)
    Bl = c.B_all[l].to(dev).float()
    recs = c._layout(mask_l[None], ntail, steps, (steps[0] * c.tailstep, steps[1] * c.tailstep), H, c.var[l:l + 1])[0]
    outs, moved, sym = [], 0, 0
    num, den, wobj = 0.0, 0.0, 0.0
    for j, src in ((0, K), (1, V)):
        post = src[0].float().transpose(0, 1)                  # [n, H, d] post-RoPE
        raw = v10.rope(post, cosc, sinc, inverse=True) if j == 0 else post
        mu = raw[nsink:].mean(0)
        s = (raw[nsink:] - mu).pow(2).mean((0, 2)).sqrt().clamp_min(1e-6)
        xs = (raw[nsink:] - mu) / s[None, :, None]
        rec = recs[j]
        nrow = rec["rows"].numel()
        cmask, stepr = c._codes(rec, steps[j], steps[j] * c.tailstep)
        y = torch.empty(nrow, d, device=dev)
        x0 = xs[rec["rows"], rec["head"]]
        for h, (a, m, b) in enumerate(rec["spans"]):
            if b > a:
                y[a:b] = x0[a:b] @ Bl[j, h]
        t = y / stepr[:, None]
        q = t.round().clamp(-32767, 32767)
        if repair and nrow:
            pass
        lo = torch.floor(t)
        other = torch.where(q == lo, lo + 1, lo).clamp(-32767, 32767)
        yhat = torch.where(cmask, q * stepr[:, None], torch.zeros_like(y))
        if repair and nrow:
            # Coordinate descent on e^T M e with the exact quadratic: the cross terms between symbols
            # flipped together are not negligible at this move rate, so a candidate set is accepted only
            # if the full objective actually falls (halving the set until it does).
            M = M_l[j].float()
            diag = M.diagonal(dim1=-2, dim2=-1)
            for h, (a, m, b) in enumerate(rec["spans"]):
                if b <= a:
                    continue
                Mh, dh = M[h], diag[h]
                e = yhat[a:b] - y[a:b]
                for _ in range(3):
                    Me = e @ Mh
                    dlt = (other[a:b] - q[a:b]) * stepr[a:b, None]
                    gain = 2 * dlt * Me + dlt.pow(2) * dh
                    ok = (gain < 0) & cmask[a:b] & (dlt != 0)
                    nok = int(ok.sum())
                    if not nok:
                        break
                    vals = torch.where(ok, gain, torch.full_like(gain, float("inf"))).flatten()
                    order = vals.argsort()[:nok]
                    sel = None
                    k = nok
                    while k >= 1:
                        cand = torch.zeros(ok.numel(), dtype=torch.bool, device=ok.device)
                        cand[order[:k]] = True
                        cand = cand.view(ok.shape)
                        dl = dlt * cand
                        d_obj = 2 * (dl * Me).sum() + (dl @ Mh * dl).sum()
                        if d_obj < 0:
                            sel = cand
                            break
                        k //= 2
                    if sel is None:
                        break
                    q[a:b] = torch.where(sel, other[a:b], q[a:b])
                    yhat[a:b] = torch.where(cmask[a:b], q[a:b] * stepr[a:b, None],
                                            torch.zeros_like(yhat[a:b]))
                    e = yhat[a:b] - y[a:b]
                    moved += int(sel.sum())
            sym += int(cmask.sum())
        if nrow:
            num += float(((yhat - y).pow(2).sum()))
            den += float(y.pow(2).sum())
            Mq = M_l[j].float()
            for h, (a, m, b) in enumerate(rec["spans"]):
                if b > a:
                    e = yhat[a:b] - y[a:b]
                    wobj += float((e @ Mq[h] * e).sum())
        xhat = torch.empty_like(yhat)
        for h, (a, m, b) in enumerate(rec["spans"]):
            if b > a:
                xhat[a:b] = yhat[a:b] @ Bl[j, h].T
        out = torch.zeros(H, n, d, device=dev)
        if nsink:                                              # v8's 4-bit rows, outside the transform
            hm = v10.hadamard(d).to(dev)
            sq = v10.sink_quant(post[:nsink].reshape(-1, d) @ hm)
            out[:, :nsink] = (v10.sink_dequant(sq, d, dev) @ hm.T).view(nsink, H, d).permute(1, 0, 2)
        for h, (a, m, b) in enumerate(rec["spans"]):
            if b > a:
                r = xhat[a:b] * s[h] + mu[h]
                if j == 0:
                    p = nsink + rec["rows"][a:b]
                    r = v10.rope(r, cosc[p, 0], sinc[p, 0])
                out[h, nsink:nsink + b - a] = r
        outs.append(out)
    keep = mask_l.nonzero()
    pos = torch.full((H, n), -1, dtype=torch.long, device=dev)
    valid = torch.zeros((H, n), dtype=torch.bool, device=dev)
    pos[:, :nsink] = torch.arange(nsink, device=dev)
    valid[:, :nsink] = True
    for h in range(H):
        rows = keep[keep[:, 0] == h][:, 1]
        r = rows.numel()
        pos[h, nsink:nsink + r] = rows + nsink
        valid[h, nsink:nsink + r] = True
    nk = nsink + int(valid.sum(1).max().item()) - nsink
    nk = nsink + int((valid[:, nsink:].sum(1)).max().item())
    return outs[0][:, :nk], outs[1][:, :nk], pos[:, :nk], valid[:, :nk], moved, sym, (num, den, wobj)


def prefix_mask(pos, valid, qpos, nheads):
    """[1, 1 or nheads, Q, nk]: slot j of head h is readable by a query at t iff pos[h, j] <= t.

    sdpa with enable_gqa wants the mask over the query heads, so a head-dependent mask is expanded;
    when every head kept the same slots (keep 1.0) the mask is shared and stays at one head.
    """
    H = pos.shape[0]
    cnt = torch.searchsorted(pos.contiguous(), (qpos + 1).unsqueeze(0).expand(H, -1).contiguous())
    ar = torch.arange(pos.shape[1], device=pos.device)[None, None, :]
    m = (ar < cnt[:, :, None]) & valid[:, None, :]              # [H,Q,nk]
    if H == 1 or (valid.all() and torch.equal(cnt, cnt[:1].expand_as(cnt))):
        return m[:1, None]                                      # [1,1,Q,nk]
    return m[:, None].expand(H, nheads // H, -1, -1).reshape(1, nheads, m.shape[1], m.shape[2])


# ------------------------------------------------------------------ one item
@torch.no_grad()
def run_item(model, shards, cfg, c, B_all, M, ids, windows, args):
    dev = "cuda"
    n = ids.shape[1]
    nl, H, d = cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim
    qpos = torch.cat([torch.arange(a, b, device=dev) for a, b in windows])
    ids_q = torch.cat([ids[:, a:b] for a, b in windows], dim=1)
    cos, sin = (t.to(DT) for t in rope_tables(n, d, dev))   # the model's own rotary casts to x.dtype
    cosc, sinc = v10.rope_cos_sin(n, d, dev)
    pe_q = (cos[:, qpos], sin[:, qpos])
    pids_q = qpos.unsqueeze(0)

    def forward(ids_x, pe, pids):
        h = load_into(model.model.embed_tokens, shards.single("model.embed_tokens.weight"), dev)(ids_x)
        for l in range(nl):
            layer = load_into(model.model.layers[l], shards.layer(l), dev)
            out = layer(hidden_states=h, attention_mask=None, position_ids=pids, cache=None,
                        use_cache=False, position_embeddings=pe)
            h = out[0] if isinstance(out, (tuple, list)) else out
            drop_to_meta(layer)
            del layer
            torch.cuda.empty_cache()
        return h

    # ---- pass A: full prefill, capture post-RoPE K/V and the KVzap score of every layer
    ST.update(mode="capture", kv=None, cap={})
    t0 = time.time()
    h = load_into(model.model.embed_tokens, shards.single("model.embed_tokens.weight"), dev)(ids)
    full, seen = {}, {}
    for l in range(nl):
        layer = load_into(model.model.layers[l], shards.layer(l), dev)
        seen[l] = kvzap_scores(c, l, layer.input_layernorm(h))
        out = layer(hidden_states=h, attention_mask=None, position_ids=torch.arange(n, device=dev)[None],
                    cache=None, use_cache=False, position_embeddings=(cos, sin))
        h = out[0] if isinstance(out, (tuple, list)) else out
        full[l] = ST["cap"].pop(l)
        drop_to_meta(layer)
        del layer
        torch.cuda.empty_cache()
    del h
    t_prefill = time.time() - t0
    c.seen = seen
    print(f"  [mem] after pass A: {torch.cuda.memory_allocated()/2**30:.2f} GiB", flush=True)

    def head_argmax():
        hh = forward(ids_q, pe_q, pids_q)
        hh = load_into(model.model.norm, shards.single("model.norm.weight"), dev)(hh)
        lm = load_into(model.lm_head, shards.single("lm_head.weight"), dev)
        a = lm(hh).float().argmax(-1)
        drop_to_meta(lm)
        del lm, hh
        torch.cuda.empty_cache()
        return a

    # ---- reference: dense full cache, every query reads the exact K/V of positions <= its own
    dense = (torch.arange(n, device=dev)[None, :] <= qpos[:, None])[None, None]
    ST.update(mode="dense", kv={l: (full[l][0], full[l][1], dense) for l in range(nl)}, cap=None)
    print(f"  [mem] before ref: {torch.cuda.memory_allocated()/2**30:.2f} GiB", flush=True)
    ref = head_argmax()

    # ---- compress and repair
    kv = [(full[l][0], full[l][1]) for l in range(nl)]
    steps = (args.step, args.step)
    nbody, ntail = max(n - SINK, 0), min(TAIL, max(n - SINK, 0))
    arms, times = {}, {}
    for arm, keep, repair in (("before", args.keep, False), ("after", args.keep, True),
                              ("nodrop_before", 1.0, False), ("nodrop_after", 1.0, True)):
        c.keep = keep
        mask = c._select(c._scores(kv), min(SINK, n), nbody, ntail)
        st_kv, moved, sym = {}, 0, 0
        met = dict(num=0.0, den=0.0, wobj=0.0)
        ta = time.time()
        for l in range(nl):
            Kc, Vc, pos, valid, mv, sy, mets = compress_layer(c, l, full[l][0], full[l][1], mask[l], steps,
                                                             M[l], repair, cosc, sinc)
            for key, val in zip(("num", "den", "wobj"), mets):
                met[key] += val
            st_kv[l] = (Kc[None].to(DT), Vc[None].to(DT), prefix_mask(pos, valid, qpos, cfg.num_attention_heads))
            moved += mv
            sym += sy
        times[arm] = time.time() - ta
        ST.update(mode="dense", kv=st_kv, cap=None)
        got = head_argmax()
        arms[arm] = dict(keep=keep, repair=repair, moved=moved, sym=sym,
                         kept_frac=float(mask.float().mean()), argmax=got,
                         rel_mse=met["num"] / max(met["den"], 1e-12), wobj=met["wobj"] / max(met["den"], 1e-12))
        del st_kv
        torch.cuda.empty_cache()

    out = dict(n=n, Q=int(qpos.numel()), t_prefill=t_prefill, t_arm=times,
               repair_cost=times["after"] - times["before"],
               moved_frac=arms["after"]["moved"] / max(arms["after"]["sym"], 1),
               kept_frac=arms["before"]["kept_frac"])
    gap = lambda arm: (ref != arms[arm]["argmax"]).float().mean().item()
    out.update(gap_before=gap("before"), gap_after=gap("after"),
               gap_nodrop_before=gap("nodrop_before"), gap_nodrop_after=gap("nodrop_after"))
    for a in arms:
        out[f"rel_mse_{a}"] = arms[a]["rel_mse"]
        out[f"wobj_{a}"] = arms[a]["wobj"]
    out["recovery"] = (out["gap_before"] - out["gap_after"]) / out["gap_before"] if out["gap_before"] else None
    out["ceiling_from_drops"] = out["gap_nodrop_before"] / out["gap_before"] if out["gap_before"] else None
    out["repair_recovery_nodrop"] = ((out["gap_nodrop_before"] - out["gap_nodrop_after"])
                                     / out["gap_nodrop_before"]) if out["gap_nodrop_before"] else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--tasks", default="niah_single_1,niah_single_2,niah_multikey_1")
    ap.add_argument("--skip", type=int, default=4)
    ap.add_argument("--per-task", type=int, default=2)
    ap.add_argument("--items", type=int, default=3)
    ap.add_argument("--keep", type=float, default=0.12)
    ap.add_argument("--step", type=float, default=2.1)
    ap.add_argument("--windows", default="0.25,0.5,0.75,0.97")
    ap.add_argument("--win", type=int, default=256)
    ap.add_argument("--truncate", type=int, default=0, help="smoke test: cut the context to N tokens")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import harness
    items = harness.load_items([16384], a.per_task, "kvh", a.skip)
    if a.tasks:
        want = set(a.tasks.split(","))
        items = [it for it in items if it["task"] in want]
    items = items[:a.items]
    from transformers import AutoTokenizer
    from huggingface_hub import snapshot_download
    tok = AutoTokenizer.from_pretrained(a.model)
    model, cfg = build_meta(a.model)
    shards = Shards(snapshot_download(a.model, allow_patterns=["*.safetensors", "*.json"]))
    c = make_codec(a.keep, a.step)
    B_all = c.B_all
    t0 = time.time()
    M = target_matrices(shards, cfg, B_all, cfg.num_hidden_layers, cfg.num_key_value_heads)
    M = [[m.to("cuda") for m in row] for row in M]
    t_targets = time.time() - t0
    theta = getattr(cfg, "rope_theta", None) or cfg.rope_parameters["rope_theta"]
    assert float(theta) == v10.THETA, f"codec assumes RoPE theta {v10.THETA}, model has {theta}"
    print(f"config: {cfg.num_hidden_layers}L {cfg.num_attention_heads}q/{cfg.num_key_value_heads}kv "
          f"d={cfg.head_dim} theta={float(theta)}; targets in {t_targets:.1f}s", flush=True)

    rows = []
    for it in items:
        sep = "\u2063KVHSPLIT\u2063"
        prompt = tok.apply_chat_template([{"role": "user", "content": it["context"] + sep + it["question"]}],
                                         tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tok(prompt.split(sep)[0], return_tensors="pt", add_special_tokens=False).input_ids.cuda()
        if a.truncate:
            ids = ids[:, :a.truncate]
        n = ids.shape[1]
        windows = [(max(0, int(f * n) - a.win // 2), min(n, int(f * n) + a.win // 2))
                   for f in [float(x) for x in a.windows.split(",")]]
        r = run_item(model, shards, cfg, c, B_all, M, ids, windows, a)
        r.update(id=it["id"], task=it["task"], windows=windows)
        rows.append(r)
        print(json.dumps({k: v for k, v in r.items() if k != "windows"}), flush=True)
        json.dump(dict(rows=rows, t_targets=t_targets, args=vars(a)), open(a.out, "w"), indent=1)

    keys = ("gap_before", "gap_after", "gap_nodrop_before", "gap_nodrop_after", "recovery", "moved_frac",
            "kept_frac", "ceiling_from_drops", "repair_recovery_nodrop", "t_prefill", "repair_cost",
            "rel_mse_before", "rel_mse_after", "wobj_before", "wobj_after")
    agg = {k: sum(r[k] for r in rows) / len(rows) for k in keys}
    print("AGG " + json.dumps(agg), flush=True)
    json.dump(dict(agg=agg, rows=rows, t_targets=t_targets, args=vars(a)), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
