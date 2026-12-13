"""N9b: separate eviction error from quantisation error with a same-mask BF16 teacher.

The previous N9 test judged the repair by next-token argmax agreement of a 12%-keep, step-2.1 cache,
which lumps dropped rows together with rounded rows and cannot attribute the damage to either. This
run keeps the eviction fixed across arms so that only the coding changes:

  A  keep 100 %, BF16                      full teacher, the reference
  B  keep 20 %, no rounding                pure eviction error
  C  keep 20 %, nearest-bin rounding       eviction + quantisation
  D  keep 20 %, N9 rounding                the repair's gain, same mask and step as C
  E  keep 20 %, step x 2, N9 rounding      can N9 hold C's quality at ~1 bit/symbol less

B, C, D and E share one keep mask, so C - B is quantisation alone and D - C is N9 alone.  The metric
is teacher-forced next-token KL and argmax agreement against A over the last W tokens of the context:
the first n-W tokens are what gets compressed, so every arm sees the same history and only the past
differs.  No generation, no MSE, no P.

The repair minimises the output-direction error, not the reconstruction error.  For one kept row the
cache error in the codec's normalised KLT coordinates is e; the downstream change is W B e, so the
energy is e^T M e with M = B^T W^T W B, the Gram matrix of the decode map in that basis.  K: W is the
q_proj rows of the two query heads the kv head serves, and q_norm pins ||q||, so ||W dk|| is the logit
change directly; RoPE is a rotation at a shared position and drops out.  V: W is the o_proj columns of
those two heads, one Gram per head, summed.  Attention weights multiply each row's energy by a_t >= 0,
which cannot flip a per-row sign decision, so the weight-only M is exact here.  A coordinate then moves
to its neighbouring bin when that lowers the total energy, two sweeps; the objective is separable over
rows, so this is exact per row given the others.

The mask, the basis and the scorer are the deployed v10 ones, read from a cache on /work.
"""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
KVH = os.path.dirname(HERE)
ROOT = os.path.dirname(KVH)
OUT = os.path.join(ROOT, "out")
sys.path.insert(0, KVH)
sys.path.insert(0, os.path.join(KVH, "solutions"))

import v10  # noqa: E402

SINK, TAIL = v10.SINK, v10.TAIL
REV = "b968826d9c46dd6066d109eabc6255188de91218"           # Qwen/Qwen3-8B, the baseline's protocol
RULER_REV = "24adceac8a0e6532936e8d721cd9e9084d2e4686"     # simonjegou/ruler
CACHE = os.environ.get("N9_CACHE") or os.path.join("/work", os.environ.get("USER", ""), ".cache", "kvh-lowrank")
STEPS = {"K": 0.5, "V": 0.7}                                # v10's deployed KVH_STEP_K / KVH_STEP_V
TAILSTEP = 0.5
KEEP = 0.2
WIN = 1024                                                  # teacher-forced window, tokens
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CODEC = M = None


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------ the model, layer by layer
def load_model(path):
    """Weights only; each layer's forward is written out below so past, mask and capture are explicit."""
    from transformers import AutoModelForCausalLM
    kw = dict(revision=REV, attn_implementation="sdpa")
    try:
        m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, **kw)
    except TypeError:
        m = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, **kw)
    return m.to(DEV).eval()


class Layer:
    def __init__(self, lay, cfg):
        self.lay = lay
        self.nh, self.nkv, self.d = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        self.rep = self.nh // self.nkv
        self.scale = self.d ** -0.5

    def attn(self, h, cos, sin, past=None, mask=None):
        """h [1, T, hid] -> (attention output, this pass's post-RoPE k, v) with k, v [1, nkv, T, d]."""
        a = self.lay.self_attn
        T = h.shape[1]
        q = a.q_proj(h).view(1, T, self.nh, self.d).transpose(1, 2)
        k = a.k_proj(h).view(1, T, self.nkv, self.d).transpose(1, 2)
        v = a.v_proj(h).view(1, T, self.nkv, self.d).transpose(1, 2)
        q = a.q_norm(q).transpose(1, 2)
        k = a.k_norm(k).transpose(1, 2)
        q = v10.rope(q, cos, sin).transpose(1, 2)
        k = v10.rope(k, cos, sin).transpose(1, 2)
        if past is not None:
            k = torch.cat([past[0], k], 2)
            v = torch.cat([past[1], v], 2)
        k0, v0 = k, v                              # per kv head, what the codec stores
        k = k.repeat_interleave(self.rep, 1)
        v = v.repeat_interleave(self.rep, 1)
        if mask is not None and mask.shape[1] != self.nh:   # given per kv head, or broadcast over heads
            mask = (mask.expand(-1, self.nh, -1, -1) if mask.shape[1] == 1
                    else mask.repeat_interleave(self.rep, 1))
        if mask is not None:
            mask = mask.to(q.dtype)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None, scale=self.scale)
        return a.o_proj(out.transpose(1, 2).reshape(1, T, -1)), k0, v0


@torch.no_grad()
def forward_layers(model, ids, start, past=None, mask=None, cap=None, scores=None, logit_at=None):
    """The 36 layers over ids at absolute positions start..start+T-1.

    past      per layer (k, v) [1, nkv, L, d], already RoPE'd, or None
    mask      per layer [1, H, T, L+T] additive mask, or None for a plain causal pass with no past
    cap       dict, filled with each layer's post-RoPE k/v of THIS pass
    scores    list, filled with each layer's KVzap score on its post-input_layernorm states
    logit_at  (a, b): only these positions go through lm_head; None means all, False means none
    """
    cfg = model.config
    T = ids.shape[1]
    cos, sin = v10.rope_cos_sin(start + T, cfg.head_dim, DEV)
    dt = model.model.embed_tokens.weight.dtype          # HF casts cos/sin to the input dtype; do the same, or
    cos, sin = cos[start:start + T].to(dt), sin[start:start + T].to(dt)   # RoPE upcasts q,k and not v
    h = model.model.embed_tokens(ids)
    for l, lay in enumerate(model.model.layers):
        hn = lay.input_layernorm(h)
        if scores is not None:
            scores.append(kvzap_scores(l, hn))
        o, k, v = Layer(lay, cfg).attn(hn, cos, sin, past=None if past is None else past[l],
                                      mask=None if mask is None else mask[l])
        if cap is not None:
            cap[l] = (k, v)
        h = h + o
        h = h + lay.mlp(lay.post_attention_layernorm(h))
    if logit_at is False:
        return None
    h = model.model.norm(h)
    if logit_at is not None:
        h = h[:, logit_at[0]:logit_at[1]]
    return model.lm_head(h).float()[0]


# ------------------------------------------------------------------ the codec's fixed parameters
def make_codec():
    a = torch.load(os.path.join(CACHE, "assets_kvzap.pt"), map_location="cpu", weights_only=True)
    k = torch.load(os.path.join(CACHE, "klt_v1.pt"), map_location="cpu", weights_only=False)
    return dict(w=a["w"].float().to(DEV), b=a["b"].float().to(DEV),
                B=k["head_all"][0].float().to(DEV),        # [36, 2, 8, 128, 128], orthonormal per head
                var=k["head_all"][1].float().to(DEV))      # [36, 2, 8, 128]


def kvzap_scores(li, h):
    """v10.observe_prefill: a bf16 matmul on the layer's post-input_layernorm hidden states."""
    w = CODEC["w"][li].to(dtype=h.dtype)
    b = CODEC["b"][li].to(dtype=h.dtype)
    return F.linear(h[0], w, b).float().T.contiguous()          # [kv_heads, T]


@torch.no_grad()
def target_matrices(model, cfg, nlayer):
    """M[l][j][h] = B^T W_h^T W_h B, the Gram matrix of the decode map W_h in the codec's basis."""
    H, g = cfg.num_key_value_heads, cfg.num_attention_heads // cfg.num_key_value_heads
    M = [[[None] * H for _ in (0, 1)] for _ in range(nlayer)]
    for l in range(nlayer):
        a = model.model.layers[l].self_attn
        Wq = a.q_proj.weight.detach().float().view(cfg.num_attention_heads, cfg.head_dim, -1)
        Wo = a.o_proj.weight.detach().float().view(-1, cfg.num_attention_heads, cfg.head_dim)
        for h in range(H):
            qh = [g * h + i for i in range(g)]
            A = (sum(Wq[i] @ Wq[i].T for i in qh), sum(Wo[:, i, :].T @ Wo[:, i, :] for i in qh))
            for j in (0, 1):
                B = CODEC["B"][l, j, h]
                M[l][j][h] = (B.T @ A[j] @ B).contiguous()
    return [[torch.stack(M[l][j]) for j in (0, 1)] for l in range(nlayer)]


# ------------------------------------------------------------------ compress one (layer, kind)
@torch.no_grad()
def compress_block(l, j, src, mask_l, steps, nctx, mode, repair, st):
    """Quantise (and optionally re-round) one layer's kept K or V rows.

    Returns [nkv, nctx, d] where slot 0..SINK-1 are the sink rows and SINK+i is the i-th kept body row of
    that head, ascending, exactly the compacted layout v10's _layout produces.
    """
    H, d = src.shape[1], src.shape[3]
    nsink = min(SINK, nctx)
    cos, sin = v10.rope_cos_sin(nctx, d, DEV)
    raw = src[0][:, :nctx].float().transpose(0, 1)                   # [nctx, H, d], post-RoPE
    if j == 0:
        raw = v10.rope(raw, cos, sin, inverse=True)                 # the codec stores de-RoPE'd keys
    mu = raw[nsink:].mean(0)
    s = (raw[nsink:] - mu).pow(2).mean((0, 2)).sqrt().clamp_min(1e-6)
    xs = (raw[nsink:] - mu) / s[None, :, None]
    c = object.__new__(v10.KVCompressor)
    c.keep, c.step, c.tailstep, c.rownorm, c.unit = KEEP, (steps[0], steps[1]), TAILSTEP, False, "head"
    rec = c._layout(mask_l[None], min(TAIL, nctx - nsink), steps, (steps[0] * TAILSTEP, steps[1] * TAILSTEP),
                    H, CODEC["var"][l:l + 1])[0][j]
    B_h = CODEC["B"][l, j]
    nrow = rec["rows"].numel()
    out = torch.zeros(H, nctx, d, device=DEV)
    if nsink and mode == "exact":                                   # arm B carries no coding at all
        out[:, :nsink] = raw[:nsink].transpose(0, 1).to(out.dtype)
    elif nsink:                                                     # sink rows: v10's 4-bit row quantiser
        hm = v10.hadamard(d).to(DEV)
        sq = v10.sink_quant(raw[:nsink].reshape(-1, d) @ hm)
        out[:, :nsink] = (v10.sink_dequant(sq, d, DEV) @ hm.T).view(nsink, H, d).permute(1, 0, 2)
    if nrow == 0:
        return out, 0, 0
    x0 = xs[rec["rows"], rec["head"]]
    y = torch.empty(nrow, d, device=DEV)
    for h, (a, m, b) in enumerate(rec["spans"]):
        if b > a:
            y[a:b] = x0[a:b] @ B_h[h]
    cmask, stepr = c._codes(rec, steps[j], steps[j] * TAILSTEP)
    moved = 0
    if mode == "exact":
        yhat = y                                                    # the codec at infinite precision
    else:
        t = y / stepr[:, None]
        q = t.round().clamp(-32767, 32767)
        lo = torch.floor(t)
        other = torch.where(q == lo, lo + 1, lo).clamp(-32767, 32767)     # the neighbouring cell, either side
        yhat = torch.where(cmask, q * stepr[:, None], torch.zeros_like(y))
        if repair:
            Mm, diag, head = M[l][j], M[l][j].diagonal(dim1=-2, dim2=-1), rec["head"]
            for _ in range(2):
                e = yhat - y
                Me = torch.empty_like(e)
                for h, (a, m, b) in enumerate(rec["spans"]):
                    if b > a:
                        Me[a:b] = e[a:b] @ Mm[h]
                dlt = (other - q) * stepr[:, None]
                gain = 2 * dlt * Me + dlt.pow(2) * diag[head]        # change in e^T M e from this move
                flip = (gain < 0) & cmask & (other != q)
                if not flip.any():
                    break
                moved += int(flip.sum())
                q = torch.where(flip, other, q)
                yhat = torch.where(cmask, q * stepr[:, None], torch.zeros_like(y))
    st["moved"] += moved
    st["symbols"] += int(cmask.sum())
    st["rows"] += nrow
    xhat = torch.empty_like(yhat)
    for h, (a, m, b) in enumerate(rec["spans"]):
        if b > a:
            xhat[a:b] = yhat[a:b] @ B_h[h].T
    for h, (a, m, b) in enumerate(rec["spans"]):
        if b > a:
            r = xhat[a:b] * s[h] + mu[h]
            if j == 0:
                pos = nsink + rec["rows"][a:b]
                r = v10.rope(r, cos[pos, 0], sin[pos, 0])
            out[h, nsink:nsink + b - a] = r
    return out, nrow, moved


def pack_cache(kv, mask, steps, nctx, mode, repair, st):
    """One arm's whole cache: per layer [nkv, nctx, d] for K and V, plus each head's valid slot count."""
    nl, H = len(kv), kv[0][0].shape[1]
    blocks, valid = {}, {}
    for l in range(nl):
        blocks[l] = [compress_block(l, j, kv[l][j], mask[l], steps, nctx, mode, repair, st)[0] for j in (0, 1)]
        keep = mask[l].nonzero()                                    # [rows, 2] (head, body row), head-major
        v = torch.zeros(H, dtype=torch.long, device=DEV)
        for h in range(H):
            v[h] = int((keep[:, 0] == h).sum())
        valid[l] = v + min(SINK, nctx)
    return blocks, valid


@torch.no_grad()
def build_past(blocks, valid, Wn):
    """Pad every head to a common axis; the window is entirely after the compressed region, so all
    compressed slots are visible and only the window is causal."""
    nl, H, d = len(blocks), blocks[0][0].shape[0], blocks[0][0].shape[-1]
    Lmax = int(max(int(v.max()) for v in valid.values()))
    K = Lmax + Wn
    past, mask = {}, {}
    win_ok = torch.arange(Wn, device=DEV)[None, :] <= torch.arange(Wn, device=DEV)[:, None]   # [Wn, Wn]
    for l in range(nl):
        kk = torch.zeros(1, H, Lmax, d, dtype=torch.bfloat16, device=DEV)
        vv = torch.zeros(1, H, Lmax, d, dtype=torch.bfloat16, device=DEV)
        ok = torch.zeros(1, H, Wn, K, dtype=torch.bool, device=DEV)
        ok[0, :, :, Lmax:] = win_ok                                  # the window is causal, every head alike
        for h in range(H):
            r = int(valid[l][h])
            kk[0, h, :r] = blocks[l][0][h, :r].to(torch.bfloat16)
            vv[0, h, :r] = blocks[l][1][h, :r].to(torch.bfloat16)
            ok[0, h, :, :r] = True                                   # every kept slot is before every query
        past[l] = (kk, vv)
        mask[l] = torch.zeros(1, H, Wn, K, dtype=torch.bfloat16, device=DEV).masked_fill(~ok, float("-inf"))
    return past, mask


# ------------------------------------------------------------------ metrics
def compare(ref, got, nxt):
    """ref, got: [T, vocab] float32 logits; nxt: the true next token at each position."""
    a = torch.log_softmax(ref, -1)
    b = torch.log_softmax(got, -1)
    kl = (a.exp() * (a - b)).sum(-1)                                # KL(A || X) per position
    return dict(kl=float(kl.mean()), kl_p95=float(kl.quantile(0.95)),
                agree=float((ref.argmax(-1) == got.argmax(-1)).float().mean()),
                nll=float(-b.gather(1, nxt[:, None]).mean()),
                nll_ref=float(-a.gather(1, nxt[:, None]).mean()))


@torch.no_grad()
def run_item(model, cfg, item, args):
    ids = item["ids"]
    n, Wn = ids.shape[1], args.window
    nctx = n - Wn
    t0 = time.time()
    scores, cap = [], {}
    ref = forward_layers(model, ids, 0, cap=cap, scores=scores, logit_at=(nctx, n - 1))   # arm A, full teacher
    kv = [(cap[l][0], cap[l][1]) for l in range(cfg.num_hidden_layers)]
    del cap
    torch.cuda.empty_cache()
    S = torch.stack(scores)[:, :, :nctx]           # the codec scores the compressed region only
    c = object.__new__(v10.KVCompressor)
    c.keep, c.unit = args.keep, "head"
    mask = c._select(S, min(SINK, nctx), max(nctx - min(SINK, nctx), 0), min(TAIL, nctx))
    t_pre = time.time() - t0
    win = ids[:, nctx:]
    nxt = ids[0, nctx + 1:n]

    arms, steps = {}, (STEPS["K"], STEPS["V"])
    for arm, mode, scale, repair in (("B", "exact", 1.0, False), ("C", "round", 1.0, False),
                                     ("D", "round", 1.0, True), ("E", "round", args.e_scale, True)):
        st = dict(moved=0, symbols=0, rows=0)
        tr = time.time()
        stp = (steps[0] * scale, steps[1] * scale)
        blocks, valid = pack_cache(kv, mask, stp, nctx, mode, repair, st)
        t_rep = time.time() - tr
        past, m = build_past(blocks, valid, Wn)
        got = forward_layers(model, win, nctx, past=past, mask=m)
        arms[arm] = dict(step=list(stp), repair=repair, moved=st["moved"], symbols=st["symbols"],
                         rows=st["rows"], moved_frac=st["moved"] / max(st["symbols"], 1), t_repair=t_rep,
                         **compare(ref, got[:-1], nxt))
        del blocks, valid, past, m, got
        torch.cuda.empty_cache()
    del kv
    torch.cuda.empty_cache()
    return dict(id=item["id"], task=item["task"], n=n, nctx=nctx, window=Wn, npos=int(nxt.numel()),
                kept_frac=float(mask.float().mean()), t_prefill=t_pre, arms=arms)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--tasks", default="niah_single_1,niah_multikey_2,vt,cwe")
    ap.add_argument("--skip", type=int, default=2)
    ap.add_argument("--items", type=int, default=4)
    ap.add_argument("--keep", type=float, default=KEEP)
    ap.add_argument("--window", type=int, default=WIN)
    ap.add_argument("--e-scale", type=float, default=2.0)
    ap.add_argument("--dry-run", action="store_true", help="CPU: shapes and the repair on a synthetic cache")
    ap.add_argument("--out", default=os.path.join(OUT, "n9b.json"))
    args = ap.parse_args()

    global CODEC, M
    CODEC = make_codec()
    log(f"codec from {CACHE}: basis {tuple(CODEC['B'].shape)} on {DEV}")
    if args.dry_run:
        return dry_run(args)

    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    d = snapshot_download("simonjegou/ruler", repo_type="dataset", revision=RULER_REV,
                          allow_patterns=["16384/*"], local_files_only=True)
    os.environ["KVH_DATA"] = d                      # harness binds DATA at import time
    import harness
    items = harness.load_items([16384], 1, "kvh", args.skip)
    want = set(args.tasks.split(","))
    items = [it for it in items if it["task"] in want][:args.items]
    tok = AutoTokenizer.from_pretrained(args.model, revision=REV)
    sep = "\u2063KVHSPLIT\u2063"
    for it in items:
        prompt = tok.apply_chat_template([{"role": "user", "content": it["context"] + sep + it["question"]}],
                                         tokenize=False, add_generation_prompt=True, enable_thinking=False)
        it["ids"] = tok(prompt.split(sep)[0], return_tensors="pt", add_special_tokens=False).input_ids.to(DEV)
    log(f"{len(items)} items, {args.window}-token teacher-forced window, keep {args.keep}")

    model = load_model(args.model)
    cfg = model.config
    log(f"model loaded: {cfg.num_hidden_layers} layers, {cfg.num_attention_heads}/{cfg.num_key_value_heads} heads")
    t0 = time.time()
    M = target_matrices(model, cfg, cfg.num_hidden_layers)
    d0 = M[0][0].diagonal(dim1=-2, dim2=-1)
    off = (M[0][0].pow(2).sum() - d0.pow(2).sum()) / d0.pow(2).sum()
    log(f"target matrices in {time.time() - t0:.0f}s; layer0 K: diag mean {d0.mean():.3f} "
        f"spread {d0.std() / d0.mean():.3f}, off-diagonal/diagonal energy {off:.3f}")

    rows = []
    for it in items:
        r = run_item(model, cfg, it, args)
        rows.append(r)
        log(json.dumps({"id": r["id"], "kept": round(r["kept_frac"], 4),
                        **{f"{a}.{k}": round(r["arms"][a][k], 5) for a in r["arms"] for k in ("kl", "agree")}}))
        json.dump(dict(rows=rows, args=vars(args)), open(args.out, "w"), indent=1)

    agg = {a: {k: sum(r["arms"][a][k] for r in rows) / len(rows)
               for k in ("kl", "kl_p95", "agree", "nll", "nll_ref", "moved_frac", "t_repair", "symbols")}
           for a in ("B", "C", "D", "E")}
    agg["A"] = {"kl": 0.0, "kl_p95": 0.0, "agree": 1.0, "nll": agg["B"]["nll_ref"]}
    agg["kept_frac"] = sum(r["kept_frac"] for r in rows) / len(rows)
    ev, qu = agg["B"]["kl"], agg["C"]["kl"] - agg["B"]["kl"]
    ev_a, qu_a = 1.0 - agg["B"]["agree"], agg["B"]["agree"] - agg["C"]["agree"]
    agg["costs_kl"] = dict(eviction=ev, quant=qu,
                           n9_recovery=(agg["C"]["kl"] - agg["D"]["kl"]) / qu if qu > 0 else None,
                           e_minus_c=agg["E"]["kl"] - agg["C"]["kl"],
                           e_over_c=agg["E"]["kl"] / agg["C"]["kl"] if agg["C"]["kl"] > 0 else None)
    agg["costs_argmax"] = dict(eviction=ev_a, quant=qu_a,
                               n9_recovery=(agg["D"]["agree"] - agg["C"]["agree"]) / qu_a if qu_a > 0 else None,
                               e_minus_c=agg["C"]["agree"] - agg["E"]["agree"])
    json.dump(dict(agg=agg, rows=rows, args=vars(args), cache=CACHE), open(args.out, "w"), indent=1)
    log("AGG kl     " + json.dumps(agg["costs_kl"]))
    log("AGG argmax " + json.dumps(agg["costs_argmax"]))


def dry_run(args):
    """CPU: the mask, the compacted layout, the repair and the padded past, on a synthetic cache."""
    torch.manual_seed(0)
    nl, H, d, nctx = 2, 8, 128, 2048
    cfg = type("C", (), dict(num_hidden_layers=nl, num_attention_heads=16, num_key_value_heads=H, head_dim=d))
    kv = [[torch.randn(1, H, nctx, d, dtype=torch.bfloat16), torch.randn(1, H, nctx, d, dtype=torch.bfloat16)]
          for _ in range(nl)]
    S = torch.randn(nl, H, nctx)
    c = object.__new__(v10.KVCompressor)
    c.keep, c.unit = args.keep, "head"
    mask = c._select(S, SINK, nctx - SINK, TAIL)
    print("keep mask", tuple(mask.shape), "kept", round(float(mask.float().mean()), 4))
    global M
    M = [[torch.stack([torch.eye(d) + torch.randn(d, d) * 0.1 for _ in range(H)]) for _ in (0, 1)]
         for _ in range(nl)]
    M = [[(m + m.transpose(-1, -2)) / 2 for m in ml] for ml in M]
    for arm, mode, scale, repair in (("B", "exact", 1.0, False), ("C", "round", 1.0, False),
                                     ("D", "round", 1.0, True), ("E", "round", 2.0, True)):
        st = dict(moved=0, symbols=0, rows=0)
        blocks, valid = pack_cache(kv, mask, (0.5 * scale, 0.7 * scale), nctx, mode, repair, st)
        assert all(int(v.max()) <= nctx for v in valid.values())
        past, m = build_past(blocks, valid, 64)
        print(arm, "symbols", st["symbols"], "moved_frac", round(st["moved"] / max(st["symbols"], 1), 4),
              "slots", [int(v[0]) for v in valid.values()], "mask", tuple(m[0].shape),
              "finfo", bool(torch.isfinite(m[0]).any()), "nan", bool(torch.isnan(m[0]).all(0).any()))
        # every real slot must be readable by every query, every padded slot must be -inf
        r0, Lm = int(valid[0][0]), past[0][0].shape[2]
        assert (m[0][0, 0, :, :r0] == 0).all()
        assert (m[0][0, 0, :, r0:Lm] == float("-inf")).all()
        # the window part must be causal: strictly-above the diagonal masked, everything else readable
        wm, ut = m[0][0, 0, :, Lm:], torch.ones(Wn := m[0].shape[2], m[0].shape[2], dtype=torch.bool).triu(1)
        assert (wm[ut] == float("-inf")).all() and (wm[~ut] == 0).all()
        # a padded slot must contribute nothing: softmax over an all -inf head would NaN
        assert not torch.isnan(m[0]).any()
    print("dry run ok")


if __name__ == "__main__":
    main()
