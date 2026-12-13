"""C arm: are the kept KV rows a trainable parameter, or just a subset of the original?

The selector does not change (KVzap-Linear global top-K, v16's rule) and the decoder does not change (a plain
tensor).  What changes is the *value* of the rows that survive: they are optimised so that the compressed cache
reproduces the full cache's next-token distribution on a probe.  No dropped row comes back and no extra bit is
spent, so any gain is a gain of the retained representation itself.

One item, one keep (0.03), `--steps` gradient steps on the kept K and V rows only, loss = mean KL(teacher||student)
over probe positions.  Teacher = the full 16k cache; student = the same cache with only the kept rows present,
exactly as the judge's decode path sees it (a per-head mask over the compact kept rows).

The two probes are deliberately different types:
  train     the context's own restatement: an instruction plus a verbatim span of the cache's own token ids;
  held-out  text the model generates after the context (a continuation and a self-written Q&A), which is not a
            copy task and is unrelated to the RULER question.

Scale is a frozen-value ruler: the same held-out probe against keep 0.03/0.05/0.08/0.12 with the original row
values, so the trained arm's held-out KL converts into an equivalent keep.

Everything is a flag; the job writes out/train_rows.json.
"""
import argparse
import glob
import json
import math
import os
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import AttentionMaskInterface, sdpa_mask
from transformers.modeling_utils import AttentionInterface

MODEL = "Qwen/Qwen3-8B"
REV = "b968826d9c46dd6066d109eabc6255188de91218"
SINK = 4          # v16 keeps the first tokens verbatim, outside the budget
TAIL = 128        # v16 forces the last tokens; at 16k that is 26 % of the keep-0.03 budget

TR = {"mask": None}
DEV = {"d": "cuda"}


def peak():
    return torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def kvh_attention(module, query, key, value, attention_mask, **kw):
    """Prefill (TR['mask'] is None) is the harness's path; a probe pass uses an explicit per-head mask."""
    m = TR["mask"]
    if m is None:
        return sdpa_attention_forward(module, query, key, value, attention_mask, **kw)
    m = m[module.layer_idx]
    hq, hk = query.shape[1], key.shape[1]
    g = hq // hk
    am = m[:, None].expand(hk, g, *m.shape[1:]).reshape(hq, *m.shape[1:]).unsqueeze(0)
    out = F.scaled_dot_product_attention(query, key, value, attn_mask=am, scale=module.scaling, enable_gqa=True)
    return out.transpose(1, 2).contiguous(), None


torch.backends.cuda.enable_cudnn_sdp(False)
AttentionInterface.register("tr", kvh_attention)
AttentionMaskInterface.register("tr", sdpa_mask)


def cache_home():
    return os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")


def find(pattern, what):
    g = sorted(glob.glob(os.path.join(cache_home(), "huggingface", "hub", pattern)))
    if not g:
        raise SystemExit(f"no {what} in the HF cache under {cache_home()}")
    return g[-1].rstrip("/")


def data_dir():
    d = os.environ.get("KVH_DATA", "")
    if d and os.path.isdir(d):
        return d
    d = find("datasets--simonjegou--ruler/snapshots/*", "ruler snapshot")
    assert os.path.exists(os.path.join(d, "16384", "test-00000-of-00001.parquet")), d
    return d


def kvzap_weights():
    store = os.environ.get("KVH_STORE") or os.path.join(cache_home(), "kvh-lowrank")
    p = os.path.join(store, "assets_kvzap.pt")
    if not os.path.exists(p):
        raise SystemExit(f"{p} is missing; the job cannot score without the KVzap-Linear probe")
    d = torch.load(p, map_location="cpu", weights_only=False)
    return d["w"].float(), d["b"].float(), d.get("source", "?")


def load_item(d, length, task, skip):
    import random

    import pyarrow.parquet as pq
    rows = pq.read_table(os.path.join(d, str(length), "test-00000-of-00001.parquet")).to_pylist()
    sel = [r for r in rows if r["task"] == task]
    random.Random(f"kvh-{length}-{task}").shuffle(sel)
    if len(sel) <= skip:
        raise SystemExit(f"no {task} row {skip} at {length}")
    return sel[skip]


def context_ids(tok, context):
    """The judge's question-agnostic prefill: the chat prefix plus the context, nothing else."""
    sep = "\u2063KVHSPLIT\u2063"
    msgs = [{"role": "user", "content": context + sep + "x"}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pre = prompt.split(sep)[0]
    return tok(pre, return_tensors="pt", add_special_tokens=False).input_ids.to(DEV["d"])


def select(score, keep):
    """v16's `_select`, unit=head: sink verbatim, tail forced, one global budget over (layer, head, body token)."""
    L, H, n = score.shape
    nsink = min(SINK, n)
    nbody = n - nsink
    body = score[:, :, nsink:].clone()
    ntail = min(TAIL, nbody)
    if ntail:
        body[:, :, nbody - ntail:] = float("inf")
    flat = body.reshape(-1)
    total = flat.numel()
    m = min(total, max(int(round(keep * total)), L * H * ntail))
    k = torch.zeros(total, dtype=torch.bool, device=flat.device)
    k[flat.argsort(descending=True)[:m]] = True
    full = torch.zeros(L, H, n, dtype=torch.bool, device=body.device)
    full[:, :, :nsink] = True
    full[:, :, nsink:] = k.view(L, H, nbody)
    return full, dict(keep=keep, slots=int(full.sum()), frac=float(full.sum()) / (L * H * n),
                      body_frac=float(k.sum()) / (L * H * nbody) if nbody else 0.0,
                      per_head_min=int(full.sum(-1).min()), per_head_max=int(full.sum(-1).max()))


def gather(kv, keepmask):
    """Compact per-head rows: idx[l] is [H, m_l] padded, valid[l] is [H, m_l] bool."""
    idx, valid, kmax = [], [], []
    for l, (k, _) in enumerate(kv):
        H = k.shape[1]
        cols = [torch.nonzero(keepmask[l, h]).squeeze(1) for h in range(H)]
        m = max(int(c.numel()) for c in cols)
        ix = torch.zeros(H, m, dtype=torch.long, device=k.device)
        ok = torch.zeros(H, m, dtype=torch.bool, device=k.device)
        for h, c in enumerate(cols):
            ix[h, :c.numel()] = c
            ok[h, :c.numel()] = True
        idx.append(ix)
        valid.append(ok)
        kmax.append(m)
    return idx, valid, kmax


def compact(kv, idx, valid, kmax, train):
    """Kc/Vc: [1, H, m_l, d].  Kept values start at the originals; padding rows are zero and masked out."""
    Kc, Vc = [], []
    for l, (k, v) in enumerate(kv):
        H, d = k.shape[1], k.shape[3]
        g = idx[l][:, :, None].expand(H, kmax[l], d)
        Kc.append(k[0].gather(1, g).unsqueeze(0).clone().contiguous().requires_grad_(train))
        Vc.append(v[0].gather(1, g).unsqueeze(0).clone().contiguous().requires_grad_(train))
    return Kc, Vc


def probe_mask(valid, kmax, L):
    """[H, L, m+L] bool: every query row sees the valid kept rows, and the probe block is causal."""
    tril = torch.ones(L, L, dtype=torch.bool, device=valid[0].device).tril()
    out = []
    for ok, m in zip(valid, kmax):
        am = torch.zeros(ok.shape[0], L, m + L, dtype=torch.bool, device=ok.device)
        am[:, :, :m] = ok[:, None, :]
        am[:, :, m:] = tril
        out.append(am)
    return out


def teacher_mask(n, L, device, layers):
    tril = torch.ones(L, L, dtype=torch.bool, device=device).tril()
    am = torch.ones(1, L, n + L, dtype=torch.bool, device=device)
    am[:, :, n:] = tril
    return [am.expand(8, L, n + L) for _ in range(layers)]


def forward_probe(model, Kc, Vc, probe, n):
    Lp = probe.shape[1]
    cache = DynamicCache()
    for l in range(len(Kc)):
        cache.update(Kc[l], Vc[l], l)
    pos = torch.arange(n, n + Lp, device=probe.device)
    out = model(input_ids=probe, past_key_values=cache, use_cache=True,
                position_ids=pos[None], cache_position=pos).logits
    return out[0].float()


def score_probe(model, Kc, Vc, mask, probe, n, tl, tp):
    TR["mask"] = mask
    with torch.no_grad():
        s = forward_probe(model, Kc, Vc, probe, n)
    TR["mask"] = None
    sl = torch.log_softmax(s, -1)
    kl = (tp * (tl - sl)).sum(-1)
    agree = (tl.argmax(-1) == s.argmax(-1)).float()
    del s, sl
    return dict(kl=float(kl.mean()), kl_p90=float(kl.quantile(0.9)), top1=float(agree.mean()))


def dists(logits):
    tl = torch.log_softmax(logits, -1)
    return tl, tl.exp()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--length", type=int, default=16384)
    ap.add_argument("--task", default="niah_single_1")
    ap.add_argument("--skip", type=int, default=2)
    ap.add_argument("--keep", type=float, default=0.03)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--train-len", type=int, default=512)
    ap.add_argument("--heldout-len", type=int, default=320)
    ap.add_argument("--budget-s", type=float, default=430.0)
    ap.add_argument("--ruler", default="0.03,0.05,0.08,0.12")
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--revision", default=REV)
    ap.add_argument("--kvzap", type=int, default=1)
    ap.add_argument("--ctx-tokens", type=int, default=0, help="cap the prefill length (smoke only)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))), "out", "train_rows.json"))
    a = ap.parse_args()

    t0 = time.time()
    DEV["d"] = a.device
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    item = load_item(data_dir(), a.length, a.task, a.skip)
    log(f"item {item['task']} s16, context {len(item['context'])} chars")

    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, revision=a.revision, dtype=torch.bfloat16, attn_implementation="tr",
        **({"device_map": a.device} if torch.cuda.is_available() else {})).eval()
    if not torch.cuda.is_available():
        model = model.to(a.device)
    model.requires_grad_(False)
    nl_model = len(model.model.layers)
    if a.kvzap:
        w, b, kzsrc = kvzap_weights()
        if w.shape[0] != nl_model or w.shape[2] != model.config.hidden_size:
            raise SystemExit(f"kvzap scores {tuple(w.shape)} for {nl_model} layers, "
                             f"hidden {model.config.hidden_size}")
        w, b = w.to(a.device), b.to(a.device)
        log(f"kvzap {kzsrc} w{tuple(w.shape)}")
    else:
        w = b = None
        log("kvzap disabled: the smoke uses random scores, so only the plumbing is under test")
    log(f"model loaded {time.time() - t0:.0f}s peak={peak():.1f}GB")

    # ---- prefill once: full cache + KVzap score per (layer, head, token) -------------------------------
    ctx = context_ids(tok, item["context"])
    if a.ctx_tokens:
        ctx = ctx[:, :a.ctx_tokens]
    n = ctx.shape[1]
    seen = {}
    g = torch.Generator(device=a.device).manual_seed(7)

    def observe(li, hidden):
        if a.kvzap:
            seen[li] = F.linear(hidden[0].float(), w[li], b[li]).T.contiguous()
        else:
            seen[li] = torch.rand(model.config.num_key_value_heads, hidden.shape[1], device=hidden.device,
                                  generator=g, dtype=torch.float32)

    hooks = [layer.self_attn.register_forward_pre_hook(
        lambda mod, args, kwargs, i=i: observe(i, kwargs["hidden_states"]), with_kwargs=True)
        for i, layer in enumerate(model.model.layers)]
    with torch.no_grad():
        cache = DynamicCache()
        model(input_ids=ctx, past_key_values=cache, use_cache=True, logits_to_keep=1)
    for h in hooks:
        h.remove()
    kv = [(layer.keys.contiguous(), layer.values.contiguous()) for layer in cache.layers]
    del cache, ctx
    torch.cuda.empty_cache()
    nl = len(kv)
    score = torch.stack([seen[i] for i in range(nl)])
    del seen
    log(f"prefill n={n} layers={nl} kv={sum(k.numel() + v.numel() for k, v in kv) * 2 / 2**30:.2f}GB "
        f"{time.time() - t0:.0f}s peak={peak():.1f}GB")

    # ---- probes --------------------------------------------------------------------------------------
    cids = tok(item["context"], add_special_tokens=False).input_ids
    mid = max(0, len(cids) // 2)
    mid = min(mid, max(0, len(cids) - a.train_len))
    instr = "Repeat the following passage from the previous text exactly, character for character:\n\n"
    head = tok(instr, add_special_tokens=False).input_ids
    train_probe = torch.tensor([head + cids[mid:mid + a.train_len]], device=DEV["d"])
    log(f"train probe (restatement): instruction + context tokens [{mid}:{mid + a.train_len}] "
        f"= {train_probe.shape[1]} tokens")

    tail_gen = []
    with torch.no_grad():
        c2 = DynamicCache()
        for l in range(nl):
            c2.update(kv[l][0], kv[l][1], l)
        for ask, mx in (("\n\nContinue the previous text in two sentences, using its own wording.", 72),
                        ("\n\nAsk one question about the previous text, then answer it in one sentence.", 96)):
            ids = tok(ask, return_tensors="pt", add_special_tokens=False).input_ids.to(DEV["d"])
            o = model(input_ids=ids, past_key_values=c2, use_cache=True,
                      position_ids=torch.arange(n, n + ids.shape[1], device=DEV["d"])[None])
            cur = o.logits[:, -1].argmax(-1, keepdim=True)
            pos = n + ids.shape[1]
            gen = []
            for _ in range(mx):
                o = model(input_ids=cur, past_key_values=c2, use_cache=True,
                          position_ids=torch.tensor([[pos]], device=DEV["d"]))
                cur = o.logits[:, -1].argmax(-1, keepdim=True)
                gen.append(int(cur))
                pos += 1
            tail_gen.append(tok.decode(gen, skip_special_tokens=True))
        del c2
    held_probe = tok("\n\n" + tail_gen[0] + "\n\n" + tail_gen[1], return_tensors="pt",
                     add_special_tokens=False).input_ids.to(DEV["d"])
    held_probe = held_probe[:, :a.heldout_len]
    log(f"held-out probe (model-generated): {held_probe.shape[1]} tokens, {time.time() - t0:.0f}s")

    def teacher(probe):
        Lp = probe.shape[1]
        TR["mask"] = teacher_mask(n, Lp, probe.device, nl)
        with torch.no_grad():
            c = DynamicCache()
            for l in range(nl):
                c.update(kv[l][0], kv[l][1], l)
            pos = torch.arange(n, n + Lp, device=probe.device)
            lg = model(input_ids=probe, past_key_values=c, use_cache=True,
                       position_ids=pos[None], cache_position=pos).logits[0].float()
        TR["mask"] = None
        del c
        torch.cuda.empty_cache()
        return lg

    t_logits, h_logits = teacher(train_probe), teacher(held_probe)
    t_tl, t_tp = dists(t_logits)
    h_tl, h_tp = dists(h_logits)
    log(f"teacher logits done {time.time() - t0:.0f}s peak={peak():.1f}GB")

    # ---- frozen-value ruler ---------------------------------------------------------------------------
    ruler = [float(x) for x in a.ruler.split(",")]
    points = []
    arms = {}
    for keep in ruler:
        mask, meta = select(score, keep)
        idx, valid, kmax = gather(kv, mask)
        Kc, Vc = compact(kv, idx, valid, kmax, False)
        mh = probe_mask(valid, kmax, held_probe.shape[1])
        mt = probe_mask(valid, kmax, train_probe.shape[1])
        h = score_probe(model, Kc, Vc, mh, held_probe, n, h_tl, h_tp)
        t = score_probe(model, Kc, Vc, mt, train_probe, n, t_tl, t_tp)
        points.append(dict(meta, held=h, train=t))
        log(f"ruler keep {keep:.2f}: slots {meta['slots']} body {meta['body_frac']:.4f} "
            f"held_KL {h['kl']:.4f} top1 {h['top1']:.3f} | train_KL {t['kl']:.4f} top1 {t['top1']:.3f}")
        arms[keep] = [mask, idx, valid, kmax, Kc, Vc, mh, mt]
        if keep != a.keep:
            arms[keep][4] = arms[keep][5] = None
        torch.cuda.empty_cache()

    mask, idx, valid, kmax, Kc, Vc, mh, mt = arms[a.keep]
    # The ruler built these detached; the arm under test is the same tensors as leaves.
    for _t in Kc + Vc:
        _t.requires_grad_(True)
    frozen_held = points[ruler.index(a.keep)]["held"]
    frozen_train = points[ruler.index(a.keep)]["train"]

    # ---- train the kept rows --------------------------------------------------------------------------
    params = Kc + Vc
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.999), weight_decay=0.0)
    warm = max(1, min(50, a.steps // 20))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * (0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, a.steps))))))
    k0 = [k.detach().clone() for k in Kc]
    v0 = [v.detach().clone() for v in Vc]
    TR["mask"] = mt
    curve = []
    done, t_train = 0, time.time()
    for step in range(a.steps):
        opt.zero_grad(set_to_none=True)
        s = forward_probe(model, Kc, Vc, train_probe, n)
        loss = (t_tp * (t_tl - torch.log_softmax(s, -1))).sum(-1).mean()
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        done = step + 1
        if step % 25 == 0 or step == a.steps - 1:
            curve.append(dict(step=step, kl=float(loss.detach()), gnorm=float(gn), lr=sched.get_last_lr()[0]))
            log(f"step {step:4d} kl {float(loss.detach()):.4f} gnorm {float(gn):.3f} "
                f"lr {sched.get_last_lr()[0]:.2e} [{time.time() - t_train:.0f}s]")
        del s, loss
        if time.time() - t_train > a.budget_s:
            log(f"budget {a.budget_s:.0f}s hit at step {done}, stopping")
            break
    TR["mask"] = None
    secs = time.time() - t_train
    with torch.no_grad():
        dk = sum(float(((k - k0[i]).norm() ** 2).sum()) for i, k in enumerate(Kc))
        bk = sum(float((k0[i].norm() ** 2).sum()) for i in range(len(Kc)))
        dv = sum(float(((v - v0[i]).norm() ** 2).sum()) for i, v in enumerate(Vc))
        bv = sum(float((v0[i].norm() ** 2).sum()) for i in range(len(Vc)))
    log(f"trained {done} steps in {secs:.0f}s ({done / max(secs, 1e-9):.2f} steps/s) "
        f"rel|dK| {math.sqrt(dk / bk):.4f} rel|dV| {math.sqrt(dv / bv):.4f}")

    # ---- score the trained arm ------------------------------------------------------------------------
    trained_held = score_probe(model, Kc, Vc, mh, held_probe, n, h_tl, h_tp)
    trained_train = score_probe(model, Kc, Vc, mt, train_probe, n, t_tl, t_tp)
    log(f"trained: held_KL {trained_held['kl']:.4f} top1 {trained_held['top1']:.3f} | "
        f"train_KL {trained_train['kl']:.4f} top1 {trained_train['top1']:.3f}")

    # ---- equivalent keep ------------------------------------------------------------------------------
    xs = [math.log(p["keep"]) for p in points]
    ys = [p["held"]["kl"] for p in points]

    def equiv(kl):
        if kl <= min(ys):
            return ruler[ys.index(min(ys))]
        if kl >= max(ys):
            return ruler[ys.index(max(ys))]
        for i in range(len(xs) - 1):
            if ys[i] >= kl >= ys[i + 1]:
                f = (ys[i] - kl) / (ys[i] - ys[i + 1])
                return math.exp(xs[i] + f * (xs[i + 1] - xs[i]))
        for i in range(len(xs) - 1):
            if ys[i] <= kl <= ys[i + 1]:
                f = (kl - ys[i]) / (ys[i + 1] - ys[i])
                return math.exp(xs[i] + f * (xs[i + 1] - xs[i]))
        return float("nan")

    eq = equiv(trained_held["kl"])
    train_kl_drop = frozen_train["kl"] - trained_train["kl"]
    held_kl_drop = frozen_held["kl"] - trained_held["kl"]
    if train_kl_drop > 0.05 * frozen_train["kl"] and held_kl_drop <= 0.02 * frozen_held["kl"]:
        verdict = "DEAD: overfits the restatement, the held-out probe does not move"
    elif eq >= 0.06:
        verdict = "PROMISING: the mechanism exists, engineering the B/D arms is worth it"
    elif eq >= 0.04:
        verdict = "EDGE"
    else:
        verdict = "DEAD: 1000 steps does not buy a third of the rows, the mechanism does not exist"

    out = dict(
        arm="C: kept rows as trainable parameters", agent="ds-TRAIN", date=time.strftime("%Y-%m-%d"),
        branch="research/ds-latent", question="can gradient descent on the retained KV rows absorb the dropped rows",
        setup=dict(model=MODEL, revision=REV, item=dict(task=item["task"], length=a.length, skip=a.skip, n=n),
                   selector="KVzap-Linear global top-K, v16 _select unit=head, sink 4 + forced tail 128",
                   keep=a.keep, steps=a.steps, steps_done=done, steps_per_s=round(done / max(secs, 1e-9), 3),
                   lr=a.lr, train_probe="restatement: instruction + verbatim context token span",
                   train_probe_tokens=int(train_probe.shape[1]),
                   heldout_probe="model-generated continuation + self-written Q&A after the context",
                   heldout_probe_tokens=int(held_probe.shape[1]),
                   heldout_probe_text=tail_gen, loss="mean KL(teacher||student) over probe positions",
                   teacher="full 16k cache", params=2 * int(mask.sum()), dtype="bf16 model, fp32 rows",
                   gpus=a.gpus, wall_s=round(time.time() - t0, 1),
                   su=round(a.gpus * (time.time() - t0) / 3600 * 60, 2)),
        ruler=points, frozen=dict(held=frozen_held, train=frozen_train),
        trained=dict(held=trained_held, train=trained_train,
                     rel_dK=round(math.sqrt(dk / bk), 5), rel_dV=round(math.sqrt(dv / bv), 5)),
        equivalent_keep=round(eq, 4),
        overfit=dict(train_kl_drop=round(train_kl_drop, 5), held_kl_drop=round(held_kl_drop, 5),
                     train_rel=round(train_kl_drop / max(frozen_train["kl"], 1e-9), 4),
                     held_rel=round(held_kl_drop / max(frozen_held["kl"], 1e-9), 4)),
        curve=curve,
        decision=dict(rule={"promising": "equivalent keep >= 0.06", "edge": "0.04-0.06",
                            "dead": "< 0.04", "dead_overfit": "train KL falls, held-out KL does not"},
                      verdict=verdict),
    )
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    log(f"wrote {a.out}")
    log(f"VERDICT {verdict} (equivalent keep {eq:.4f}, frozen held KL {frozen_held['kl']:.4f} -> "
        f"trained {trained_held['kl']:.4f})")


if __name__ == "__main__":
    main()
