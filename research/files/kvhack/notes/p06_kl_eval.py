"""P06 CPU reference: a next-token KL evaluator for where to spend quantization precision at a fixed bit budget.

The compressor side reads only the public context. It prefills the context, keeps a fixed mask, quantizes the kept
rows with one step per (layer, KV head, K/V), and decodes them for real (symbols -> rows, keys re-rotated at their
original positions). Short, non-overlapping segments of the context are then replayed after the cache, behind a fixed
prompt. A segment's input is the prompt plus its tokens except the last, so no position sees the token it predicts or
anything later. The teacher is the full cache, the student the decoded one; the score is KL(teacher || student) of the
next-token distribution, averaged over the segment's positions.

Candidates spend the same estimated bits (zeroth-order column entropy of the symbols) and differ only in where the
precision goes: uniform, one layer finer, one GQA group finer, K finer, V finer. The rest is coarsened by one global
factor fitted to the budget. Segments are split whole by index: 0-2 mod 5 fit (choose), 3 gate (accept against
uniform), 4 held (report only).

Run: python kvhack/notes/p06_kl_eval.py [--seeds 5]. Tests: pytest kvhack/notes/test_p06_kl_eval.py.
Tiny random models and synthetic tokens only; these KL values are not contest scores.
"""
import argparse
import math
import time

import torch
import torch.nn.functional as F
from transformers import DynamicCache, Qwen3Config, Qwen3ForCausalLM
from transformers.masking_utils import AttentionMaskInterface, sdpa_mask
from transformers.modeling_utils import AttentionInterface

SINK = 4
ST = {"mask": None, "queries": None}


def p06_attention(module, query, key, value, attention_mask, **kw):
    """Causal among new tokens; the cache part follows a per-KV-head kept mask (None keeps everything)."""
    li = module.layer_idx
    if ST["queries"] is not None:
        ST["queries"][li] = query.detach().clone()
    q_len, k_len = query.shape[2], key.shape[2]
    past, hq, hk = k_len - q_len, query.shape[1], key.shape[1]
    causal = torch.ones(q_len, q_len, dtype=torch.bool, device=query.device).tril()
    masks = ST["mask"]
    cache = masks[li] if masks is not None else torch.ones(hk, past, dtype=torch.bool, device=query.device)
    full = torch.cat((cache[:, None, :].expand(hk, q_len, past), causal[None].expand(hk, -1, -1)), -1)
    am = full.repeat_interleave(hq // hk, 0)[None]
    out = F.scaled_dot_product_attention(query, key, value, attn_mask=am, scale=module.scaling, enable_gqa=True)
    return out.transpose(1, 2).contiguous(), None


AttentionInterface.register("p06", p06_attention)
AttentionMaskInterface.register("p06", sdpa_mask)


def build_tiny(seed, layers=4, kv_heads=4, group=2, dim=32, vocab=128, init=0.1):
    """A random Qwen3 with QK-norm and GQA. A larger init than the default gives peaked, layer-dependent outputs."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        cfg = Qwen3Config(vocab_size=vocab, hidden_size=4 * dim, intermediate_size=8 * dim, head_dim=dim,
                          num_hidden_layers=layers, num_attention_heads=group * kv_heads,
                          num_key_value_heads=kv_heads, initializer_range=init,
                          rope_parameters={"rope_type": "default", "rope_theta": 1e6}, attn_implementation="p06")
        return Qwen3ForCausalLM(cfg).eval()


def synthetic_context(vocab, n, seed):
    """Random tokens with repeated short records, so some content recurs at distant positions."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, vocab, (n,), generator=g)
    records = torch.randint(0, vocab, (6, 6), generator=g)
    for start in range(SINK, n - 6, 29):
        ids[start:start + 6] = records[(start // 29) % 6]
    return ids[None]


def rope(model, positions):
    x = torch.zeros(1, positions.numel(), model.config.head_dim)
    return model.model.rotary_emb(x, positions[None])


def rotate(x, cos, sin, inverse=False):
    half = x.shape[-1] // 2
    turned = torch.cat((-x[..., half:], x[..., :half]), -1)
    return x * cos - turned * sin if inverse else x * cos + turned * sin


@torch.no_grad()
def prefill(model, ids, window=16):
    """Full cache (keys post-RoPE, as cached) and a question-agnostic keep score: attention mass each key receives
    from the last `window` context queries, summed over the GQA group."""
    ST.update(mask=None, queries={})
    try:
        cache = DynamicCache()
        model.model(input_ids=ids, past_key_values=cache, use_cache=True)
        queries = ST["queries"]
    finally:
        ST.update(mask=None, queries=None)
    kv = [(layer.keys.float().clone(), layer.values.float().clone()) for layer in cache.layers]
    n, scores = ids.shape[1], []
    for li, (k, _) in enumerate(kv):
        q = queries[li][0, :, -window:].float()
        hk = k.shape[1]
        logit = q.view(hk, -1, *q.shape[1:]) @ k[0, :, None].transpose(-1, -2) / math.sqrt(k.shape[-1])
        rows = torch.arange(n - window, n)
        logit = logit.masked_fill(torch.arange(n)[None, :] > rows[:, None], -float("inf"))
        scores.append(logit.softmax(-1).sum((1, 2)))
    return kv, torch.stack(scores)


def keep_mask(scores, keep, tail):
    """Same number of kept rows per (layer, KV head): sinks, the last `tail` tokens and the top scored body rows."""
    L, H, n = scores.shape
    body = scores.clone()
    body[..., :SINK] = -float("inf")
    body[..., n - tail:] = -float("inf")
    count = max(0, round(keep * n) - SINK - tail)
    mask = torch.zeros(L, H, n, dtype=torch.bool)
    mask.scatter_(-1, body.topk(count, -1).indices, True)
    mask[..., :SINK] = mask[..., n - tail:] = True
    return mask


def encode(model, kv, mask, steps):
    """Quantize kept non-sink rows: de-RoPE K, standardize each column over the kept rows, round to `steps`
    [L, H, 2] (in standard deviations). Sinks stay fp16. Returns the payload the decoder needs."""
    n = kv[0][0].shape[2]
    cos, sin = rope(model, torch.arange(n))
    out = []
    for l, pair in enumerate(kv):
        layer = []
        for j, x in enumerate(pair):
            x = x[0]
            if j == 0:
                x = rotate(x, cos, sin, inverse=True)
            heads = []
            for h in range(x.shape[0]):
                rows = mask[l, h].clone()
                rows[:SINK] = False
                y = x[h, rows]
                mu, sd = y.mean(0).half(), y.std(0, unbiased=False).clamp_min(1e-6).half()
                sym = ((y - mu.float()) / sd.float() / float(steps[l, h, j])).round().to(torch.int32)
                heads.append(dict(sym=sym, mu=mu, sd=sd, sink=x[h, :SINK].half()))
            layer.append(heads)
        out.append(layer)
    return dict(layers=out, mask=mask.clone(), steps=steps.float().clone(), n=n)


def decode(model, payload):
    """Rows from symbols only, keys re-rotated at their original positions; dropped rows are zero and masked."""
    n, mask, steps = payload["n"], payload["mask"], payload["steps"]
    cos, sin = rope(model, torch.arange(n))
    kv = []
    for l, layer in enumerate(payload["layers"]):
        pair = []
        for j, heads in enumerate(layer):
            x = torch.zeros(len(heads), n, heads[0]["mu"].numel())
            for h, e in enumerate(heads):
                rows = mask[l, h].clone()
                rows[:SINK] = False
                x[h, rows] = e["sym"].float() * float(steps[l, h, j]) * e["sd"].float() + e["mu"].float()
                x[h, :SINK] = e["sink"].float()
            if j == 0:
                x = rotate(x, cos, sin)
            pair.append(x[None])
        kv.append(tuple(pair))
    return kv


def column_bits(sym):
    """Zeroth-order empirical entropy of each column, summed: an estimate of coded bits for these symbols."""
    if sym.shape[0] == 0:
        return 0.0
    bits = 0.0
    for c in sym.T:
        _, counts = c.unique(return_counts=True)
        p = counts.double() / c.numel()
        bits -= float((counts * p.log2()).sum())
    return bits


def payload_bits(payload):
    return sum(column_bits(e["sym"]) for layer in payload["layers"] for heads in layer for e in heads)


def fit_budget(model, kv, mask, rel, base, budget, iters=40):
    """Global factor g so the candidate's estimated bits match the budget: steps = base * g * rel."""
    lo, hi = math.log(0.05), math.log(20.0)
    for _ in range(iters):
        mid = (lo + hi) / 2
        bits = payload_bits(encode(model, kv, mask, base * math.exp(mid) * rel))
        lo, hi = (mid, hi) if bits > budget else (lo, mid)
    g = math.exp(hi)
    payload = encode(model, kv, mask, base * g * rel)
    return g, payload, payload_bits(payload)


def segments(n, length, count):
    """Non-overlapping context segments, evenly spaced after the sinks; their split is by whole segment."""
    room = n - SINK - length
    if count * length > n - SINK:
        raise ValueError("segments would overlap")
    return [SINK + i * room // max(count - 1, 1) for i in range(count)]


@torch.no_grad()
def replay(model, kv, mask, seg, n, prompt):
    """Next-token log-probabilities [segments, length, vocab]. Input: prompt + segment[:-1] at positions n, n+1...
    Row i predicts segment token i; it never sees that token or a later one."""
    x = torch.cat((prompt.expand(len(seg), -1), seg[:, :-1]), 1)
    cache = DynamicCache()
    for li, (k, v) in enumerate(kv):
        cache.update(k.expand(len(seg), -1, -1, -1).contiguous(), v.expand(len(seg), -1, -1, -1).contiguous(), li)
    pos = torch.arange(n, n + x.shape[1])[None].expand(len(seg), -1)
    ST.update(mask=None if mask is None else {l: mask[l] for l in range(mask.shape[0])})
    try:
        logits = model(input_ids=x, position_ids=pos, past_key_values=cache, use_cache=True).logits
    finally:
        ST.update(mask=None)
    return logits[:, prompt.shape[1] - 1:].double().log_softmax(-1)


def kl(teacher, student):
    """KL(teacher || student) per segment, mean over its positions, in nats."""
    return (teacher.exp() * (teacher - student)).sum(-1).mean(-1)


def candidates(L, H):
    rel = {"uniform": torch.ones(L, H, 2)}
    for l in range(L):
        r = torch.ones(L, H, 2)
        r[l] = 0.5
        rel[f"layer{l}"] = r
    for h in range(H):
        r = torch.ones(L, H, 2)
        r[:, h] = 0.5
        rel[f"group{h}"] = r
    for j, name in enumerate("KV"):
        r = torch.ones(L, H, 2)
        r[..., j] = 0.5
        rel[f"{name}fine"] = r
    return rel


def spearman(a, b):
    ra, rb = a.argsort().argsort().double(), b.argsort().argsort().double()
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return float((ra * rb).sum() / (ra.norm() * rb.norm()).clamp_min(1e-12))


def prompt_ids(model):
    vocab = model.config.vocab_size
    return torch.arange(vocab - 4, vocab)[None]


@torch.no_grad()
def evaluate(model, ids, *, keep=0.25, tail=16, base=1.0, length=8, count=40, held_seg=None):
    """Choose a candidate on fit segments, accept it on gate segments, report held segments. `held_seg` replaces
    the tokens that held segments replay (a check that held data never changes a decision)."""
    kv, scores = prefill(model, ids)
    L, H, n = scores.shape
    mask = keep_mask(scores, keep, tail)
    starts = segments(n, length, count)
    seg = torch.stack([ids[0, s:s + length] for s in starts])
    group = torch.arange(count) % 5
    fit, gate, held = group < 3, group == 3, group == 4
    if held_seg is not None:
        seg = torch.where(held[:, None], held_seg, seg)
    prompt = prompt_ids(model)
    teacher = replay(model, kv, None, seg, n, prompt)
    budget = payload_bits(encode(model, kv, mask, torch.full((L, H, 2), base)))
    report, t0 = {}, time.perf_counter()
    for name, rel in candidates(L, H).items():
        g, payload, bits = fit_budget(model, kv, mask, rel, base, budget)
        t1 = time.perf_counter()
        per = kl(teacher, replay(model, decode(model, payload), mask, seg, n, prompt))
        report[name] = dict(g=g, bits=bits, fit=float(per[fit].mean()), gate=float(per[gate].mean()),
                            held=float(per[held].mean()), seconds=time.perf_counter() - t1)
    names = list(report)
    pick = min(names, key=lambda c: report[c]["fit"])
    accept = report[pick]["gate"] < report["uniform"]["gate"]
    fits = torch.tensor([report[c]["fit"] for c in names])
    helds = torch.tensor([report[c]["held"] for c in names])
    return dict(report=report, pick=pick, accept=accept, chosen=pick if accept else "uniform", budget=budget,
                mask=mask, kv=kv, seg=seg, held=held, rho=spearman(fits, helds), seconds=time.perf_counter() - t0)


def checks(model, ids, result):
    """The evaluator's own sanity: uncompressed KL ~ 0, KL grows with the step and under deliberate damage."""
    kv, mask, seg, n = result["kv"], result["mask"], result["seg"], ids.shape[1]
    L, H, _ = mask.shape
    prompt = prompt_ids(model)
    teacher = replay(model, kv, None, seg, n, prompt)
    out = {"uncompressed": float(kl(teacher, replay(model, kv, torch.ones_like(mask), seg, n, prompt)).mean()),
           "mask_only": float(kl(teacher, replay(model, kv, mask, seg, n, prompt)).mean())}
    for f in (0.25, 1.0, 4.0):
        payload = encode(model, kv, mask, torch.full((L, H, 2), f))
        out[f"step{f}"] = float(kl(teacher, replay(model, decode(model, payload), mask, seg, n, prompt)).mean())
    damaged = decode(model, encode(model, kv, mask, torch.ones(L, H, 2)))
    damaged[0][1].zero_()
    out["v0_zeroed"] = float(kl(teacher, replay(model, damaged, mask, seg, n, prompt)).mean())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--first-seed", type=int, default=1)
    ap.add_argument("--n", type=int, default=384)
    args = ap.parse_args(argv)
    rhos = []
    for seed in range(args.first_seed, args.first_seed + args.seeds):
        model = build_tiny(seed)
        ids = synthetic_context(model.config.vocab_size, args.n, seed)
        res = evaluate(model, ids)
        g = torch.Generator().manual_seed(1000 + seed)
        moved = evaluate(model, ids, held_seg=torch.randint(0, model.config.vocab_size - 4, res["seg"].shape,
                                                            generator=g))
        chk = checks(model, ids, res)
        budget = res["budget"]
        spread = max(abs(r["bits"] / budget - 1) for r in res["report"].values())
        rhos.append(res["rho"])
        print(f"seed {seed}: budget {budget / 8:.0f} B, max bit mismatch {spread:.4%}, pick {res['pick']} "
              f"accept {res['accept']}, rho(fit, held) {res['rho']:.3f}, {res['seconds']:.1f}s")
        print("  checks", {k: f"{v:.3e}" for k, v in chk.items()})
        print("  held-perturbed choice", (moved["pick"], moved["accept"]), "same" if
              (moved["pick"], moved["accept"]) == (res["pick"], res["accept"]) else "DIFFERENT")
        for name, r in res["report"].items():
            print(f"  {name:8s} g={r['g']:.3f} bits={r['bits']:.0f} fit={r['fit']:.4e} gate={r['gate']:.4e} "
                  f"held={r['held']:.4e} replay {r['seconds']:.2f}s")
        u = res["report"]["uniform"]["held"]
        print(f"  held KL uniform {u:.4e}, chosen {res['chosen']} {res['report'][res['chosen']]['held']:.4e}, "
              f"best in hindsight {min(r['held'] for r in res['report'].values()):.4e}")
    print("median rho", sorted(rhos)[len(rhos) // 2])


if __name__ == "__main__":
    main()
