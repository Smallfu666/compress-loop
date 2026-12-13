"""P11 CPU diagnostic: restore the softmax denominator of evicted rows with one summary row per KV head.

A summary is a key k and value v repeated `count` times in the decoded cache, `count` being the number of evicted
rows of that head. Repeating a row c times equals one row with logit + log c, so the decoder needs no bias and no
model. Arms, all at the same kept rows (sinks, tail, top scores to keep ~ .10 of the prefix):
  A   evicted rows dropped;
  B   summary = mean evicted K, mean evicted V;
  C   summary k = ridge fit of q.k/sqrt(d) ~ logsumexp(evicted logits) - log(count) over the compressor's own
      context query window, v = evicted V averaged with the window's attention mass as weights;
  Cf  as C, fitted on the fit group of continuation queries instead (secondary);
  D1  one more ordinary row per head (same row count as a summary);
  Dk  k more ordinary rows per head, k matching the fp16 summary's bytes at the codec's measured cost per row.
Each lookup line is replayed on its own after the shared prefix (prefix cache cropped back between lines), so a
line's queries see the prefix and that line only, and no line sees another. Queries come from the uncompressed,
teacher-forced model, so this measures attention outputs, not generation. Run: python kvhack/notes/p11/p11.py. Tests: pytest kvhack/notes/p11/test_p11.py.
"""
import argparse
import json
import math
import os
import random
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

MODEL, REV = "Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"
SINK, WINDOW = 4, 64
ROW_BYTES = 35.6  # bytes per kept K+V row in the real codec: 512 B / (71.85x * 0.20) from P08's control
SUMMARY_BYTES = 2 * 128 * 2 + 2  # fp16 K and V of head_dim 128, plus a uint16 count
CAP = {}


def capture(module, query, key, value, attention_mask, **kw):
    """Causal attention over cache + new tokens that keeps the post-RoPE query and the new tokens' key and value."""
    q_len, k_len = query.shape[2], key.shape[2]
    past = k_len - q_len
    # copies, so a line's capture does not hold the whole cache's storage alive
    CAP[module.layer_idx] = tuple(x.detach().float().clone() for x in (query[0], key[0, :, past:], value[0, :, past:]))
    mask = torch.ones(q_len, k_len, dtype=torch.bool, device=query.device).tril(past)
    out = F.scaled_dot_product_attention(query, key, value, attn_mask=mask, scale=module.scaling, enable_gqa=True)
    return out.transpose(1, 2).contiguous(), None


def register():
    from transformers.masking_utils import AttentionMaskInterface, sdpa_mask
    from transformers.modeling_utils import AttentionInterface
    AttentionInterface.register("p11", capture)
    AttentionMaskInterface.register("p11", sdpa_mask)


NAMES = ["Alder", "Brook", "Cedar", "Dune", "Ember", "Fjord", "Grove", "Heath", "Isle", "Juniper", "Kestrel", "Larch",
         "Moss", "Nettle", "Onyx", "Pine", "Quill", "Rowan", "Sorrel", "Thorn", "Umber", "Vale", "Willow", "Yarrow"]
CITIES = ["Oslo", "Lima", "Quito", "Perth", "Kyiv", "Riga", "Dakar", "Hanoi", "Turin", "Accra", "Bern", "Cusco"]
FILLER = ["The weather report mentioned light rain in the afternoon.", "Nothing else happened that week.",
          "A committee reviewed the schedule and approved it without changes.",
          "The archive was moved to the second floor of the building.", "Several visitors asked about parking.",
          "The printer on the east wing ran out of paper again.", "Lunch was served at noon as usual."]


def document(seed, records=60, lookups=60):
    """Synthetic records separated by filler, then lookup lines that repeat facts from the records."""
    rng = random.Random(seed)
    facts = []
    lines = []
    for i in range(records):
        name, city, code = rng.choice(NAMES) + str(rng.randint(10, 99)), rng.choice(CITIES), rng.randint(1000, 9999)
        facts.append((name, city, code))
        lines.append(f"Record {i}: {name} lives in {city}; access code {code}.")
        lines += rng.sample(FILLER, 2)
    prefix = " ".join(lines) + "\n"
    cont = [f"Lookup: the access code of {facts[j][0]} is {facts[j][2]} and the city is {facts[j][1]}.\n"
            for j in rng.sample(range(records), lookups)]
    return prefix, cont


def group(i):
    """Whole lookup lines: index mod 5 in {0,1,2} fit, 3 gate, 4 held."""
    return "fit" if i % 5 < 3 else "gate" if i % 5 == 3 else "held"


def forward(model, tok, prefix, cont):
    """Prefix once, then every line on its own copy of the prefix cache. Returns the prefix (Q, K, V) per layer and,
    per line, (Q, K, V) of its own tokens per layer."""
    from transformers import DynamicCache
    ids = torch.tensor([tok(prefix, add_special_tokens=False).input_ids])
    P = ids.shape[1]
    cache = DynamicCache()
    with torch.no_grad():
        CAP.clear()
        model.model(input_ids=ids, past_key_values=cache, use_cache=True)  # no vocab logits
        pre = dict(CAP)
        lines = []
        for line in cont:
            piece = torch.tensor([tok(line, add_special_tokens=False).input_ids])
            CAP.clear()
            model.model(input_ids=piece, past_key_values=cache, use_cache=True)
            lines.append(dict(CAP))
            cache.crop(-piece.shape[1])
    return pre, lines, P


def select(Q, K, P, keep, extra=0):
    """Per KV head: sinks, the last WINDOW prefix rows, then the highest window-query attention mass."""
    Hq, Hk, d = Q.shape[0], K.shape[0], K.shape[2]
    grp = Hq // Hk
    t = torch.arange(P - WINDOW, P)
    logits = Q[:, t] @ K[:, :P].repeat_interleave(grp, 0).transpose(1, 2) / math.sqrt(d)
    logits = logits.masked_fill(torch.arange(P)[None, :] > t[:, None], float("-inf"))
    mass = logits.softmax(-1).sum(1).reshape(Hk, grp, P).sum(1)
    mass[:, :SINK] = float("inf")
    mass[:, P - WINDOW:] = float("inf")
    count = max(round(keep * P), SINK + WINDOW) + extra
    kept = torch.zeros(Hk, P, dtype=torch.bool)
    kept.scatter_(1, mass.topk(count, dim=1).indices, True)
    return kept


def ridge_key(X, y, lam=1e-3):
    """argmin_k |X k - y|^2 + lam * tr(X'X)/d * |k|^2."""
    d = X.shape[1]
    G = X.T @ X
    return torch.linalg.solve(G + lam * G.trace() / d * torch.eye(d, dtype=X.dtype), X.T @ y)


def summaries(Qf, K, V, kept, d, positions):
    """Per KV head: mean summary, fitted summary and count. Qf [Hq, T, d] are fit queries at `positions`, all after
    every evicted row. The attention mass that weights V is the fit queries' softmax over the prefix they see."""
    Hk = K.shape[0]
    grp = Qf.shape[0] // Hk
    out = []
    for h in range(Hk):
        drop = (~kept[h]).nonzero().squeeze(1)
        c = drop.numel()
        if c == 0:
            out.append(None)
            continue
        assert int(drop.max()) < int(positions.min()), "fit queries must come after every evicted row"
        kd, vd = K[h, drop], V[h, drop]
        q = Qf[h * grp:(h + 1) * grp].reshape(-1, d)
        logits = q @ kd.T / math.sqrt(d)
        y = logits.logsumexp(1) - math.log(c)
        k_fit = ridge_key(q / math.sqrt(d), y)
        # attention mass of each evicted row under the fit queries' full causal softmax (kept rows + evicted rows)
        allk = K[h, :min(int(positions.max()) + 1, K.shape[1])]
        full = q @ allk.T / math.sqrt(d)
        tpos = positions.repeat(grp)
        full = full.masked_fill(torch.arange(allk.shape[0])[None, :] > tpos[:, None], float("-inf"))
        w = full.softmax(-1)[:, drop].sum(0)
        v_fit = (w[:, None] * vd).sum(0) / w.sum()
        fp16 = lambda x: x.half().float()  # noqa: E731 (scored as stored: fp16)
        out.append(dict(mean=(fp16(kd.mean(0)), fp16(vd.mean(0))), fit=(fp16(k_fit), fp16(v_fit)), count=c))
    return out


def attend(q, Kp, Vp, kept, summary, Kl, Vl):
    """Outputs and log-normalisers of one line's queries q [n, d] against the compressed prefix (rows `kept` of
    Kp, Vp, plus an optional summary (k, v, count) that stands for k repeated count times) and the line's own
    uncompressed keys Kl, Vl [n, d], causally."""
    d = q.shape[1]
    keys, vals = [Kp[kept]], [Vp[kept]]
    bias = [torch.zeros(int(kept.sum()))]
    if summary is not None:
        k, v, c = summary
        keys.append(k[None])
        vals.append(v[None])
        bias.append(torch.tensor([math.log(c)]))
    nb = sum(b.numel() for b in bias)
    keys, vals = torch.cat(keys + [Kl]), torch.cat(vals + [Vl])
    logits = q @ keys.T / math.sqrt(d)
    logits[:, :nb] += torch.cat(bias)
    n = q.shape[0]
    logits[:, nb:] = logits[:, nb:].masked_fill(torch.ones(n, n, dtype=torch.bool).tril().logical_not(), float("-inf"))
    lse = logits.logsumexp(-1)
    return (logits - lse[:, None]).exp() @ vals, lse


def evaluate(model, tok, seed, keep=0.10, extra_bytes=SUMMARY_BYTES, row_bytes=ROW_BYTES, doc=None):
    prefix, cont = doc if doc is not None else document(seed)
    pre, lines, P = forward(model, tok, prefix, cont)
    ek = math.ceil(extra_bytes / row_bytes)
    arms = ("full", "A", "B", "C", "Cf", "D1", f"D{ek}")
    sse = {s: {a: [0.0, 0.0] for a in arms} for s in ("fit", "gate", "held")}
    kept_rows, masks, fitted = 0, {}, {}
    fit_lines = [i for i in range(len(lines)) if group(i) == "fit"]
    for li in sorted(pre):
        Q, K, V = pre[li]
        Hq, Hk, d = Q.shape[0], K.shape[0], Q.shape[2]
        grp = Hq // Hk
        kept = select(Q, K, P, keep)
        kept1, keptk = select(Q, K, P, keep, 1), select(Q, K, P, keep, ek)
        kept_rows += int(kept.sum())
        win = torch.arange(P - WINDOW, P)
        sw = summaries(Q[:, win], K, V, kept, d, win)
        qf = torch.cat([lines[i][li][0] for i in fit_lines], 1)
        sf = summaries(qf, K, V, kept, d, torch.full((qf.shape[1],), P))
        masks[li], fitted[li] = kept, (sw, sf)
        allp = torch.ones(Hk, P, dtype=torch.bool)
        for i, cap in enumerate(lines):
            s = group(i)
            Ql, Kl, Vl = cap[li]
            for hq in range(Hq):
                h = hq // grp
                q = Ql[hq]
                o_ref, z_ref = attend(q, K[h], V[h], allp[h], None, Kl[h], Vl[h])
                runs = {"full": (allp[h], None), "A": (kept[h], None), "D1": (kept1[h], None),
                        f"D{ek}": (keptk[h], None)}
                if sw[h] is not None:
                    runs["B"] = (kept[h], (*sw[h]["mean"], sw[h]["count"]))
                    runs["C"] = (kept[h], (*sw[h]["fit"], sw[h]["count"]))
                    runs["Cf"] = (kept[h], (*sf[h]["fit"], sf[h]["count"]))
                for a, (m, summ) in runs.items():
                    o, z = attend(q, K[h], V[h], m, summ, Kl[h], Vl[h])
                    sse[s][a][0] += float((o - o_ref).pow(2).sum())
                    sse[s][a][1] += float((z - z_ref).pow(2).sum())
    L, Hk = len(pre), pre[0][1].shape[0]
    return dict(seed=seed, P=P, lines=len(lines), keep=kept_rows / (L * Hk * P), extra_rows=ek,
                kept_bytes=kept_rows * row_bytes, summary_bytes=L * Hk * extra_bytes, sse=sse,
                _masks=masks, _fitted=fitted)


def load():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    register()
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, local_files_only=True, dtype=torch.float32,
                                                 attn_implementation="p11").eval()
    return model, tok


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--first-seed", type=int, default=1)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    torch.set_num_threads(2)
    model, tok = load()
    pooled = None
    for seed in range(a.first_seed, a.first_seed + a.seeds):
        t0 = time.time()
        r = evaluate(model, tok, seed)
        r["seconds"] = time.time() - t0
        r = {k: v for k, v in r.items() if not k.startswith("_")}
        if a.out:
            with open(a.out, "a") as f:
                f.write(json.dumps(r) + "\n")
        print(f"seed {seed}: P={r['P']} lines={r['lines']} keep={r['keep']:.4f} summary bytes "
              f"{r['summary_bytes']:,} = {r['summary_bytes'] / r['kept_bytes']:.2%} of kept-row bytes, "
              f"{r['seconds']:.0f} s", flush=True)
        for s in ("fit", "gate", "held"):
            base = r["sse"][s]["A"]
            print(f"  {s}: " + "  ".join(f"{k} out {v[0] / base[0]:.3f} logZ {v[1] / base[1]:.3f}"
                                          for k, v in r["sse"][s].items()), flush=True)
        if pooled is None:
            pooled = {s: {k: [0.0, 0.0] for k in r["sse"][s]} for s in r["sse"]}
        for s in r["sse"]:
            for k, v in r["sse"][s].items():
                pooled[s][k][0] += v[0]
                pooled[s][k][1] += v[1]
    for s, arms in pooled.items():
        base = arms["A"]
        print(f"pooled {s}: " + "  ".join(f"{k} out {v[0] / base[0]:.4f} logZ {v[1] / base[1]:.4f}"
                                          for k, v in arms.items()))
    h = pooled["held"]
    dk = [k for k in h if k.startswith("D") and k != "D1"][0]
    expand = h["C"][0] <= 0.9 * h["A"][0] and h["C"][1] <= h["A"][1] and h["C"][0] < h["D1"][0]
    print(f"expansion gate (C <= 0.9 A on held output SSE, C logZ <= A, C < D1): {'pass' if expand else 'FAIL'}; "
          f"C vs {dk} (equal fp16 bytes): {h['C'][0] / h[dk][0]:.3f}")


if __name__ == "__main__":
    main()
