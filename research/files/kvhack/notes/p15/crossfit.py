"""Compare fixed-size selectors on unseen continuations. Issue #108."""
import json
import math
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "p14"))
import transfer as t  # noqa: E402

ARMS = ("T", "R", "F", "X")


def score_segment(query, k, v, local_k, local_v):
    """Attention to each prefix row and the squared change from deleting it, with causal local keys."""
    length, width = k.shape
    n = local_k.shape[0]
    logits = query @ torch.cat((k, local_k)).T / math.sqrt(width)
    future = torch.arange(n)[None, :] > torch.arange(n)[:, None]
    logits[..., length:] = logits[..., length:].masked_fill(future, -torch.inf)
    probs = logits.softmax(-1).reshape(-1, length+n)
    out = probs @ torch.cat((v, local_v))
    p = probs[:, :length]
    dist2 = (out.square().sum(1)[:, None] + v.square().sum(1) - 2*(out @ v.T)).clamp_min_(0)
    loss = (p / (1-p).clamp_min(1e-6)).square() * dist2
    return p.sum(0), loss.sum(0)


def omit_sources(scores, starts, width):
    """Each row is averaged only over segments that did not copy it."""
    rows = torch.arange(scores.shape[-1])[None]
    left = torch.tensor(starts)[:, None]
    available = (rows < left) | (rows >= left + width)
    return scores.masked_fill(~available, 0).sum(0) / available.sum(0).clamp_min(1)


def choose(scores, count):
    rank = scores.clone()
    rank[:t.p11.SINK] = torch.inf
    rank[-t.p11.WINDOW:] = torch.inf
    mask = torch.zeros_like(scores, dtype=torch.bool)
    mask[rank.topk(count).indices] = True
    return mask


def select(pre, prox, length):
    starts = t.proxy_starts(length)
    assert len(starts) == len(prox)
    masks = {arm: {} for arm in ARMS}
    for layer, (query, keys, vals) in pre.items():
        base = t.p11.select(query, keys, length, .10)
        masks["T"][layer] = {"keep": base}
        for name in ("R", "F", "X"):
            masks[name][layer] = {"keep": torch.empty_like(base)}
        grp = len(query) // len(keys)
        for h, (k, v) in enumerate(zip(keys, vals)):
            mass, loss = [], []
            for segment in prox:
                q, lk, lv = segment[layer]
                a, e = score_segment(q[h*grp:(h+1)*grp], k, v, lk[h], lv[h])
                mass.append(a)
                loss.append(e)
            values = torch.stack(loss)
            scores = dict(R=torch.stack(mass).mean(0), F=values.mean(0),
                          X=omit_sources(values, starts, t.SEG_LEN))
            for name, x in scores.items():
                assert torch.isfinite(x).all()
                masks[name][layer]["keep"][h] = choose(x, int(base[h].sum()))
    return masks


def evaluate(model, tok, seed):
    start = time.monotonic()
    prefix, lines = t.p11.document(seed, records=112, lookups=30)
    ids = tok(prefix, add_special_tokens=False).input_ids
    n = len(ids)
    slices = [ids[s:s+t.SEG_LEN] for s in t.proxy_starts(n)]
    pre, prox = t.replay(model, torch.tensor([ids]), slices)
    masks = select(pre, prox, n)
    del prox
    diffs = {}
    for name in ARMS:
        assert all(torch.equal(m["keep"].sum(1), masks["T"][li]["keep"].sum(1))
                   for li, m in masks[name].items())
        diffs[name] = sum(int((m["keep"] & ~masks["X"][li]["keep"]).sum())
                          for li, m in masks[name].items())
    queries = [tok(lines[i], add_special_tokens=False).input_ids for i in (4, 9, 14, 19, 24, 29)]
    arms = {}
    for a in ("full", *ARMS):
        cache = t.cache_for(pre, masks.get(a), "full" if a == "full" else "drop")
        if a == "full":
            teacher = [t.logp(model, cache, n, q) for q in queries]
            arms[a] = [t.compare(y, y, q) for q, y in zip(queries, teacher)]
        else:
            arms[a] = [t.compare(y, t.logp(model, cache, n, q), q) for q, y in zip(queries, teacher)]
        del cache
    return dict(seed=seed, length=n, kept_per_head=int(masks["T"][0]["keep"][0].sum()),
                kept=sum(int(x["keep"].sum()) for x in masks["T"].values()), changed_vs_X=diffs,
                arms=arms, seconds=time.monotonic()-start)


def aggregate(rows):
    totals = {a: t.pool([r for row in rows for r in row["arms"][a]]) for a in ("full", *ARMS)}
    x = totals["X"]
    passed = (all(t.pool(r["arms"]["X"])["kl"] < t.pool(r["arms"]["T"])["kl"] for r in rows)
              and x["kl"] <= .9 * totals["T"]["kl"] and x["nll"] <= totals["T"]["nll"]
              and x["kl"] < min(totals[a]["kl"] for a in ("R", "F")))
    return dict(pooled=totals, passed=passed)


if __name__ == "__main__":
    torch.set_num_threads(2)
    model, tok = t.p11.load()
    rows = []
    with torch.no_grad():
        for seed in (41, 42, 43):
            row = evaluate(model, tok, seed)
            print(json.dumps(row, allow_nan=False), flush=True)
            rows.append(row)
    print(json.dumps(aggregate(rows), allow_nan=False))
