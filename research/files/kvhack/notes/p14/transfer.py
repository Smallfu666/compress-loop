"""Whole-model transfer of FP16 summary rows on synthetic held continuations (#107)."""
import json
import math
from pathlib import Path
import sys
import time

import torch
from transformers import DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "p13"))
from p13 import p11, proxy_starts, replay, SEG_LEN  # noqa: E402

ARMS = ("drop", "extra15", "mean", "replay")


def summarize(pre, proxies, length):
    """Only prefix and prefix-proxy tensors enter selection and fitting."""
    plan = {}
    for li, (query, key, value) in pre.items():
        mask = p11.select(query, key, length, .10)
        more = p11.select(query, key, length, .10, 15)
        q = torch.cat([p[li][0] for p in proxies], 1)
        info = p11.summaries(q, key, value, mask, key.shape[-1], torch.full((q.shape[1],), length))
        means, fits = [], []
        for head in info:
            assert head and head["count"] == length - int(mask[0].sum())
            means.append(torch.stack(head["mean"]).half())
            fits.append(torch.stack(head["fit"]).half())
        plan[li] = dict(keep=mask, more=more, mean=torch.stack(means), replay=torch.stack(fits))
        assert torch.isfinite(plan[li]["replay"]).all() and torch.isfinite(plan[li]["mean"]).all()
    return plan


def expand(retained, summary, length):
    """Materialize the dropped count using only the retained rows, an FP16 vector and the original length."""
    n = length - retained.shape[1]
    if n < 0 or summary.shape != retained[:, 0].shape:
        raise ValueError("invalid cache geometry")
    return torch.cat((retained, summary.to(retained.dtype)[:, None, :].expand(-1, n, -1)), 1)


def cache_for(pre, plan, arm):
    if arm not in ("full", *ARMS):
        raise ValueError("unknown arm")
    cache = DynamicCache()
    for li in sorted(pre):
        _, k, v = pre[li]
        heads, length, width = k.shape
        if arm != "full":
            mask = plan[li]["more" if arm == "extra15" else "keep"]
            assert mask.shape == (heads, length) and mask.sum(1).unique().numel() == 1
            k, v = (x[mask].view(heads, -1, width) for x in (k, v))
            if arm in ("mean", "replay"):
                summary = plan[li][arm]
                k = expand(k, summary[:, 0], length)
                v = expand(v, summary[:, 1], length)
        cache.update(k[None], v[None], li)
    return cache


def logp(model, cache, length, line):
    """Use original rotary positions. Each call restores the prefix even with a shorter physical cache."""
    x = torch.tensor([line[:-1]])
    pos = torch.arange(length, length + x.shape[1])[None]
    before = cache.get_seq_length()
    logits = model(input_ids=x, position_ids=pos, past_key_values=cache, use_cache=True).logits[0]
    cache.crop(-x.shape[1])
    assert cache.get_seq_length() == before
    return logits.float().log_softmax(-1)


def compare(reference, predicted, line):
    assert len(predicted) == len(reference) == len(line) - 1
    a, b = reference.double(), predicted.double()
    return dict(tokens=len(a), kl=float((a.exp() * (a-b)).sum()),
                agree=int((a.argmax(-1) == b.argmax(-1)).sum()),
                nll=float(-b[torch.arange(len(b)), torch.tensor(line[1:])].sum()))


def pool(records):
    count = sum(r["tokens"] for r in records)
    return dict(tokens=count, **{k: math.fsum(r[k] for r in records) / count for k in ("kl", "agree", "nll")})


def evaluate(model, tok, seed):
    start = time.monotonic()
    prefix, lines = p11.document(seed, records=112, lookups=30)
    tokens = tok(prefix, add_special_tokens=False).input_ids
    length = len(tokens)
    pieces = [tokens[s:s+SEG_LEN] for s in proxy_starts(length)]
    pre, proxies = replay(model, torch.tensor([tokens]), pieces)
    plan = summarize(pre, proxies, length)
    del proxies
    held = [tok(lines[i], add_special_tokens=False).input_ids for i in (4, 9, 14, 19, 24, 29)]
    by_arm = {}
    for arm in ("full", *ARMS):
        cache = cache_for(pre, plan, arm)
        if arm == "full":
            teacher = [logp(model, cache, length, line) for line in held]
            by_arm[arm] = [compare(y, y, x) for y, x in zip(teacher, held)]
        else:
            by_arm[arm] = [compare(y, logp(model, cache, length, x), x) for y, x in zip(teacher, held)]
        del cache
    return dict(seed=seed, length=length, proxy_tokens=sum(map(len, pieces)),
                kept=int(plan[0]["keep"][0].sum()), arms=by_arm, seconds=time.monotonic()-start)


def aggregate(rows):
    totals = {a: pool([r for row in rows for r in row["arms"][a]]) for a in ("full", *ARMS)}
    base = totals["drop"]
    passes = {}
    for a in ("mean", "replay"):
        every = all(pool(row["arms"][a])["kl"] < pool(row["arms"]["drop"])["kl"] for row in rows)
        passes[a] = (every and totals[a]["kl"] <= .9 * base["kl"] and
                     totals[a]["kl"] < totals["extra15"]["kl"] and totals[a]["nll"] <= base["nll"])
    return dict(pooled=totals, passes=passes)


if __name__ == "__main__":
    torch.set_num_threads(2)
    model, tok = p11.load()
    rows = []
    with torch.no_grad():
        for seed in (31, 32, 33):
            row = evaluate(model, tok, seed)
            rows.append(row)
            print(json.dumps(row, allow_nan=False), flush=True)
    print(json.dumps(aggregate(rows), allow_nan=False))
