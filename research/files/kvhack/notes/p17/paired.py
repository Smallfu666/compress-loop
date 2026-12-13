"""Whole-model paired CPU ablation on the exact four P16 synthetic documents (#110)."""
import json
import time
import torch

import offset
import replicate as prior

t = prior.t


def evaluate(model, tok, seed):
    start = time.monotonic()
    prefix, lines = t.p11.document(seed, records=112, lookups=30) if seed <= 52 else prior.inventory(seed)
    ids = tok(prefix, add_special_tokens=False).input_ids
    n = len(ids)
    pre, prox = t.replay(model, torch.tensor([ids]), [ids[s:s+t.SEG_LEN] for s in t.proxy_starts(n)])
    masks = prior.c.select(pre, prox, n)
    del prox
    queries = [tok(lines[i], add_special_tokens=False).input_ids for i in (4, 9, 14, 19, 24, 29)]
    cache = t.cache_for(pre, None, "full")
    teacher = [t.logp(model, cache, n, q) for q in queries]
    del cache
    arms, size = {}, {}
    for selector in prior.ARMS:
        mask = masks[selector]
        for suffix, codec in [("raw", None), ("base", prior.wire), ("offset", offset)]:
            name = selector + "_" + suffix
            if codec is None:
                cache = t.cache_for(pre, mask, "drop")
            else:
                data = codec.pack(pre, mask)
                size[name] = len(data)
                length, pairs = codec.unpack(data)
                assert length == n
                cache = t.DynamicCache()
                for li, (k, v) in enumerate(pairs):
                    cache.update(k, v, li)
                del pairs, data
            assert cache.get_seq_length() == round(.10*n)
            arms[name] = [t.compare(y, t.logp(model, cache, n, q), q) for q, y in zip(queries, teacher)]
            del cache
    return dict(seed=seed, length=n, raw=sum(x.numel()*2 for _, k, v in pre.values() for x in (k, v)),
                nbytes=size, arms=arms, seconds=time.monotonic()-start)


def pooled(rows, arm):
    return t.pool([x for r in rows for x in r["arms"][arm]])


def aggregate(rows):
    scores = {a:pooled(rows, a) for a in rows[0]["arms"]}
    size = {a:sum(r["nbytes"][a] for r in rows) for a in rows[0]["nbytes"]}
    b, o = scores["T_base"], scores["T_offset"]
    ok = (o["kl"] <= .90*b["kl"] and o["nll"] <= b["nll"] and size["T_offset"] <= 1.05*size["T_base"]
          and all(pooled(rr, "T_offset")["kl"] < pooled(rr, "T_base")["kl"] for rr in (rows[:2], rows[2:])))
    return dict(pooled=scores, nbytes=size, passed=ok)


if __name__ == "__main__":
    torch.set_num_threads(2)
    model, tok = t.p11.load()
    rows = []
    with torch.no_grad():
        for seed in (51, 52, 53, 54):
            row = evaluate(model, tok, seed)
            rows.append(row)
            print(json.dumps(row, allow_nan=False), flush=True)
    print(json.dumps(aggregate(rows), allow_nan=False))
