"""Independent quantized replication of the P15 replay selectors (#109)."""
import json
from pathlib import Path
import random
import sys
import time

import torch
import wire

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "p15"))
import crossfit as c  # noqa: E402

t = c.t
ARMS = ("T", "R", "F")


def inventory(seed):
    rng = random.Random(seed)
    entries, prompts = [], []
    for i in range(112):
        item = rng.choice(["cables", "folders", "brushes", "lamps", "clocks", "aprons"])
        count = rng.randrange(110, 995)
        loc = rng.choice("BCGHPRST") + str(rng.randrange(100, 999))
        entries.append(f"Batch {i} | {item} | bin {loc} | stock {count} units. "
                       "Recount completed by the morning shift. The next check is due at month end.")
        prompts.append(f"Which bin contains batch {i}? Bin {loc} holds {count} units.\n")
    return "\n".join(entries)+"\n", rng.sample(prompts, 30)


def decoded_cache(encoded):
    length, kv = wire.unpack(encoded)
    cache = t.DynamicCache()
    for li, (key, value) in enumerate(kv):
        cache.update(key, value, li)
    return length, cache


def evaluate(model, tok, seed):
    start = time.monotonic()
    prefix, lines = t.p11.document(seed, records=112, lookups=30) if seed <= 52 else inventory(seed)
    ids = tok(prefix, add_special_tokens=False).input_ids
    n = len(ids)
    pre, prox = t.replay(model, torch.tensor([ids]), [ids[s:s+t.SEG_LEN] for s in t.proxy_starts(n)])
    masks = c.select(pre, prox, n)
    del prox
    raw = sum(x.numel()*2 for _, k, v in pre.values() for x in (k, v))
    archives = {a: wire.pack(pre, masks[a]) for a in ARMS}
    queries = [tok(lines[i], add_special_tokens=False).input_ids for i in (4, 9, 14, 19, 24, 29)]
    cache = t.cache_for(pre, None, "full")
    teacher = [t.logp(model, cache, n, q) for q in queries]
    del cache, pre
    arms = {"full": [t.compare(y, y, q) for y, q in zip(teacher, queries)]}
    for a in ARMS:
        original, cache = decoded_cache(archives[a])
        assert original == n and cache.get_seq_length() == round(.10*n)
        arms[a] = [t.compare(y, t.logp(model, cache, n, q), q) for y, q in zip(teacher, queries)]
        del cache
    return dict(seed=seed, length=n, kept=round(.10*n), raw=raw, nbytes={a:len(b) for a,b in archives.items()},
                arms=arms, seconds=time.monotonic()-start)


def aggregate(rows):
    sums = {a:t.pool([x for r in rows for x in r["arms"][a]]) for a in ("full", *ARMS)}
    raw = sum(r["raw"] for r in rows)
    size = {k:sum(r["nbytes"][k] for r in rows) for k in ARMS}
    base = sums["T"]
    passed = {}
    for a in ("R", "F"):
        every = all(t.pool(r["arms"][a])["kl"] < t.pool(r["arms"]["T"])["kl"] for r in rows)
        passed[a] = (every and sums[a]["kl"] <= .9*base["kl"] and sums[a]["nll"] <= 1.02*base["nll"]
                     and size[a] <= 1.02*size["T"] and (a=="R" or sums[a]["kl"] < sums["R"]["kl"]))
    return dict(pooled=sums, raw=raw, nbytes=size, ratios={k:raw/v for k,v in size.items()}, passed=passed)


if __name__ == "__main__":
    torch.set_num_threads(2)
    model, tok = t.p11.load()
    rows = []
    with torch.no_grad():
        for seed in (51, 52, 53, 54):
            row = evaluate(model, tok, seed)
            print(json.dumps(row, allow_nan=False), flush=True)
            rows.append(row)
    print(json.dumps(aggregate(rows), allow_nan=False))
