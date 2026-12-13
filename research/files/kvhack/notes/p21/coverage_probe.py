"""P21. Fixed per-head support, comparing linear and concave retained attention mass."""
import json
import math
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "p17"))
import scope

t = scope.t
prior = scope.experiment.prior


def allocate(mass, mandatory, count, rounds=4):
    """Each row of mass is one grouped replay query. Select with batched marginal log utility."""
    selected = mandatory.clone()
    need = count - int(selected.sum())
    if need < 0 or count > mass.shape[1] or rounds <= 0:
        raise ValueError("infeasible allocation")
    for i in range(rounds):
        size = (i + 1) * need // rounds - i * need // rounds
        if not size:
            continue
        covered = mass[:, selected].sum(1)
        weight = (0.05 + covered).reciprocal()
        rank = weight @ mass
        rank[selected] = -torch.inf
        selected[rank.topk(size).indices] = True
    assert int(selected.sum()) == count
    return selected


def attention(query, k, local):
    n, d = local.shape
    logit = query @ torch.cat((k, local)).T / math.sqrt(d)
    future = torch.arange(n)[None, :] > torch.arange(n)[:, None]
    logit[..., len(k):].masked_fill_(future, -torch.inf)
    return logit.softmax(-1).reshape(-1, len(k) + n)[:, :len(k)]


def select(pre, proxies, n):
    count = round(.10*n)
    required = torch.zeros(n, dtype=torch.bool)
    required[:t.p11.SINK] = True
    required[-t.p11.WINDOW:] = True
    arms = {"R": {}, "C": {}}
    changed = 0
    for li, (q, keys, _) in pre.items():
        group = len(q) // len(keys)
        masks = {arm: torch.empty(len(keys), n, dtype=torch.bool) for arm in arms}
        for h, k in enumerate(keys):
            pieces = []
            for segment in proxies:
                query, local, _ = segment[li]
                pieces.append(attention(query[h*group:(h+1)*group], k, local[h]))
            scores = torch.stack([p.sum(0) for p in pieces]).mean(0)
            masks["R"][h] = prior.c.choose(scores, count)
            masks["C"][h] = allocate(torch.cat(pieces), required, count)
        changed += int((masks["C"] & ~masks["R"]).sum())
        for arm, mask in masks.items():
            assert mask[:, required].all() and (mask.sum(1) == count).all()
            arms[arm][li] = {"keep": mask}
    return arms, changed


def evaluate(model, tok, seed):
    start = time.monotonic()
    prefix, lines = t.p11.document(seed, records=112, lookups=30) if seed < 63 else prior.inventory(seed)
    ids = tok(prefix, add_special_tokens=False).input_ids
    n = len(ids)
    pre, proxies = t.replay(model, torch.tensor([ids]), [ids[s:s+t.SEG_LEN] for s in t.proxy_starts(n)])
    masks, changed = select(pre, proxies, n)
    del proxies
    held = [tok(lines[i], add_special_tokens=False).input_ids for i in (4, 9, 14, 19, 24, 29)]
    cache = t.cache_for(pre, None, "full")
    teacher = [t.logp(model, cache, n, q) for q in held]
    del cache
    arms, sizes = {}, {}
    for name, mask in masks.items():
        data = scope.pack_all(pre, mask)
        sizes[name] = len(data)
        length, pairs = scope.unpack(data)
        assert length == n
        cache = t.DynamicCache()
        for li, (k, v) in enumerate(pairs):
            cache.update(k, v, li)
        assert cache.get_seq_length() == round(.10*n)
        arms[name] = [t.compare(y, t.logp(model, cache, n, q), q) for q, y in zip(held, teacher)]
        del cache, data, pairs
    return dict(seed=seed, n=n, changed=changed, kept=sum(int(m["keep"].sum()) for m in masks["R"].values()),
                raw=sum(x.numel()*2 for _, k, v in pre.values() for x in (k, v)), sizes=sizes,
                arms=arms, seconds=time.monotonic()-start)


def summary(rows):
    def pooled(block):
        return {a: t.pool([x for r in block for x in r["arms"][a]]) for a in ("R", "C")}
    records, inventory, allrows = pooled(rows[:2]), pooled(rows[2:]), pooled(rows)
    size = {a:sum(r["sizes"][a] for r in rows) for a in allrows}
    passed = (allrows["C"]["kl"] <= .95 * allrows["R"]["kl"]
              and all(b["C"]["kl"] < b["R"]["kl"] for b in (records, inventory))
              and allrows["C"]["nll"] <= allrows["R"]["nll"] and size["C"] <= 1.01 * size["R"])
    return dict(records=records, inventory=inventory, overall=allrows, size=size, passed=passed)


if __name__ == "__main__":
    torch.set_num_threads(2)
    model, tok = t.p11.load()
    rows = []
    with torch.no_grad():
        for seed in (61, 62, 63, 64):
            rows.append(evaluate(model, tok, seed))
            print(json.dumps(rows[-1], allow_nan=False), flush=True)
    print(json.dumps(summary(rows), allow_nan=False))
