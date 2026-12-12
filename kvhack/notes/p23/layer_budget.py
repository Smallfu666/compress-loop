"""P23. Global replay mass under a fixed row budget and per-layer length bounds."""
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "p21"))
import coverage_probe as p

t = p.t
SINK, TAIL = t.p11.SINK, t.p11.WINDOW


def rank(pre, proxies):
    layer_scores = []
    for li, (q, keys, _) in sorted(pre.items()):
        group = len(q) // len(keys)
        scores = []
        for h, k in enumerate(keys):
            mass = []
            for segment in proxies:
                query, local, _ = segment[li]
                mass.append(p.attention(query[h*group:(h+1)*group], k, local[h]).sum(0))
            scores.append(torch.stack(mass).mean(0))
        layer_scores.append(torch.stack(scores))
    return torch.stack(layer_scores)


def allocate(scores, count):
    layers, _, n = scores.shape
    free = count - SINK - TAIL
    if free < 0 or count > n or not torch.isfinite(scores).all() or scores.min() < 0:
        raise ValueError("invalid budget or scores")
    low, high = free // 2, min(2 * free, n - SINK - TAIL)
    if free == 0:
        return [count] * layers
    ranked = scores[:, :, SINK:-TAIL].sort(descending=True, stable=True).values
    gains = ranked[:, :, low:high].double().sum(1)
    take = layers * (free - low)
    winners = gains.flatten().argsort(descending=True, stable=True)[:take]
    extra = torch.bincount(winners // (high - low), minlength=layers)
    lengths = (extra + low + SINK + TAIL).tolist()
    assert sum(lengths) == layers * count
    return lengths


def masks(scores, lengths):
    return {i:dict(keep=torch.stack([p.prior.c.choose(x, lengths[i]) for x in layer]))
            for i, layer in enumerate(scores)}


def predict(model, pairs, n, line):
    # DynamicCache.crop would crop every layer to one length. Start fresh for every held line.
    cache = t.DynamicCache()
    for li, (k, v) in enumerate(pairs):
        cache.update(k, v, li)
    x = torch.tensor([line[:-1]])
    position = torch.arange(n, n+x.shape[1])[None]
    logits = model(input_ids=x, position_ids=position, past_key_values=cache, use_cache=True).logits[0]
    for i, (k, _) in enumerate(pairs):
        assert cache.get_seq_length(i) == k.shape[2] + x.shape[1]
    return logits.float().log_softmax(-1)


def evaluate(model, tok, seed):
    start = time.monotonic()
    prefix, lines = t.p11.document(seed, records=112, lookups=30) if seed < 83 else p.prior.inventory(seed)
    ids = tok(prefix, add_special_tokens=False).input_ids
    n = len(ids)
    pre, proxies = t.replay(model, torch.tensor([ids]), [ids[s:s+t.SEG_LEN] for s in t.proxy_starts(n)])
    scores = rank(pre, proxies)
    del proxies
    count = round(.10*n)
    flat = [count] * len(pre)
    dynamic = allocate(scores, count)
    held = [tok(lines[i], add_special_tokens=False).input_ids for i in (4, 9, 14, 19, 24, 29)]
    full = t.cache_for(pre, None, "full")
    teacher = [t.logp(model, full, n, q) for q in held]
    del full
    sizes, arms = {}, {}
    for name, lengths in (("flat", flat), ("adaptive", dynamic), ("reversed", dynamic[::-1])):
        plan = masks(scores, lengths)
        assert all((plan[i]["keep"].sum(1)==c).all() for i,c in enumerate(lengths))
        blob = p.scope.pack_all(pre, plan)
        sizes[name] = len(blob)
        length, pairs = p.scope.unpack(blob)
        assert length == n and [k.shape[2] for k, _ in pairs] == lengths
        points = []
        for j, (reference, line) in enumerate(zip(teacher, held)):
            prediction = predict(model, pairs, n, line)
            if j == 0 and name == "flat":
                cache = t.DynamicCache()
                for li, (k, v) in enumerate(pairs):
                    cache.update(k, v, li)
                assert torch.equal(prediction, t.logp(model, cache, n, line))
                del cache
            points.append(t.compare(reference, prediction, line))
        arms[name] = points
        del pairs, blob, plan
    return dict(seed=seed, n=n, lengths=dynamic, count=count, raw=sum(x.numel()*2 for _,k,v in pre.values()
                for x in (k,v)), sizes=sizes, arms=arms, seconds=time.monotonic()-start)


if __name__ == "__main__":
    torch.set_num_threads(2)
    model, tok = t.p11.load()
    with torch.no_grad():
        for seed in (81, 82, 83, 84):
            print(json.dumps(evaluate(model, tok, seed), allow_nan=False), flush=True)
