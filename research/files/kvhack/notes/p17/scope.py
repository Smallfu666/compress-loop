"""Additional #110 control. Mean over every non-sink position, with masks and RMS coding unchanged."""
import io
import json
import time

import torch

import paired as experiment
from offset import unpack, wire

t = experiment.t


def pack_all(pre, masks):
    layers = []
    for li, (_, k, v) in sorted(pre.items()):
        heads, length, _ = k.shape
        idx = torch.arange(wire.SINK, length).expand(heads, -1)
        body = k[:, wire.SINK:]
        mu_k = wire.rotate(body, idx, inverse=True).mean(1).half()
        mu_v = v[:, wire.SINK:].mean(1).half()
        centered_k, centered_v = k.clone(), v.clone()
        centered_k[:, wire.SINK:] -= wire.rotate(mu_k.float()[:, None], idx)
        centered_v[:, wire.SINK:] -= mu_v.float()[:, None]
        data = wire.pack({0:(None, centered_k, centered_v)}, {0:masks[li]})
        n, [layer] = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        assert n == length
        layers.append((layer, torch.stack((mu_k, mu_v))))
    buf = io.BytesIO()
    torch.save((length, layers), buf)
    return buf.getvalue()


def evaluate(model, tok, seed):
    start = time.monotonic()
    prefix, lines = t.p11.document(seed, records=112, lookups=30) if seed <= 52 else experiment.prior.inventory(seed)
    ids = tok(prefix, add_special_tokens=False).input_ids
    n = len(ids)
    pre, prox = t.replay(model, torch.tensor([ids]), [ids[s:s+t.SEG_LEN] for s in t.proxy_starts(n)])
    masks = experiment.prior.c.select(pre, prox, n)
    del prox
    queries = [tok(lines[i], add_special_tokens=False).input_ids for i in (4, 9, 14, 19, 24, 29)]
    cache = t.cache_for(pre, None, "full")
    teacher = [t.logp(model, cache, n, q) for q in queries]
    del cache
    arms, size = {}, {}
    for selector in experiment.prior.ARMS:
        data = pack_all(pre, masks[selector])
        size[selector] = len(data)
        length, pairs = unpack(data)
        assert length == n
        cache = t.DynamicCache()
        for li, (k, v) in enumerate(pairs):
            cache.update(k, v, li)
        assert cache.get_seq_length() == round(.10*n)
        arms[selector] = [t.compare(y, t.logp(model, cache, n, q), q) for q, y in zip(queries, teacher)]
        del cache, pairs, data
    return dict(seed=seed, length=n, nbytes=size, arms=arms, seconds=time.monotonic()-start)


if __name__ == "__main__":
    torch.set_num_threads(2)
    model, tok = t.p11.load()
    with torch.no_grad():
        for seed in (51, 52, 53, 54):
            print(json.dumps(evaluate(model, tok, seed), allow_nan=False), flush=True)
