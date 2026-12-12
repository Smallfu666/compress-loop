"""P22. Same support, replay-squared or random precision tiers, complete counted wire."""
import io
import json
from pathlib import Path
import sys
import time
import zlib

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "p21"))
import coverage_probe as p

t, wire = p.t, p.scope.wire


def support(pre, proxies, n):
    plan = {}
    for li, (q, keys, _) in pre.items():
        group = len(q) // len(keys)
        masks, labels = [], []
        for h, k in enumerate(keys):
            queries = []
            for segment in proxies:
                query, local, _ = segment[li]
                queries.append(p.attention(query[h*group:(h+1)*group], k, local[h]))
            mass = torch.stack([a.sum(0) for a in queries]).mean(0)
            masks.append(p.prior.c.choose(mass, round(.10*n)))
            labels.append(torch.cat(queries).square().sum(0))
        plan[li] = dict(keep=torch.stack(masks), score=torch.stack(labels))
    return plan


def tiers(index, score, n):
    body = index < n-wire.TAIL
    count = body.sum(1)
    assert count.unique().numel() == 1 and int(count[0]) > 0
    priority = score.gather(1, index.long()).masked_fill(~body, -torch.inf)
    ids = priority.topk(round(.20 * int(count[0])), dim=1).indices
    fine = torch.zeros_like(body).scatter_(1, ids, True)
    assert not (fine & ~body).any()
    return zlib.compress(fine.byte().numpy().tobytes(), level=1)


def multiplier(tag, index, n):
    if tag is None:
        return 1.
    fine = torch.frombuffer(bytearray(zlib.decompress(tag)), dtype=torch.uint8).view_as(index).bool()
    return torch.where(index >= n-wire.TAIL, 1., torch.where(fine, .70, 1.125))[..., None]


def save(pre, plan, mode, seed):
    assert mode in ("flat", "random", "replay")
    g = torch.Generator().manual_seed(seed)
    layers = []
    for li, (_, k, v) in sorted(pre.items()):
        h, n, d = k.shape
        index = plan[li]["keep"].nonzero()[:, 1].view(h, -1)[:, wire.SINK:].contiguous()
        all_idx = torch.arange(wire.SINK, n).expand(h, -1)
        mu = torch.stack((wire.rotate(k[:, wire.SINK:], all_idx, inverse=True).mean(1),
                          v[:, wire.SINK:].mean(1))).half()
        tag = None
        if mode != "flat":
            score = plan[li]["score"] if mode == "replay" else torch.rand(h, n, generator=g)
            tag = tiers(index, score, n)
        factor = multiplier(tag, index, n)
        pair = []
        for kind, x in enumerate((k, v)):
            rows = x[torch.arange(h)[:, None], index]
            center = mu[kind].float()[:, None].expand_as(rows)
            rows = rows - (center if kind else wire.rotate(center, index))
            if not kind:
                rows = wire.rotate(rows, index, inverse=True)
            scale = rows.square().mean(1).sqrt().clamp_min_(1e-5).half()
            step = wire.steps(kind, index, n) * factor
            q = (rows / scale.float()[:, None] / step).round().clamp(-127, 127).to(torch.int8)
            raw = zlib.compress(q.transpose(1, 2).contiguous().numpy().tobytes(), level=1)
            pair.append((x[:, :wire.SINK].half().clone(), scale, raw))
        layers.append(((index.short(), pair), mu) if tag is None else ((index.short(), pair), mu, tag))
    buf = io.BytesIO()
    torch.save((n, layers), buf)
    return buf.getvalue()


def restore(blob):
    n, layers = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
    pairs = []
    for (index, pair), mu, *tags in layers:
        factor = multiplier(tags[0] if tags else None, index, n)
        kv = []
        for kind, (sink, scale, raw) in enumerate(pair):
            q = torch.frombuffer(bytearray(zlib.decompress(raw)), dtype=torch.int8)
            q = q.view(len(index), scale.shape[1], -1).transpose(1, 2).float()
            rows = q * scale.float()[:, None] * (wire.steps(kind, index, n) * factor)
            rows += mu[kind].float()[:, None]
            if not kind:
                rows = wire.rotate(rows, index)
            x = torch.cat((sink.float(), rows), 1).bfloat16().float()[None]
            assert torch.isfinite(x).all()
            kv.append(x)
        pairs.append(tuple(kv))
    return n, pairs


def evaluate(model, tok, seed):
    start = time.monotonic()
    prefix, lines = t.p11.document(seed, records=112, lookups=30) if seed < 73 else p.prior.inventory(seed)
    ids = tok(prefix, add_special_tokens=False).input_ids
    n = len(ids)
    pre, proxies = t.replay(model, torch.tensor([ids]), [ids[s:s+t.SEG_LEN] for s in t.proxy_starts(n)])
    plan = support(pre, proxies, n)
    del proxies
    held = [tok(lines[i], add_special_tokens=False).input_ids for i in (4, 9, 14, 19, 24, 29)]
    cache = t.cache_for(pre, None, "full")
    teacher = [t.logp(model, cache, n, q) for q in held]
    del cache
    sizes, arms = {}, {}
    for arm in ("flat", "random", "replay"):
        blob = save(pre, plan, arm, seed)
        sizes[arm] = len(blob)
        length, pairs = restore(blob)
        assert length == n
        cache = t.DynamicCache()
        for li, (k, v) in enumerate(pairs):
            cache.update(k, v, li)
        assert cache.get_seq_length() == round(.10*n)
        arms[arm] = [t.compare(y, t.logp(model, cache, n, q), q) for q, y in zip(held, teacher)]
        del cache, blob, pairs
    return dict(seed=seed, n=n, raw=sum(x.numel()*2 for _, k, v in pre.values() for x in (k, v)),
                sizes=sizes, arms=arms, seconds=time.monotonic()-start)


if __name__ == "__main__":
    torch.set_num_threads(2)
    model, tok = t.p11.load()
    with torch.no_grad():
        for seed in (71, 72, 73, 74):
            print(json.dumps(evaluate(model, tok, seed), allow_nan=False), flush=True)
