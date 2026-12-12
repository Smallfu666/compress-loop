"""Diagnose dictionary K and V independently. Exact-component arms are counterfactuals."""
import io
import json
from pathlib import Path
import sys
import time

import torch

root = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(root/"solutions"), str(root/"notes"/"p21")]
import v24
import coverage_probe as p

t = p.t


def evaluate(model, tok, seed):
    start = time.monotonic()
    context, lines = t.p11.document(seed, records=112, lookups=30) if seed==91 else p.prior.inventory(seed)
    ids = tok(context, add_special_tokens=False).input_ids
    n = len(ids)
    pre, _ = t.replay(model, torch.tensor([ids]), [])
    src = [(k[None].bfloat16(),v[None].bfloat16()) for _, k, v in pre.values()]
    del pre
    wire = io.BytesIO()
    torch.save(v24.KVCompressor(None,None).compress(src, None, {}), wire)
    size = wire.tell()
    wire.seek(0)
    out = v24.KVCompressor(None,None).decompress(torch.load(wire, weights_only=True))
    assert len(out) == len(src)
    assert all(a.shape == b.shape and torch.isfinite(b).all() for pair, approx in zip(src, out)
               for a, b in zip(pair, approx))
    # Queries are created only after encoding and decoding are complete.
    held = [tok(lines[i],add_special_tokens=False).input_ids for i in (4,9,14,19,24,29)]
    arms = {}
    for name, use in [("full",(0,0)), ("dictionary",(1,1)), ("dictionary_K",(1,0)), ("dictionary_V",(0,1))]:
        cache = t.DynamicCache()
        for i, pair in enumerate(zip(src,out)):
            cache.update(pair[use[0]][0].float(), pair[use[1]][1].float(), i)
        assert cache.get_seq_length() == n
        scores = [t.logp(model, cache, n, q) for q in held]
        if name == "full":
            teacher = scores
        arms[name] = [t.compare(a, b, q) for a,b,q in zip(teacher, scores, held)]
        del cache
    raw = sum(tensor.nbytes for pair in src for tensor in pair)
    return dict(seed=seed,n=n,orig=raw,nbytes=size,ratio=raw/size,arms=arms,seconds=time.monotonic()-start)


if __name__ == "__main__":
    torch.set_num_threads(2)
    model, tok = t.p11.load()
    rows = []
    with torch.no_grad():
        for seed in (91, 92):
            row = evaluate(model,tok,seed)
            print(json.dumps(row,allow_nan=False),flush=True)
            rows.append(row)
    print(json.dumps({a:t.pool([p for r in rows for p in r["arms"][a]]) for a in rows[0]["arms"]}))
