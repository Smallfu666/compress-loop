"""Sparse integer KV duplicates for softmax mass and output matching. CPU diagnostic for #105."""
import json
import math
from pathlib import Path
import struct
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "p11"))
import p11  # noqa: E402

SLOTS = 8
ENTRY = struct.Struct("<HH")
MAX_COPIES = 32


def fit_counts(prob, values, active, eligible):
    """Fit on prefix queries. Count indices refer to rows of the packed head, sorted by position.

    With full-cache probabilities p, fit the missing mass and value numerator. One more copy of
    row i changes these by p_i and p_i v_i. Optimizing each integer step therefore needs only
    inner products with the current residual, without a [queries, rows, width] design matrix.
    """
    cols = active.nonzero().flatten()
    if len(cols) > 65536:
        raise ValueError("indices do not fit")
    remaining = len(active) - len(cols)
    p, v = prob[:, cols], values[cols]
    target = prob @ values
    mass = p.sum(1) - 1
    numerator = p @ v - target
    scale = target.square().sum(1).mean().clamp_min(1e-12).reciprocal()
    diag = p.square().sum(0) * (1 + scale * v.square().sum(1))
    valid = eligible[cols] & (diag > 0)
    packed = bytearray(SLOTS * ENTRY.size)
    for slot in range(SLOTS):
        if remaining == 0 or not valid.any():
            break
        dot = p.T @ mass + scale * ((p.T @ numerator) * v).sum(1)
        extra = (-dot / diag.clamp_min(1e-30)).round().clamp(0, min(remaining, MAX_COPIES))
        gain = (-extra * (2 * dot + extra * diag)).masked_fill(~valid, -torch.inf)
        i = int(gain.argmax())
        if not gain[i] > 0:
            break
        n = int(extra[i])
        ENTRY.pack_into(packed, slot * ENTRY.size, i, n)
        valid[i] = False
        remaining -= n
        delta = p[:, i] * n
        mass += delta
        numerator += delta[:, None] * v[i]
    return bytes(packed)


def decode_counts(data, retained, length):
    """The decoder reads only the count table and the retained cache geometry."""
    if len(data) != SLOTS * ENTRY.size or not 0 < retained <= length:
        raise ValueError("invalid geometry")
    counts = torch.ones(retained, dtype=torch.long)
    for index, n in ENTRY.iter_unpack(data):
        if index >= retained or n > MAX_COPIES or (n and counts[index] != 1):
            raise ValueError("invalid copy entry")
        counts[index] += n
    if counts.sum() > length:
        raise ValueError("too many rows")
    return counts


def materialize(k, v, data, length):
    counts = decode_counts(data, len(k), length)
    pos = torch.arange(len(k)).repeat_interleave(counts)
    return k[pos], v[pos]


def pack_head(q, k, v, kept):
    """The final 64 prefix queries, pooled across the GQA group, never include lookup tokens."""
    length = k.shape[0]
    start = length - p11.WINDOW
    x = q[:, start:length]
    logits = x @ k.T / math.sqrt(x.shape[-1])
    future = torch.arange(length)[None, :] > torch.arange(start, length)[:, None]
    prob = logits.masked_fill(future, -torch.inf).softmax(-1).reshape(-1, length)
    eligible = kept.clone()
    eligible[:p11.SINK] = False
    eligible[start:] = False
    return fit_counts(prob, v, kept, eligible)


def evaluate(model, tok, seed):
    started = time.monotonic()
    prefix, cont = p11.document(seed)
    held = [s for i, s in enumerate(cont) if p11.group(i) == "held"][:6]
    pre, lines, length = p11.forward(model, tok, prefix, held)
    assert len(lines) == 6 and len(pre) == model.config.num_hidden_layers
    sums = {a: [0., 0.] for a in ("drop", "extra", "copies")}
    nbytes = ndup = heads = retained = 0
    for li, (query, keys, vals) in pre.items():
        keep = p11.select(query, keys, length, 0.10)
        plus = p11.select(query, keys, length, 0.10, 1)
        grp = query.shape[0] // keys.shape[0]
        for h, (k, v) in enumerate(zip(keys, vals)):
            sl = slice(h * grp, (h + 1) * grp)
            data = pack_head(query[sl], k, v, keep[h])
            original = (k[keep[h]], v[keep[h]])
            copied = materialize(*original, data, length)
            extra = (k[plus[h]], v[plus[h]])
            assert len(extra[0]) == len(original[0]) + 1
            arms = dict(full=(k, v), drop=original, extra=extra, copies=copied)
            masks = {a: torch.ones(len(x), dtype=torch.bool) for a, (x, y) in arms.items()}
            heads += 1
            retained += len(original[0])
            nbytes += len(data)
            ndup += len(copied[0]) - len(original[0])
            for line in lines:
                ql, kl, vl = line[li]
                assert ql.shape[1] == kl.shape[1] == vl.shape[1]
                for q in ql[sl]:
                    for name, (x, y) in arms.items():
                        out, lse = p11.attend(q, x, y, masks[name], None, kl[h], vl[h])
                        if name == "full":
                            target, z = out, lse
                        else:
                            sums[name][0] += float((out-target).square().sum())
                            sums[name][1] += float((lse-z).square().sum())
    return dict(seed=seed, n=length, held=len(lines), heads=heads, retained=retained, copies=ndup,
                count_payload_bytes=nbytes, sse=sums, seconds=time.monotonic()-started)


def main():
    torch.set_num_threads(2)
    model, tok = p11.load()
    rows = []
    with torch.no_grad():
        for seed in (11, 12, 13):
            r = evaluate(model, tok, seed)
            rows.append(r)
            print(json.dumps(r, allow_nan=False), flush=True)
    total = {a: [math.fsum(r["sse"][a][j] for r in rows) for j in (0, 1)] for a in rows[0]["sse"]}
    passed = (total["copies"][0] <= .9 * total["drop"][0] and total["copies"][0] < total["extra"][0]
              and total["copies"][1] <= total["drop"][1])
    print(json.dumps(dict(total=total, passed=passed), allow_nan=False))


if __name__ == "__main__":
    main()
