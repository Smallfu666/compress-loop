"""P13 CPU diagnostic: fit P11's summary on proxy queries derived from the context alone.

At compress time, 8 segments of 16 prefix tokens, at evenly spaced positions (never chosen by content), are each
replayed after the full prefix with the original model. Their queries fit the same summary as P11's C. The decoder
only expands the summary. Arms on the held lookup lines (never seen by the compressor):
  A drop, B mean summary, D15 15 more ordinary rows (fp16 summary bytes), R replay-fitted summary.
Run: python kvhack/notes/p13/p13.py --out p13.jsonl. Tests: pytest kvhack/notes/p13/test_p13.py.
"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "p11"))
import p11  # noqa: E402

SEGMENTS, SEG_LEN = 8, 16


def proxy_starts(P, segments=SEGMENTS, length=SEG_LEN):
    """Evenly spaced segment starts over the prefix after the sinks; depends on the prefix length only."""
    lo, hi = p11.SINK, P - length
    return [round(lo + i * (hi - lo) / (segments - 1)) for i in range(segments)]


def replay(model, prefix_ids, pieces):
    """Prefix once; every piece (a list of token ids) on its own copy of the prefix cache."""
    from transformers import DynamicCache
    cache = DynamicCache()
    with torch.no_grad():
        p11.CAP.clear()
        model.model(input_ids=prefix_ids, past_key_values=cache, use_cache=True)
        pre = dict(p11.CAP)
        out = []
        for piece in pieces:
            p11.CAP.clear()
            model.model(input_ids=torch.tensor([piece]), past_key_values=cache, use_cache=True)
            out.append(dict(p11.CAP))
            cache.crop(-len(piece))
    return pre, out


def evaluate(model, tok, seed, keep=0.10, lookups=30, doc=None):
    prefix, cont = doc if doc is not None else p11.document(seed, lookups=lookups)
    ids = tok(prefix, add_special_tokens=False).input_ids
    P = len(ids)
    starts = proxy_starts(P)
    proxies = [ids[s:s + SEG_LEN] for s in starts]
    held = [tok(line, add_special_tokens=False).input_ids for line in cont]
    t0 = time.time()
    pre, prox = replay(model, torch.tensor([ids]), proxies)
    proxy_seconds = time.time() - t0  # prefix forward + proxy replays (the prefix forward is needed anyway)
    with torch.no_grad():
        _, lines = replay(model, torch.tensor([ids]), held)
    ek = math.ceil(p11.SUMMARY_BYTES / p11.ROW_BYTES)
    arms = ("full", "A", "B", f"D{ek}", "R")
    sse = {a: [0.0, 0.0] for a in arms}
    fitted = {}
    for li in sorted(pre):
        Q, K, V = pre[li]
        Hq, Hk, d = Q.shape[0], K.shape[0], Q.shape[2]
        grp = Hq // Hk
        kept, keptk = p11.select(Q, K, P, keep), p11.select(Q, K, P, keep, ek)
        qr = torch.cat([c[li][0] for c in prox], 1)
        sr = p11.summaries(qr, K, V, kept, d, torch.full((qr.shape[1],), P))
        sw = p11.summaries(Q[:, P - p11.WINDOW:P], K, V, kept, d, torch.arange(P - p11.WINDOW, P))
        fitted[li] = (kept, sr)
        allp = torch.ones(Hk, P, dtype=torch.bool)
        for cap in lines:
            Ql, Kl, Vl = cap[li]
            for hq in range(Hq):
                h = hq // grp
                q = Ql[hq]
                o_ref, z_ref = p11.attend(q, K[h], V[h], allp[h], None, Kl[h], Vl[h])
                runs = {"full": (allp[h], None), "A": (kept[h], None), f"D{ek}": (keptk[h], None),
                        "B": (kept[h], (*sw[h]["mean"], sw[h]["count"])),
                        "R": (kept[h], (*sr[h]["fit"], sr[h]["count"]))}
                for a, (m, summ) in runs.items():
                    o, z = p11.attend(q, K[h], V[h], m, summ, Kl[h], Vl[h])
                    sse[a][0] += float((o - o_ref).pow(2).sum())
                    sse[a][1] += float((z - z_ref).pow(2).sum())
    return dict(seed=seed, P=P, held_lines=len(held), proxy_tokens=SEGMENTS * SEG_LEN, proxy_starts=starts,
                proxy_seconds=proxy_seconds, extra_rows=ek, sse=sse, _fitted=fitted)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="21,22,23")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    torch.set_num_threads(2)
    model, tok = p11.load()
    pooled = None
    for seed in map(int, a.seeds.split(",")):
        t0 = time.time()
        r = evaluate(model, tok, seed)
        r["seconds"] = time.time() - t0
        r = {k: v for k, v in r.items() if not k.startswith("_")}
        if a.out:
            with open(a.out, "a") as f:
                f.write(json.dumps(r) + "\n")
        base = r["sse"]["A"]
        print(f"seed {seed}: P={r['P']} held lines {r['held_lines']} proxy tokens {r['proxy_tokens']} "
              f"(prefix+proxy forward {r['proxy_seconds']:.1f} s), total {r['seconds']:.0f} s", flush=True)
        print("  held: " + "  ".join(f"{k} out {v[0] / base[0]:.3f} logZ {v[1] / base[1]:.3f}"
                                     for k, v in r["sse"].items()), flush=True)
        if pooled is None:
            pooled = {k: [0.0, 0.0] for k in r["sse"]}
        for k, v in r["sse"].items():
            pooled[k][0] += v[0]
            pooled[k][1] += v[1]
    base = pooled["A"]
    print("pooled held: " + "  ".join(f"{k} out {v[0] / base[0]:.4f} logZ {v[1] / base[1]:.4f}"
                                      for k, v in pooled.items()))
    dk = [k for k in pooled if k.startswith("D")][0]
    R = pooled["R"]
    ok = R[0] <= 0.85 * base[0] and R[0] < pooled["B"][0] and R[0] < pooled[dk][0] and R[1] <= base[1]
    print(f"expansion gate (R <= 0.85 A, R < B, R < {dk} on output SSE; R logZ <= A): {'pass' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
