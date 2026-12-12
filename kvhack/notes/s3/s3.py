"""S3 CPU check: keep the rows that the source text itself marks as new, against attention-mass rows at equal count.

Selector N (text structure, no attention): every position gets 2 if its token trigram is new in the document, plus 1
if the token itself is new, plus 1 / (the token's count in the document). Repeated template frames score low and the
varying slots of each relation (names, numbers) score high. Control M: window-query attention mass summed over all
layers and heads (SnapKV-like). Both keep the same positions in every layer and head, plus 4 sinks and the last 64
prefix positions, at the same row count; evicted rows are masked out of attention.
Task: a new synthetic registry (vault name -> 6-digit code) between randomly composed filler sentences; each question
is answered greedily by the full model after the prefix; hit = the code appears in the first 10 new tokens.
Bytes: a naive fp16 archive of kept K/V rows plus int32 positions is written with torch.save for each arm.
Run: python s3.py --seeds 201,202 --out s3.jsonl
"""
import argparse
import io
import json
import math
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "p11"))
import p11  # noqa: E402

SINK, WINDOW = 4, 64
NAMES = ["amber", "basalt", "cobalt", "delta", "ember", "falcon", "garnet", "harbor", "indigo", "juniper", "kestrel",
         "lantern", "meadow", "nimbus", "onyx", "pepper", "quartz", "raven", "saffron", "tundra", "umber", "violet",
         "willow", "xenon", "yarrow", "zephyr", "anchor", "bramble", "cinder", "dune", "echo", "fable", "glacier",
         "hollow", "ivory", "jasper", "kindle", "lotus", "marble", "nectar", "orchid", "pebble", "quill", "ripple",
         "summit", "thistle", "upland", "vortex", "walnut", "yonder"]
PEOPLE = ["The courier", "A gardener", "The mayor", "An engineer", "The baker", "A sailor", "The librarian", "A nurse",
          "The farmer", "A painter", "The teacher", "A pilot"]
VERBS = ["carried", "repaired", "painted", "measured", "cleaned", "inspected", "moved", "described", "photographed",
         "ordered", "wrapped", "returned"]
OBJS = ["a wooden chair", "the old clock", "a blue bicycle", "the copper kettle", "a stack of letters",
        "the garden gate", "a broken lamp", "the spare tire", "a crate of apples", "the brass bell"]
PLACES = ["the station", "the river bank", "the market square", "the north tower", "the school yard", "the bakery",
          "the harbor wall", "the town hall", "the orchard", "the bridge"]


def registry(seed, records=40, fillers=2, questions=20):
    rng = random.Random(seed)
    keys = rng.sample(NAMES, records)
    codes = [rng.randrange(100000, 1000000) for _ in keys]
    lines = []
    for k, c in zip(keys, codes):
        lines.append(f"The access code for the {k} vault is {c}.")
        lines += [f"{rng.choice(PEOPLE)} {rng.choice(VERBS)} {rng.choice(OBJS)} near {rng.choice(PLACES)}."
                  for _ in range(fillers)]
    qs = [(f"Question: What is the access code for the {k} vault?\nAnswer: The access code for the {k} vault is",
           str(c)) for k, c in rng.sample(list(zip(keys, codes)), questions)]
    return "\n".join(lines) + "\n", qs


def novelty(ids):
    ids = ids.tolist()
    counts = {}
    for t in ids:
        counts[t] = counts.get(t, 0) + 1
    seen1, seen3, score = set(), set(), []
    for i, t in enumerate(ids):
        tri = tuple(ids[max(0, i - 2):i + 1])
        score.append(2.0 * (tri not in seen3) + (t not in seen1) + 1.0 / counts[t])
        seen1.add(t)
        seen3.add(tri)
    return torch.tensor(score)


def forced(P):
    f = torch.zeros(P, dtype=torch.bool)
    f[:SINK] = True
    f[P - WINDOW:] = True
    return f


def top(score, keep, P):
    s = score.clone().float()
    s[forced(P)] = float("inf")
    m = torch.zeros(P, dtype=torch.bool)
    m[s.topk(max(round(keep * P), SINK + WINDOW)).indices] = True
    return m


def attention_mass(pm, tok, prefix):
    pre, _, P = p11.forward(pm, tok, prefix, [])
    total = torch.zeros(P)
    t = torch.arange(P - WINDOW, P)
    for Q, K, _ in pre.values():
        Hq, Hk, d = Q.shape[0], K.shape[0], K.shape[2]
        logits = Q[:, t] @ K.repeat_interleave(Hq // Hk, 0).transpose(1, 2) / math.sqrt(d)
        logits = logits.masked_fill(torch.arange(P)[None, :] > t[:, None], float("-inf"))
        total += logits.softmax(-1).sum((0, 1))
    return total


def archive_bytes(cache, mask):
    pos = mask.nonzero().flatten()
    obj = {"pos": pos.int(), "k": torch.stack([l.keys[0][:, pos] for l in cache.layers]).half(),
           "v": torch.stack([l.values[0][:, pos] for l in cache.layers]).half()}
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.tell()


@torch.no_grad()
def answer(gm, tok, cache, mask, question, max_new=10):
    q = tok(question, return_tensors="pt", add_special_tokens=False).input_ids
    m = torch.cat([mask.long(), torch.ones(q.shape[1], dtype=torch.long)])[None]
    out = gm(input_ids=q, past_key_values=cache, attention_mask=m, use_cache=True)
    new = []
    for _ in range(max_new):
        nxt = out.logits[0, -1].argmax().view(1, 1)
        new.append(int(nxt))
        m = torch.cat([m, torch.ones(1, 1, dtype=torch.long)], 1)
        out = gm(input_ids=nxt, past_key_values=cache, attention_mask=m, use_cache=True)
    cache.crop(-(q.shape[1] + max_new))
    return tok.decode(new)


@torch.no_grad()
def run_doc(gm, pm, tok, seed, keeps=(0.20, 0.10)):
    from transformers import DynamicCache
    prefix, qs = registry(seed)
    ids = tok(prefix, return_tensors="pt", add_special_tokens=False).input_ids
    P = ids.shape[1]
    cache = DynamicCache()
    gm(input_ids=ids, past_key_values=cache, use_cache=True)
    masks = {"full": torch.ones(P, dtype=torch.bool)}
    mass, nov = attention_mass(pm, tok, prefix), novelty(ids[0])
    assert mass.shape[0] == P == nov.shape[0], (mass.shape, P)
    for k in keeps:
        masks[f"M{k}"] = top(mass, k, P)
        masks[f"N{k}"] = top(nov, k, P)
    res = dict(seed=seed, P=P, rows={a: int(m.sum()) for a, m in masks.items()},
               bytes={a: archive_bytes(cache, m) for a, m in masks.items()},
               overlap={str(k): int((masks[f"M{k}"] & masks[f"N{k}"]).sum()) for k in keeps}, hits={}, preds={})
    for a, m in masks.items():
        preds = [answer(gm, tok, cache, m, q) for q, _ in qs]
        res["preds"][a] = preds
        res["hits"][a] = sum(c in p for p, (_, c) in zip(preds, qs))
    return res


def load_gen():
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(p11.MODEL, revision=p11.REV, local_files_only=True,
                                                dtype=torch.float32, attn_implementation="sdpa").eval()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="201,202")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    torch.set_num_threads(2)
    pm, tok = p11.load()
    gm = load_gen()
    t0 = time.time()
    tot = {}
    for s in [int(x) for x in a.seeds.split(",")]:
        r = run_doc(gm, pm, tok, s)
        if a.out:
            with open(a.out, "a") as f:
                f.write(json.dumps(r) + "\n")
        print(f"seed {s}: P={r['P']} hits " + " ".join(f"{k} {v}/20" for k, v in r["hits"].items())
              + f"; rows {r['rows']}; torch.save bytes {r['bytes']}; M/N overlap {r['overlap']}")
        for k, v in r["hits"].items():
            tot[k] = tot.get(k, 0) + v
    n = 20 * len(a.seeds.split(","))
    print("total hits " + " ".join(f"{k} {v}/{n}" for k, v in tot.items()) + f"; {time.time() - t0:.0f} s")
    valid = tot["full"] >= 0.8 * n
    win = valid and tot["N0.2"] >= tot["M0.2"] + 0.1 * n and tot["N0.2"] >= 0.9 * tot["full"]
    print(f"task valid (full >= 80%): {valid}; gate at keep .20 (N >= M + 10 pp and N >= 0.9 full): "
          f"{'pass' if win else 'FAIL'}")


if __name__ == "__main__":
    main()
