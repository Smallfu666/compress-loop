"""S4 CPU check: which layers need the original positions, and can the others live on a short memory?

Every layer and KV head reads the prefix through a mask chosen per arm (prefill itself is unmasked):
  full   every prefix row
  S      short memory only: 4 sinks and the last 64 prefix rows, in every layer
  L_r    the r layers ranked most necessary keep every row; all others short memory only
  U_r    every layer and head keeps rows by window-query attention mass (p11.select), at the total row count of L_r
Layer necessity is measured once, on scan seed 201 with teacher forcing: the drop in the log-probability of the
correct code when only that layer falls back to short memory (and, for reference, the gain when only that layer is
restored from S). The ranking is then fixed and the greedy arms are scored on other seeds.
Task: S3's registry (40 vault names -> 6-digit codes, 20 greedy questions per document, hit = code in 10 tokens).
Run: python s4.py --scan 201 --seeds 202 --out s4.jsonl
"""
import argparse
import io
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "p11"))
sys.path.insert(0, os.path.join(HERE, "..", "s3"))
import p11  # noqa: E402
import s3  # noqa: E402

MASK = {}


def masked_attention(module, query, key, value, attention_mask, **kw):
    """Causal attention; prefix columns of layer `layer_idx` are limited to MASK[layer_idx] ([Hk, P] bool)."""
    q_len, k_len = query.shape[2], key.shape[2]
    allow = torch.ones(q_len, k_len, dtype=torch.bool).tril(k_len - q_len)
    m = MASK.get(module.layer_idx)
    if m is not None:
        Hq, Hk, P = query.shape[1], key.shape[1], m.shape[1]
        allow = allow[None].repeat(Hq, 1, 1)
        allow[:, :, :P] &= m.repeat_interleave(Hq // Hk, 0)[:, None, :]
        allow = allow[None]
    out = F.scaled_dot_product_attention(query, key, value, attn_mask=allow, scale=module.scaling, enable_gqa=True)
    return out.transpose(1, 2).contiguous(), None


def register():
    from transformers.masking_utils import AttentionMaskInterface, sdpa_mask
    from transformers.modeling_utils import AttentionInterface
    AttentionInterface.register("s4", masked_attention)
    AttentionMaskInterface.register("s4", sdpa_mask)


def load_gen():
    from transformers import AutoModelForCausalLM
    register()
    return AutoModelForCausalLM.from_pretrained(p11.MODEL, revision=p11.REV, local_files_only=True,
                                                dtype=torch.float32, attn_implementation="s4").eval()


def short(Hk, P):
    m = torch.zeros(Hk, P, dtype=torch.bool)
    m[:, :s3.SINK] = True
    m[:, P - s3.WINDOW:] = True
    return m


def layer_split(L, Hk, P, layers):
    return {li: None if li in layers else short(Hk, P) for li in range(L)}


def rows(masks, L, Hk, P):
    return sum(Hk * P if masks.get(li) is None else int(masks[li].sum()) for li in range(L))


def archive_bytes(cache, masks):
    """Naive archive: fp16 kept K/V per layer and head plus int16 positions where a layer is not complete."""
    obj = []
    for li, layer in enumerate(cache.layers):
        m = masks.get(li)
        K, V = layer.keys[0], layer.values[0]
        if m is None:
            obj.append({"k": K.half(), "v": V.half()})
        else:
            idx = [r.nonzero().flatten() for r in m]
            obj.append({"pos": torch.stack(idx).short(), "k": torch.stack([K[h, i] for h, i in enumerate(idx)]).half(),
                        "v": torch.stack([V[h, i] for h, i in enumerate(idx)]).half()})
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.tell()


@torch.no_grad()
def logprob(gm, cache, masks, q_ids, a_ids):
    MASK.clear()
    MASK.update({k: v for k, v in masks.items() if v is not None})
    x = torch.cat([q_ids, a_ids], 1)
    out = gm(input_ids=x, past_key_values=cache, use_cache=True)
    cache.crop(-x.shape[1])
    lp = out.logits[0, q_ids.shape[1] - 1:-1].log_softmax(-1)
    return float(lp.gather(1, a_ids[0][:, None]).sum())


@torch.no_grad()
def prefill(gm, tok, seed):
    from transformers import DynamicCache
    prefix, qs = s3.registry(seed)
    ids = tok(prefix, return_tensors="pt", add_special_tokens=False).input_ids
    MASK.clear()
    cache = DynamicCache()
    gm(input_ids=ids, past_key_values=cache, use_cache=True)
    return prefix, qs, ids.shape[1], cache


def scan(gm, tok, seed):
    prefix, qs, P, cache = prefill(gm, tok, seed)
    L, Hk = len(cache.layers), cache.layers[0].keys.shape[1]
    enc = [(tok(q, return_tensors="pt", add_special_tokens=False).input_ids,
            tok(" " + c, return_tensors="pt", add_special_tokens=False).input_ids) for q, c in qs]
    score = lambda masks: sum(logprob(gm, cache, masks, q, a) for q, a in enc) / len(enc)  # noqa: E731
    full, S = score({}), score(layer_split(L, Hk, P, set()))
    drop = [full - score({li: short(Hk, P)}) for li in range(L)]
    restore = [score(layer_split(L, Hk, P, {li})) - S for li in range(L)]
    return dict(seed=seed, P=P, full=full, short=S, drop=drop, restore=restore)


def greedy(gm, pm, tok, seed, order, rs):
    prefix, qs, P, cache = prefill(gm, tok, seed)
    L, Hk = len(cache.layers), cache.layers[0].keys.shape[1]
    arms = {"full": {}, "S": layer_split(L, Hk, P, set())}
    pre, _, P2 = p11.forward(pm, tok, prefix, [])
    assert P2 == P
    for r in rs:
        arms[f"L{r}"] = layer_split(L, Hk, P, set(order[:r]))
        keep = rows(arms[f"L{r}"], L, Hk, P) / (L * Hk * P)
        arms[f"U{r}"] = {li: p11.select(Q, K, P, keep) for li, (Q, K, _) in pre.items()}
    del pre
    res = dict(seed=seed, P=P, rows={}, bytes={}, hits={}, preds={})
    for a, masks in arms.items():
        res["rows"][a] = rows(masks, L, Hk, P)
        res["bytes"][a] = archive_bytes(cache, masks)
        MASK.clear()
        MASK.update({k: v for k, v in masks.items() if v is not None})
        preds = [s3.answer(gm, tok, cache, torch.ones(P, dtype=torch.bool), q) for q, _ in qs]
        res["preds"][a] = preds
        res["hits"][a] = sum(c in p for p, (_, c) in zip(preds, qs))
    MASK.clear()
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", type=int, default=201)
    ap.add_argument("--seeds", default="202")
    ap.add_argument("--rs", default="2,4")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    torch.set_num_threads(2)
    gm = load_gen()
    pm, tok = p11.load()
    t0 = time.time()
    sc = scan(gm, tok, a.scan)
    order = sorted(range(len(sc["drop"])), key=lambda li: -sc["drop"][li])
    print(f"scan seed {a.scan}: P={sc['P']} mean code log-prob full {sc['full']:.2f}, short memory {sc['short']:.2f}; "
          f"{time.time() - t0:.0f} s")
    print("  drop when one layer is short:   " + " ".join(f"{li}:{d:.2f}" for li, d in enumerate(sc["drop"])))
    print("  gain when one layer is restored: " + " ".join(f"{li}:{d:.2f}" for li, d in enumerate(sc["restore"])))
    print(f"  necessity order {order}")
    tot = {}
    rs = [int(x) for x in a.rs.split(",")]
    for s in [int(x) for x in a.seeds.split(",")]:
        r = greedy(gm, pm, tok, s, order, rs)
        if a.out:
            with open(a.out, "a") as f:
                f.write(json.dumps(dict(scan=sc, order=order, **r)) + "\n")
        print(f"seed {s}: P={r['P']} hits " + " ".join(f"{k} {v}/20" for k, v in r["hits"].items())
              + f"; rows {r['rows']}; torch.save bytes {r['bytes']}; {time.time() - t0:.0f} s")
        for k, v in r["hits"].items():
            tot[k] = tot.get(k, 0) + v
    n = 20 * len(a.seeds.split(","))
    print("total hits " + " ".join(f"{k} {v}/{n}" for k, v in tot.items()))
    ok = {r: tot[f"L{r}"] >= tot[f"U{r}"] + 0.1 * n for r in rs}
    print(f"gate (L_r hits >= U_r + 10 points at equal rows): {ok} -> {'pass' if any(ok.values()) else 'FAIL'}")


if __name__ == "__main__":
    main()
