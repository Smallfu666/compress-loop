"""Replicate #152 and #154 on a separate deployment, without changing the scorer."""
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F
import transformers
from transformers.modeling_utils import AttentionInterface

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import harness

# Keep the reference attention and replay functions from tools/probe.py at da0781e.
NWIN, CUE, TGT, EDGE = 16, 16, 24, 128
REPLAY = "\n\nRepeat the text above exactly, word for word."

_orig = harness.kvh_attention


def probe_attention(module, query, key, value, attention_mask, **kw):
    if harness.ST["mode"] != "probe":
        return _orig(module, query, key, value, attention_mask, **kw)
    hq, hk, q, K = query.shape[1], key.shape[1], query.shape[2], key.shape[2]
    L0 = K - q
    m = harness.ST["masks"].get(module.layer_idx)
    if m is None:
        m = torch.ones(1, hk, L0, dtype=torch.bool, device=query.device)
    pre = m[:, :, None, None, :].expand(1, hk, hq // hk, q, L0).reshape(1, hq, q, L0)
    cau = torch.ones(q, q, dtype=torch.bool, device=query.device).tril()[None, None].expand(1, hq, q, q)
    am = torch.cat([pre, cau], -1)
    out = F.scaled_dot_product_attention(query, key, value, attn_mask=am, scale=module.scaling, enable_gqa=True)
    return out.transpose(1, 2).contiguous(), None


AttentionInterface.register("kvh", probe_attention)


@torch.no_grad()
def probe(model, rows, masks, n, seqs):
    """seqs: list of (input ids [1,q], number of target tokens at the end). Returns per-window target NLL lists."""
    harness.ST.update(mode="probe", masks=masks)
    res = []
    for ids, nt in seqs:
        cache = harness.DynamicCache()
        for i, (k, v) in enumerate(rows):
            cache.update(k, v, i)
        q = ids.shape[1]
        pos = torch.arange(n, n + q, device="cuda")[None]
        logits = model(input_ids=ids, position_ids=pos, past_key_values=cache, use_cache=True).logits[0].float()
        lp = torch.log_softmax(logits[q - nt - 1:q - 1], -1)
        res.append((-lp.gather(1, ids[0, q - nt:, None])[:, 0]).tolist())
        del cache, logits
    harness.ST["mode"] = "prefill"
    return res


REV = "b968826d9c46dd6066d109eabc6255188de91218"
ASSET = "190b6691ecfc2d148e86839a6c20dea3e2828d3f422a9ff3a0264593b448c0a8"


class Capture:
    def __init__(self, decoder):
        self.decoder = decoder

    def decompress(self, obj):
        self.out = self.decoder.decompress(obj)
        return self.out


def codecs(model, tok):
    arms = {"full": [harness.load_solution("solutions/identity.py", None, None) for _ in range(2)]}
    for name, score, keep, tail in (("k20", "kvzap", ".2", "128"), ("cheap", "kvzip+gm", ".045", "16"),
                                   ("plain", "kvzip+gm", ".078", "16"), ("coded", "kvzip+gm", ".078", "16")):
        coded = name == "coded"
        os.environ.update(KVH_ASSETS="control/assets.pt", KVH_KEEP=keep, KVH_TAIL=tail, KVH_SCORE=score,
                          KVH_STEP_K="1.6", KVH_STEP_V="1.5", KVH_TAILSTEP=".5", KVH_SINK_EXACT="0",
                          KVH_PRED="ctx" if coded else "0", KVH_PACK2=str(int(coded)), KVH_SIDE=str(int(coded)),
                          KVH_CTX_BUCKETS="16", KVH_CTX_PASSES="3" if coded else "1", KVH_CTX_TABLES="archive",
                          KVH_CTX_SCALE_BUCKETS="1", KVH_CTX_MODEL="archive")
        arms[name] = [harness.load_solution("solutions/v10.py", model, tok),
                      Capture(harness.load_solution("solutions/v10.py", None, None))]
    return arms


def prefix(tok, it):
    sep = "\u2063KVHSPLIT\u2063"
    prompt = tok.apply_chat_template([{"role":"user", "content":it["context"] + sep + REPLAY}],
                                     tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pre, post = prompt.split(sep)
    ctx, rp = [tok(t, add_special_tokens=False, return_tensors="pt").input_ids.cuda() for t in (pre, post)]
    n = ctx.shape[1]
    starts = [EDGE + (n-2*EDGE-CUE-TGT)*j//(NWIN-1) for j in range(NWIN)]
    return n, [(torch.cat([rp, ctx[:, s:s+CUE+TGT]], 1), TGT) for s in starts]


def nll(cache, model, n, seqs):
    rows = [(e[0].bfloat16().contiguous(), e[1].bfloat16().contiguous()) for e in cache]
    masks = {i:e[2] for i, e in enumerate(cache) if len(e) == 3 and e[2] is not None}
    return torch.tensor(probe(model, rows, masks, n, seqs), dtype=torch.float64)


def same(a, b):
    return len(a) == len(b) and all(len(x) == len(y) and all(
        (i is j) or (i is not None and j is not None and i.dtype == j.dtype and torch.equal(i, j))
        for i, j in zip(x, y)) for x, y in zip(a, b))


@torch.no_grad()
def main():
    start = time.monotonic()
    assert harness.PROTOCOL == "agnostic:mask=normal"
    assert hashlib.sha256(Path("control/assets.pt").read_bytes()).hexdigest() == ASSET
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL, revision=REV, local_files_only=True)
    model = harness.AutoModelForCausalLM.from_pretrained(
        harness.MODEL, revision=REV, dtype=torch.bfloat16, attn_implementation="kvh",
        device_map="cuda", local_files_only=True).eval()
    versions = [p._version for p in model.parameters()]
    arms = codecs(model, tok)
    print(torch.__version__, transformers.__version__, torch.cuda.get_device_name(), flush=True)
    groups, seen, hits = [], set(), 0
    with Path("../out/pairs.jsonl").open("x") as f:
        for nominal in (8192, 16384):
            data = harness.load_items([nominal], 2, "kvh", 2)
            for index in (4, 10, 12, 16, 22):
                it = data[index]
                n, seqs = prefix(tok, it)
                if not 4096 <= n <= 16384:
                    continue
                key = harness.item_identity(it)
                assert key not in seen
                seen.add(key)
                group, loss = {}, {}
                for arm, (enc, dec) in arms.items():
                    torch.cuda.reset_peak_memory_stats()
                    r = harness.run_item(model, tok, enc, dec, it)
                    r.update(item=key, peak=torch.cuda.max_memory_allocated()/2**30)
                    harness.check_hooks(model)
                    assert r["orig"] == 147456*n and r["nbytes"] > 0
                    assert [p._version for p in model.parameters()] == versions
                    group[arm] = r
                    if arm in ("k20", "cheap"):
                        loss[arm] = nll(dec.out, model, n, seqs)
                        del dec.out
                    elif arm == "coded":
                        ref = arms["plain"][1]
                        assert same(ref.out, dec.out), "reconstructed tensors differ"
                        assert group["plain"]["pred"] == r["pred"]
                        del ref.out, dec.out
                assert loss["cheap"].shape == loss["k20"].shape == (16, 24)
                d = (loss["cheap"] - loss["k20"]).clamp(0, 4).mean(1).topk(4).values.mean().item()
                assert math.isfinite(d)
                hits += int(d < .2)
                group["rule"] = group["cheap" if d < .2 else "plain"]
                groups.append(group)
                print(json.dumps(dict(D=d, rows=group), allow_nan=False), file=f, flush=True)
                print(n, round(d, 3), [r["score"] for r in group.values()], flush=True)
    out = {}
    for arm in (*arms, "rule"):
        rows = [g[arm] for g in groups]
        score = math.fsum(r["score"] for r in rows)
        out[arm] = dict(score=score, ratio=sum(r["orig"] for r in rows)/sum(r["nbytes"] for r in rows),
                        worst=max(r["t_total"] for r in rows), peak=max(r["peak"] for r in rows))
    den = out["full"]["score"]
    assert den > 0
    for r in out.values():
        r["P"] = 100*r["score"]/den
    gain = out["rule"]["ratio"]/out["plain"]["ratio"]-1
    res = dict(items=len(groups), digest=hashlib.sha256("\n".join(sorted(seen)).encode()).hexdigest(),
               changed=hits, report=out, gain=gain, rule_ok=gain >= .02 and out["rule"]["score"] >= out["plain"]["score"]-1,
               gpu=torch.cuda.get_device_name(), seconds=time.monotonic()-start)
    Path("../out/summary.json").write_text(json.dumps(res, indent=2, allow_nan=False))
    print(res, flush=True)


if __name__ == "__main__":
    main()
