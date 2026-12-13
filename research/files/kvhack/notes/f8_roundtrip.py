"""f8_roundtrip: one model load, several candidates, several lengths -- compress -> torch.save -> decompress.

What it checks per (candidate, length): the object serializes, decompresses in the second compressor instance, the
cache comes back at length n with a per-head mask, every value is finite, and how long compress and decompress took.
That is the shape of the judge's path minus the decode, which is what a keep rule can break.

    KVH_ASSETS=/path/758/assets.pt python notes/f8_roundtrip.py \
        --sol out/f8_R1/compress.py --sol out/f8_R2/compress.py --lengths 4096,16384 --out out/f8_roundtrip.json
"""
import argparse
import importlib.util
import io
import json
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # kvhack/
import harness as H  # noqa: E402  registers the "kvh" attention interface

REV = "b968826d9c46dd6066d109eabc6255188de91218"


def load_solution(path, model, tok):
    spec = importlib.util.spec_from_file_location("f8c_" + str(abs(hash(path))), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    torch.manual_seed(0)
    return mod.KVCompressor(model, tok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sol", action="append", required=True)
    ap.add_argument("--lengths", default="4096,16384")
    ap.add_argument("--task", default="niah_single_1")
    ap.add_argument("--skip", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if not os.environ.get("KVH_ASSETS"):
        raise SystemExit("set KVH_ASSETS to #758's assets.pt")

    tok = AutoTokenizer.from_pretrained(H.MODEL, revision=REV)
    model = AutoModelForCausalLM.from_pretrained(H.MODEL, revision=REV, dtype=torch.bfloat16, device_map="cuda",
                                                 attn_implementation="kvh").eval()
    rows = []
    for length in [int(x) for x in a.lengths.split(",")]:
        items = [it for it in H.load_items([length], 1, "kvh", a.skip) if it["task"] == a.task]
        if not items:
            raise SystemExit(f"no item {a.task} at {length}")
        item = items[0]
        sep = "\u2063KVHSPLIT\u2063"
        msgs = [{"role": "user", "content": item["context"] + sep + item["question"]}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        pre, _ = prompt.split(sep)
        ctx = tok(pre, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
        n = ctx.shape[1]
        comps = {p: load_solution(os.path.abspath(p), model, tok) for p in a.sol}
        H.ST.update(mode="prefill", W=1, queries={}, masks={})
        H.ST["observe"] = lambda li, hidden, q, k, v: [c.observe_prefill(li, hidden, q, k, v)
                                                       for c in comps.values() if hasattr(c, "observe_prefill")]
        hooks = [layer.self_attn.register_forward_pre_hook(
            lambda mod, ar, kw, i=i: H.ST["hidden"].__setitem__(i, kw["hidden_states"].clone()), with_kwargs=True)
            for i, layer in enumerate(model.model.layers)]
        cache = DynamicCache()
        with torch.no_grad():
            model(input_ids=ctx, past_key_values=cache, use_cache=True, logits_to_keep=1)
        for h in hooks:
            h.remove()
        H.ST["observe"] = None
        kv = [(layer.keys, layer.values) for layer in cache.layers]
        orig = sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in kv)
        info = {"input_ids": ctx, "context_length": n, "query_window": 1}
        for path, c in comps.items():
            torch.cuda.synchronize()
            t0 = time.time()
            obj = c.compress(kv, [None] * len(kv), info)
            buf = io.BytesIO()
            torch.save(obj, buf)
            del obj
            torch.cuda.synchronize()
            t1 = time.time()
            dec = c.decompress(torch.load(io.BytesIO(buf.getvalue()), weights_only=False))
            torch.cuda.synchronize()
            t2 = time.time()
            kept = sum(int(e[2].sum()) for e in dec if len(e) == 3 and e[2] is not None)
            rec = dict(sol=path, length=length, item=item["id"], n=n, nbytes=buf.tell(), orig=orig,
                       ratio=round(orig / buf.tell(), 2), layers=len(dec),
                       cache_len=int(dec[0][0].shape[2]),
                       mask=bool(len(dec[0]) == 3 and dec[0][2] is not None),
                       mask_shape=list(dec[0][2].shape) if len(dec[0]) == 3 and dec[0][2] is not None else None,
                       finite=bool(all(torch.isfinite(e[0]).all() and torch.isfinite(e[1]).all() for e in dec)),
                       kept=kept, kept_frac=round(kept / (8 * n * len(dec)), 5),
                       t_compress=round(t1 - t0, 2), t_decompress=round(t2 - t1, 2))
            rec["ok"] = bool(rec["cache_len"] == n and rec["mask"] and rec["finite"]
                             and rec["layers"] == len(model.model.layers))
            rows.append(rec)
            print("ROUNDTRIP " + json.dumps(rec), flush=True)
            del dec
        del kv, cache, comps
        torch.cuda.empty_cache()
    bad = [r for r in rows if not r["ok"]]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(rows=rows, ok=not bad, peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)),
              open(a.out, "w"), indent=1)
    print(f"ROUNDTRIP SUMMARY ok={not bad} rows={len(rows)} bad={[(r['sol'], r['length']) for r in bad]}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
