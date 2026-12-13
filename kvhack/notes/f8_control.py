"""f8_control: the negative control on the real stack -- does the N=0 candidate write #758's exact bytes?

One item, one prefill, both codecs get the same cache, both objects are serialized the way harness.run_item
serializes them, and the two byte strings are compared.  This is the check the brief asks for and it needs #758's
assets.pt (sha 190b6691..., 100,763,271 B); until that file exists only notes/f8_check.py can run.

    KVH_ASSETS=/path/to/758/assets.pt python notes/f8_control.py \
        --a out/k19_758/compress.py --b out/f8_k20_n0/compress.py --out out/f8_control.json

With --no-compare it only checks that a candidate with notes > 0 runs, decodes, and returns cache length n with a
mask -- the byte-identity claim is about the N=0 build and is not made for the others.
"""
import argparse
import hashlib
import io
import json
import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # kvhack/, so `import harness` finds it
import harness as H  # noqa: E402  registers the "kvh" attention interface the prefill needs

REV = "b968826d9c46dd6066d109eabc6255188de91218"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="the reference compress.py (#758 or Ivan's k19 build of it)")
    ap.add_argument("--b", required=True, help="the candidate compress.py")
    ap.add_argument("--length", type=int, default=16384)
    ap.add_argument("--task", default="niah_single_1")
    ap.add_argument("--skip", type=int, default=2)
    ap.add_argument("--no-compare", action="store_true", help="notes > 0: run it, do not claim byte identity")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if not os.environ.get("KVH_ASSETS"):
        raise SystemExit("set KVH_ASSETS to #758's assets.pt; without it both codecs would build from another file")

    tok = AutoTokenizer.from_pretrained(H.MODEL, revision=REV)
    model = AutoModelForCausalLM.from_pretrained(H.MODEL, revision=REV, dtype=torch.bfloat16, device_map="cuda",
                                                 attn_implementation="kvh").eval()
    items = [it for it in H.load_items([a.length], 1, "kvh", a.skip) if it["task"] == a.task]
    if not items:
        raise SystemExit(f"no item {a.task} at {a.length}")
    item = items[0]
    sep = "\u2063KVHSPLIT\u2063"
    msgs = [{"role": "user", "content": item["context"] + sep + item["question"]}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pre, _ = prompt.split(sep)
    ctx = tok(pre, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
    n = ctx.shape[1]

    comps = {}
    for name, path in (("a", a.a), ("b", a.b)):
        comps[name] = H.load_solution(os.path.abspath(path), model, tok)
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
    info = {"input_ids": ctx, "context_length": n, "query_window": 1}

    out, sha, extra = {}, {}, {}
    for name, c in comps.items():
        seen = c.seen.copy() if hasattr(c, "seen") else {}
        obj = c.compress(kv, [None] * len(kv), info)
        buf = io.BytesIO()
        torch.save(obj, buf)
        out[name] = buf.getvalue()
        sha[name] = hashlib.sha256(out[name]).hexdigest()
        dec = c.decompress(torch.load(io.BytesIO(out[name]), weights_only=False))
        extra[name] = dict(layers=len(dec), cache_len=int(dec[0][0].shape[2]),
                           mask=bool(len(dec[0]) == 3 and dec[0][2] is not None),
                           finite=bool(all(torch.isfinite(e[0]).all() and torch.isfinite(e[1]).all() for e in dec)),
                           kept=int(sum(int(e[2].sum()) for e in dec if len(e) == 3 and e[2] is not None)))
        c.seen = seen
        del obj, dec
    rec = dict(control="candidate vs #758 source, same prefill, same assets.pt", item=item["id"], n=n,
               assets=os.environ["KVH_ASSETS"], a=os.path.abspath(a.a), b=os.path.abspath(a.b),
               nbytes={k: len(v) for k, v in out.items()}, sha256=sha, decode=extra,
               identical=bool(out["a"] == out["b"]), compare=not a.no_compare)
    if not a.no_compare and not rec["identical"]:
        rec["first_diff_byte"] = next((i for i in range(min(len(out["a"]), len(out["b"])))
                                      if out["a"][i] != out["b"][i]), min(len(out["a"]), len(out["b"])))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(rec, f, indent=1)
    print("CONTROL " + json.dumps(rec))
    if rec["compare"] and not rec["identical"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
