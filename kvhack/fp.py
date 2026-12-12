"""Board fingerprint: run several submitted compress.py files on candidate items, compress only (no generation).

For every (item, file) it records n, orig bytes, torch.save bytes, kept fraction (from decompress) and times, so the
board's pooled ratios can be matched against mixtures of candidate benchmarks. Uses harness.py's prefill path
(question-agnostic split, kvh attention) unchanged. Resumable: (file, item id) pairs already in --out are skipped.

usage: python fp.py --out fp.jsonl --files name=path ... --sets ruler:4096,8192,16384:2:0 mrcr:data/mrcr/mrcr-dev.jsonl ...
"""
import argparse, io, json, os, sys, time

sys.path.insert(0, os.getcwd())
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
import harness
from harness import ST, load_items, load_solution, check_hooks, item_identity

REV = "b968826d9c46dd6066d109eabc6255188de91218"


def items_for(spec):
    kind, rest = spec.split(":", 1)
    if kind == "ruler":
        lengths, per_task, skip = rest.split(":")
        return load_items([int(x) for x in lengths.split(",")], int(per_task), "kvh", int(skip))
    rows = [json.loads(l) for l in open(rest)]
    tag = os.path.basename(rest).replace(".jsonl", "")
    for r in rows:
        r.setdefault("id", r.get("source_id") or r.get("context_sha256"))
        r["id"] = f"{tag}:{r['id']}"
    return rows


@torch.no_grad()
def prefill(model, tok, item, W, observe):
    sep = "⁣KVHSPLIT⁣"
    msgs = [{"role": "user", "content": item["context"] + sep + item["question"]}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pre, _ = prompt.split(sep)
    ctx = tok(pre, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
    ST.update(mode="prefill", W=W, queries={}, masks={})
    hooks = []
    if observe is not None:
        ST["observe"] = observe
        for i, layer in enumerate(model.model.layers):
            hooks.append(layer.self_attn.register_forward_pre_hook(
                lambda mod, a, k, i=i: ST["hidden"].__setitem__(i, k["hidden_states"].clone()), with_kwargs=True))
    cache = DynamicCache()
    torch.cuda.synchronize(); t0 = time.time()
    model(input_ids=ctx, past_key_values=cache, use_cache=True, logits_to_keep=1)
    torch.cuda.synchronize(); tp = time.time() - t0
    for h in hooks:
        h.remove()
    ST["observe"] = None
    kv = [(l.keys, l.values) for l in cache.layers]
    queries = [ST["queries"][i] for i in range(len(kv))]
    return ctx, kv, queries, tp


@torch.no_grad()
def one(comp_c, comp_d, ctx, kv, queries, W, copy=True):
    n = ctx.shape[1]
    orig = sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in kv)
    kvc = [(k.clone(), v.clone()) for k, v in kv] if copy else kv
    qc = [q.clone() for q in queries] if copy else queries
    torch.cuda.synchronize(); t0 = time.time()
    obj = comp_c.compress(kvc, qc, {"input_ids": ctx, "context_length": n, "query_window": W})
    buf = io.BytesIO(); torch.save(obj, buf); nbytes = buf.tell()
    torch.cuda.synchronize(); tc = time.time() - t0
    del obj, kvc, qc
    t0 = time.time()
    out = comp_d.decompress(torch.load(io.BytesIO(buf.getvalue()), weights_only=False))
    torch.cuda.synchronize(); td = time.time() - t0
    kept = 0
    for e in out:
        if len(e) == 3 and e[2] is not None:
            kept += int(e[2].sum())
        else:
            kept += 8 * e[0].shape[2]
    del out
    return dict(n=n, orig=orig, nbytes=nbytes, kept_frac=kept / (36 * 8 * n), t_compress=tc, t_decompress=td)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--long-only", action="store_true", help="only RULER 16384 items and bench2/MRCR items with ctx_tokens >= 11500")
    ap.add_argument("--lowmem", action="store_true", help="one file at a time: fresh prefill, no KV copy (fits 16k on 24 GB)")
    ap.add_argument("--max-n", type=int, default=0, help="skip items whose prefilled context is longer than this")
    a = ap.parse_args()
    files = dict(x.split("=", 1) for x in a.files)
    items = [it for s in a.sets for it in items_for(s)]
    if a.long_only:
        items = [it for it in items if it.get("length") == 16384 or it.get("ctx_tokens", 0) >= 11500]
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out):
            r = json.loads(l)
            if "error" not in r:
                done.add((r["file"], r["id"]))
    tok = AutoTokenizer.from_pretrained(harness.MODEL, revision=REV)
    model = AutoModelForCausalLM.from_pretrained(harness.MODEL, revision=REV, dtype=torch.bfloat16, device_map="cuda",
                                                 attn_implementation="kvh").eval()
    comps = {}
    for name, path in files.items():
        comps[name] = (load_solution(path, model, tok), load_solution(path, model, tok))
        check_hooks(model)
    print("items", len(items), "files", list(files), flush=True)
    with open(a.out, "a") as f:
        for it in items:
            todo = [nm for nm in files if (nm, it["id"]) not in done]
            if not todo:
                continue
            if a.max_n:
                sep = "\u2063KVHSPLIT\u2063"
                pr = tok.apply_chat_template([{"role": "user", "content": it["context"] + sep + it["question"]}],
                                             tokenize=False, add_generation_prompt=True, enable_thinking=False)
                n0 = len(tok(pr.split(sep)[0], add_special_tokens=False).input_ids)
                if n0 > a.max_n:
                    print("skip", it["id"], n0, flush=True)
                    continue
            if a.lowmem:
                for nm in todo:
                    c, d = comps[nm]
                    W = getattr(c, "query_window", 64)
                    try:
                        ctx, kv, queries, tp = prefill(model, tok, it, W, c.observe_prefill if hasattr(c, "observe_prefill") else None)
                        r = one(c, d, ctx, kv, queries, W, copy=False)
                    except torch.OutOfMemoryError:
                        r = dict(error="oom")
                    kv = queries = ctx = None
                    torch.cuda.empty_cache()
                    check_hooks(model)
                    r.update(file=nm, id=it["id"], task=it.get("task"), source=it.get("source", "ruler"),
                             length=it.get("length"), item_hash=item_identity(it), t_prefill=r.get("t_prefill", 0),
                             gpu=torch.cuda.get_device_name(), lowmem=True)
                    f.write(json.dumps(r) + "\n"); f.flush()
                    print(nm, it["id"][:40], r.get("error") or f"n={r['n']} ratio={r['orig']/r['nbytes']:.3f}", flush=True)
                continue
            # one prefill per (query_window, observe) group; observe_prefill solutions get their own prefill
            groups = {}
            for nm in todo:
                c = comps[nm][0]
                key = (getattr(c, "query_window", 64), nm if hasattr(c, "observe_prefill") else None)
                groups.setdefault(key, []).append(nm)
            for (W, obs), names in groups.items():
                try:
                    ctx, kv, queries, tp = prefill(model, tok, it, W, comps[obs][0].observe_prefill if obs else None)
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    for nm in names:
                        f.write(json.dumps(dict(file=nm, id=it["id"], error="oom_prefill")) + "\n")
                    continue
                for nm in names:
                    try:
                        r = one(comps[nm][0], comps[nm][1], ctx, kv, queries, W)
                    except torch.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        r = dict(error="oom")
                    check_hooks(model)
                    r.update(file=nm, id=it["id"], task=it.get("task"), source=it.get("source", "ruler"),
                             length=it.get("length"), item_hash=item_identity(it), t_prefill=tp,
                             gpu=torch.cuda.get_device_name())
                    f.write(json.dumps(r) + "\n"); f.flush()
                    if "error" not in r:
                        print(f"{nm:10s} {it['id'][:40]:40s} n={r['n']:6d} ratio={r['orig']/r['nbytes']:8.3f} "
                              f"kept={r['kept_frac']:.5f} tc={r['t_compress']:.2f}", flush=True)
                    else:
                        print(nm, it["id"], r["error"], flush=True)
                del kv, queries, ctx
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
