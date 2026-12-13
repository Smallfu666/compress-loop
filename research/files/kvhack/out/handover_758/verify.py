"""Acceptance for a compress.py candidate against #758's own source, on #758's own assets.pt.

Two codecs, one captured prefill cache, both serialised the way the judge serialises them:

    assets gate -> prefill once -> ref: compress/torch.save/load/decompress -> cand: same -> compare

The comparison is (a) archive bytes, (b) whether the decoded K, V and mask are bit-identical, (c) whether the
reconstruction is finite and has cache length n, (d) compress and decompress seconds.  A lossless candidate must be
bit-identical and smaller; a lossy candidate only proves the file round-trips, nothing about P.

    python verify.py --assets /path/to/758/assets.pt \
        --ref out/handover_758/ref758/compress.py --cand out/handover_758/B64/compress.py --expect lossless

Lengths default to the three scored sizes plus the boundaries that the container, the sink/tail split, the lane count
and the mask tiles change at.  --prefill decides where the prefill comes from: harness (the repo's dev items, needs
kvhack/harness.py and its data), text (a text file), random (seeded token ids) or synthetic (no model: a seeded cache
with the assets' own shapes, for plumbing self-tests only).
"""
import argparse
import hashlib
import importlib.util
import io
import json
import os
import shutil
import sys
import tempfile
import time

import torch

ASSETS_SHA = "190b6691ecfc2d148e86839a6c20dea3e2828d3f422a9ff3a0264593b448c0a8"
ASSETS_BYTES = 100_763_271
REF_SHA_PREFIX = "2b3e83b3553c"
MODEL = "Qwen/Qwen3-8B"
REV = "b968826d9c46dd6066d109eabc6255188de91218"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def gate(path, allow_other):
    """(a) The assets file must be the one #758 was built and scored with: same bytes, same name on the wire."""
    size, digest = os.path.getsize(path), sha256(path)
    ok = (digest == ASSETS_SHA and size == ASSETS_BYTES)
    rec = dict(path=os.path.abspath(path), bytes=size, sha256=digest, matches_758=ok,
               expected_sha256=ASSETS_SHA, expected_bytes=ASSETS_BYTES)
    if not ok and not allow_other:
        raise SystemExit(
            "STOP: this is not #758's assets.pt.\n"
            f"  expected {ASSETS_SHA} ({ASSETS_BYTES} B)\n  got      {digest} ({size} B)\n"
            "Every ratio and bit-identity number below would describe a different codec. Pass --allow-other-assets "
            "only to exercise the plumbing on a stand-in file, and do not report those numbers as #758's.")
    return rec


def load_module(path, name, assets):
    """Import a compress.py where it lives, with assets.pt beside it: the module resolves assets by __file__."""
    d = tempfile.mkdtemp(prefix=f"verify_{name}_")
    dst = os.path.join(d, "compress.py")
    shutil.copyfile(path, dst)
    link = os.path.join(d, "assets.pt")
    try:
        os.symlink(os.path.abspath(assets), link)
    except OSError:
        shutil.copyfile(assets, link)
    spec = importlib.util.spec_from_file_location(name, dst)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, d


def token_stream(args, n_max):
    """A token-id stream at least n_max long, from the repo's dev items, a text file, or the RNG."""
    if args.prefill == "harness":
        hpath = args.harness or find_harness(args.ref)
        if not hpath:
            raise SystemExit("--prefill harness needs kvhack/harness.py; pass --harness or use --prefill random")
        sys.path.insert(0, os.path.dirname(os.path.abspath(hpath)))
        if args.data:
            os.environ["KVH_DATA"] = args.data
        import harness as H  # noqa: E402
        from transformers import AutoTokenizer  # noqa: E402
        tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
        bucket = next((b for b in ("16k", "8k", "4k") if int(b[:-1]) * 1024 >= n_max), "16k")
        items = H.load_items([bucket], 1, args.seed, args.skip)
        if not items:
            raise SystemExit(f"harness returned no item for {bucket}")
        text = items[0]["context"]
        ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
        return ids, f"harness {bucket} {items[0]['id']}"
    if args.prefill == "text":
        if not args.text:
            raise SystemExit("--prefill text needs --text FILE")
        from transformers import AutoTokenizer  # noqa: E402
        tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
        ids = tok(open(args.text, errors="replace").read(), return_tensors="pt",
                  add_special_tokens=False).input_ids[0]
        return ids, f"text {args.text}"
    g = torch.Generator().manual_seed(args.seed)
    return torch.randint(0, 100_000, (max(n_max, 1),), generator=g), "random ids"


def fit(ids, n):
    """Exactly n ids: truncate, or tile the stream when it is shorter than the request."""
    if ids.numel() >= n:
        return ids[:n].reshape(1, -1).contiguous()
    reps = (n + ids.numel() - 1) // ids.numel()
    return ids.repeat(reps)[:n].reshape(1, -1).contiguous()


def find_harness(ref_path):
    d = os.path.dirname(os.path.abspath(ref_path))
    for _ in range(6):
        cand = os.path.join(d, "harness.py")
        if os.path.isfile(cand) and os.path.basename(d) == "kvhack":
            return cand
        cand = os.path.join(d, "kvhack", "harness.py")
        if os.path.isfile(cand):
            return cand
        d = os.path.dirname(d)
    return ""


def prefill(model, ctx, comps, use_kvh, threads):
    """One prefill; every compressor that scores during prefill sees the same hidden states."""
    from transformers import DynamicCache
    st = getattr(sys.modules.get("harness"), "ST", None)
    hooks, hidden = [], {}
    if use_kvh and st is not None:
        st.update(mode="prefill", W=1, queries={}, masks={})
        st["observe"] = lambda li, h, q, k, v: [c.observe_prefill(li, h, q, k, v)
                                                for c in comps if hasattr(c, "observe_prefill")]
        hooks = [layer.self_attn.register_forward_pre_hook(
            lambda mod, ar, kw, i=i: st["hidden"].__setitem__(i, kw["hidden_states"].clone()), with_kwargs=True)
            for i, layer in enumerate(model.model.layers)]
    else:
        hooks = [layer.self_attn.register_forward_pre_hook(
            lambda mod, ar, kw, i=i: hidden.__setitem__(i, kw["hidden_states"].clone()), with_kwargs=True)
            for i, layer in enumerate(model.model.layers)]
    cache = DynamicCache()
    with torch.no_grad():
        model(input_ids=ctx, past_key_values=cache, use_cache=True, logits_to_keep=1)
    for h in hooks:
        h.remove()
    if use_kvh and st is not None:
        st["observe"] = None
    else:
        for li, h in hidden.items():
            for c in comps:
                if hasattr(c, "observe_prefill"):
                    c.observe_prefill(li, h, None, None, None)
    return [(layer.keys, layer.values) for layer in cache.layers], len(cache.layers)


def synthetic_cache(mod, n, seed):
    """No model: a seeded bf16 cache with the assets' own shapes, and a fixed stride score. Plumbing only."""
    L, H, d = mod.KVCompressor(None, None).w.shape[0], mod.KVCompressor(None, None).w.shape[1], \
        mod.KVCompressor(None, None).q.shape[-1]
    g = torch.Generator().manual_seed(seed)
    kv = [(torch.randn(1, H, n, d, generator=g).mul(0.05).to(torch.bfloat16),
           torch.randn(1, H, n, d, generator=g).mul(0.05).to(torch.bfloat16)) for _ in range(L)]
    return kv, L


def strided_scores(kv):
    n, H = kv[0][0].shape[2], kv[0][0].shape[1]
    t = torch.arange(n)
    return torch.stack([(-(t % 5)).float().expand(H, n)] * len(kv))


def one(mod, kv, info, synthetic):
    """compress -> torch.save -> torch.load -> decompress, with both timers around the work only."""
    comp = mod.KVCompressor(None, None) if synthetic else mod.KVCompressor(info["model"], info["tok"])
    if synthetic:
        comp._scores = lambda cache: strided_scores(cache)
    t0 = time.monotonic()
    obj = comp.compress([(k.clone(), v.clone()) for k, v in kv], [None] * len(kv), info["kv"])
    buf = io.BytesIO()
    torch.save(obj, buf)
    nbytes, blob = buf.tell(), buf.getvalue()
    t1 = time.monotonic()
    out = comp.decompress(torch.load(io.BytesIO(blob), weights_only=False))
    t2 = time.monotonic()
    del obj, blob
    return dict(bytes=nbytes, t_compress=t1 - t0, t_decompress=t2 - t1, out=out)


def describe(out, n):
    finite = all(bool(torch.isfinite(e[0]).all()) and bool(torch.isfinite(e[1]).all()) for e in out)
    lens = {int(e[0].shape[2]) for e in out}
    masks = [e[2] for e in out if len(e) == 3 and e[2] is not None]
    return dict(layers=len(out), cache_len=sorted(lens), n=n, finite=finite, has_mask=bool(masks),
                mask_shape=[list(m.shape) for m in masks[:1]], mask_dtype=str(masks[0].dtype) if masks else None,
                kept=int(sum(int(m.sum()) for m in masks)) if masks else None,
                kept_frac=(sum(int(m.sum()) for m in masks) / (masks[0].shape[1] * n * len(out))) if masks else None,
                kv_dtype=str(out[0][0].dtype), kv_shape=list(out[0][0].shape))


def compare(a, b):
    """Bit-identity of K, V and mask, layer by layer."""
    if len(a) != len(b):
        return dict(identical=False, reason=f"layer count {len(a)} vs {len(b)}")
    bad, checked = [], 0
    for i, (x, y) in enumerate(zip(a, b)):
        for j, name in enumerate(("k", "v", "mask")):
            u = x[j] if len(x) > j else None
            v = y[j] if len(y) > j else None
            if u is None and v is None:
                continue
            if u is None or v is None:
                bad.append(dict(layer=i, field=name, reason="present on one side only"))
                continue
            checked += 1
            if tuple(u.shape) != tuple(v.shape):
                bad.append(dict(layer=i, field=name, reason=f"shape {tuple(u.shape)} vs {tuple(v.shape)}"))
            elif not torch.equal(u, v):
                bad.append(dict(layer=i, field=name, reason="values differ",
                                n_diff=int((u != v).sum()), max_abs=float((u.float() - v.float()).abs().max())))
    return dict(identical=not bad, tensors_checked=checked, mismatches=bad[:20], n_mismatch=len(bad))


def verdict(expect, same, ref_bytes, cand_bytes, added_seconds, max_added):
    """The rule the README states. Returns (pass, reasons)."""
    why = []
    if expect == "lossless":
        if not same["identical"]:
            why.append("decoded K/V/mask are not bit-identical to #758")
        if not cand_bytes < ref_bytes:
            why.append(f"archive did not shrink ({ref_bytes} -> {cand_bytes} B)")
        if added_seconds >= max_added:
            why.append(f"compress+decompress cost {added_seconds:.2f}s more than #758 (budget {max_added}s)")
        return (not why), why
    return True, ["lossy: round-trip only, says nothing about P"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--cand", required=True)
    ap.add_argument("--expect", choices=("lossless", "lossy"), default="lossless")
    ap.add_argument("--lengths", default="4096,8192,16384,1000,4097,12345")
    ap.add_argument("--prefill", choices=("auto", "harness", "text", "random", "synthetic"), default="auto")
    ap.add_argument("--text", default="")
    ap.add_argument("--harness", default="")
    ap.add_argument("--data", default="")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--revision", default=REV)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip", type=int, default=8, help="the dev items before this index are the selection panel")
    ap.add_argument("--max-added-seconds", type=float, default=1.0)
    ap.add_argument("--allow-other-assets", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.prefill == "auto":
        a.prefill = "harness" if (a.harness or find_harness(a.ref)) else "random"

    torch.set_grad_enabled(False)
    torch.set_num_threads(a.threads)
    lengths = [int(x) for x in a.lengths.split(",") if x.strip()]
    report = dict(assets=gate(a.assets, a.allow_other_assets), ref=os.path.abspath(a.ref),
                  cand=os.path.abspath(a.cand), ref_sha256=sha256(a.ref), cand_sha256=sha256(a.cand),
                  expect=a.expect, prefill=a.prefill, lengths=lengths, items={},
                  max_added_seconds=a.max_added_seconds)
    ref_sha = report["ref_sha256"]
    report["ref_is_758"] = ref_sha.startswith(REF_SHA_PREFIX)
    if not report["ref_is_758"]:
        print(f"WARNING: --ref is not #758's rebuild (sha {ref_sha[:12]}, expected {REF_SHA_PREFIX}...)", flush=True)
    print(f"assets {report['assets']['sha256'][:12]} ({report['assets']['bytes']} B) "
          f"matches_758={report['assets']['matches_758']}; ref {ref_sha[:12]}; cand {report['cand_sha256'][:12]}",
          flush=True)

    ref, dref = load_module(a.ref, "verify_ref", a.assets)
    cand, dcand = load_module(a.cand, "verify_cand", a.assets)
    print(f"ref CTX_U_BUCKETS={ref.CTX_U_BUCKETS} CTX_GROUPS={ref.CTX_GROUPS}; "
          f"cand CTX_U_BUCKETS={cand.CTX_U_BUCKETS} CTX_GROUPS={cand.CTX_GROUPS}; "
          f"cand has keep_rule={hasattr(cand.KVCompressor, '_keep_at')}", flush=True)

    model = tok = None
    ids, source, use_kvh = None, "synthetic", False
    if a.prefill != "synthetic":
        from transformers import AutoModelForCausalLM, AutoTokenizer
        dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
        dtype = getattr(torch, a.dtype)
        tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
        attn = "kvh" if (a.harness or find_harness(a.ref)) else "sdpa"
        model = AutoModelForCausalLM.from_pretrained(a.model, revision=a.revision, dtype=dtype, device_map=dev,
                                                    attn_implementation=attn).eval()
        use_kvh = attn == "kvh"
        ids, source = token_stream(a, max(lengths))
        print(f"model {a.model} on {dev} ({a.dtype}, attn={attn}); prefill source: {source}", flush=True)
    report["prefill_source"] = source

    overall = True
    for n in lengths:
        print(f"--- n={n}", flush=True)
        t0 = time.monotonic()
        synthetic = a.prefill == "synthetic"
        if synthetic:
            kv, L = synthetic_cache(ref, n, a.seed)
            info = dict(kv={"input_ids": torch.zeros(1, n, dtype=torch.long), "context_length": n,
                            "query_window": 1}, model=None, tok=None)
        else:
            ctx = fit(ids, n).to(next(model.parameters()).device)
            kv, L = prefill(model, ctx, [ref.KVCompressor(model, tok), cand.KVCompressor(model, tok)],
                            use_kvh, a.threads)
            info = dict(kv={"input_ids": ctx, "context_length": n,
                            "query_window": getattr(ref.KVCompressor, "query_window", 1)},
                        model=model, tok=tok)
        t_pre = time.monotonic() - t0
        r = one(ref, kv, info, synthetic)
        c = one(cand, kv, info, synthetic)
        same = compare(r["out"], c["out"])
        item = dict(n=n, layers=L, prefill_seconds=t_pre,
                    ref=dict(bytes=r["bytes"], t_compress=r["t_compress"], t_decompress=r["t_decompress"],
                             **describe(r["out"], n)),
                    cand=dict(bytes=c["bytes"], t_compress=c["t_compress"], t_decompress=c["t_decompress"],
                              **describe(c["out"], n)),
                    same=same, added_seconds=(c["t_compress"] + c["t_decompress"]) - (r["t_compress"] + r["t_decompress"]))
        item["ratio_vs_ref"] = r["bytes"] / c["bytes"]
        item["saved_pct"] = 100.0 * (r["bytes"] - c["bytes"]) / r["bytes"]
        item["pass"], item["why"] = verdict(a.expect, same, r["bytes"], c["bytes"], item["added_seconds"],
                                           a.max_added_seconds)
        overall = overall and item["pass"]
        report["items"][str(n)] = item
        print(f"  ref {r['bytes']} B ({r['t_compress']:.2f}+{r['t_decompress']:.2f}s)  "
              f"cand {c['bytes']} B ({c['t_compress']:.2f}+{c['t_decompress']:.2f}s)  "
              f"saved {item['saved_pct']:+.3f}%  x{item['ratio_vs_ref']:.3f}  "
              f"bit-identical={same['identical']}  kept={item['cand']['kept']}  "
              f"PASS={item['pass']}" + ("" if item["pass"] else f"  why={item['why']}"), flush=True)
        del kv, r, c
    report["pass"] = bool(overall)
    report["note"] = ("verify.py was not run against #758's real assets.pt; the assets gate and the codec plumbing "
                      "were self-tested on a stand-in file (see README).")
    text = json.dumps(report, indent=1)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
        open(a.out, "w").write(text + "\n")
        print(f"wrote {a.out}", flush=True)
    else:
        print(text, flush=True)
    print(f"RESULT {'PASS' if overall else 'FAIL'} ({a.expect})", flush=True)
    shutil.rmtree(dref, ignore_errors=True)
    shutil.rmtree(dcand, ignore_errors=True)
    if not overall:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
