"""S3: what is the deployed v10 codec's P at keep 0.03 / 0.05 / 0.08?

The board's top three sit at 343.80x / 222.28x / 136.42x with P 95.93 / 99.18 / 99.20. At 16 bf16 bits per
value those ratios are 0.0466 / 0.0720 / 0.1175 bits per value, i.e. keep 3.1 % / 4.8 % / 7.9 % at 1.5 bits.
We have never measured P below keep 0.10, so the size of the gap between us and the board at those ratios is
unknown, and that gap decides whether the next work is a better scorer or a better coder at a fixed scorer.

Arms (all at the deployed unit=head basis, `--fit all`, v10 as it would be submitted):

    a  keep 0.03  step K 1.6  V 1.5     expected ~343x
    b  keep 0.05  step K 1.6  V 1.5     expected ~206x
    c  keep 0.08  step K 1.6  V 1.5     expected ~129x

d/e/f (the same keeps at coarser steps) are the second round; the brief says to run a/b/c first if six arms
do not fit the cap.

Metric. P = 100 * sum(score) / sum(baseline score) on the same items, the harness's own `score` and the
committed identity baselines `tools/e1_baselines/ruler_r16_skip2.jsonl` (26 RULER s16 items, model pinned
b968826d, protocol `agnostic:mask=normal`). Ratio = sum(orig) / sum(nbytes) over the same items, nbytes being
`torch.save` of the object compress() returns.

Decision line, fixed before the run.
- Report the three points and the P = 95 contour as arithmetic, no verdict on the mechanism.
- `keep 0.03 P >= 85`  -> the gap to the board at 343x is <= 11 points, i.e. codable, and the scorer is not
  the first thing to fix. `keep 0.03 P <= 65` -> the gap is >= 31 points and it is a selection problem.
  In between is reported as the number it is.
- If the lockstep budget stops the run, every arm keeps the same item prefix and the table is still readable
  at n < 26; the item count is printed with every number.

Budget. 8 SU = 480 GPU-seconds at 60 SU per H200 GPU-hour. The committed identity baselines price one pass
over these 26 items at 181.5 s of GPU time, so three arms plus one shared prefill does not fit; the run stops
in lockstep at --budget-s and the prefill is shared across the three arms for each item (one prefill, three
compress/decompress/decode passes). LongBench is deferred: its 39 dev items cost another 153 s per arm and
identity already scores only 28.2 % there, so it discriminates little per GPU-second.
"""
import argparse
import io
import json
import math
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
KVH = os.path.dirname(HERE)
ROOT = os.path.dirname(KVH)
OUT = os.path.join(ROOT, "out")
PY = sys.executable
REV = "b968826d9c46dd6066d109eabc6255188de91218"
RULER_REV = "24adceac8a0e6532936e8d721cd9e9084d2e4686"
BASE_R = os.path.join(HERE, "e1_baselines", "ruler_r16_skip2.jsonl")
CELLS = [("a", 0.03, 1.6, 1.5), ("b", 0.05, 1.6, 1.5), ("c", 0.08, 1.6, 1.5)]
BOARD = [  # (ratio, P) from the brief's leaderboard arithmetic
    dict(ratio=343.80, P=95.93), dict(ratio=222.28, P=99.18), dict(ratio=136.42, P=99.20),
    dict(ratio=120.00, P=96.42), dict(ratio=86.82, P=None),
]
ORIG_PER_TOKEN = 2 * 36 * 8 * 128 * 2  # bf16 K and V, 36 layers, 8 kv heads, head_dim 128
VALUES_PER_TOKEN = 2 * 36 * 8 * 128      # one "value" is one K or V element


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def env_base(**kw):
    e = dict(os.environ, TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="8", PYTHONNOUSERSITE="1")
    e.update(kw)
    return e


def sh(cmd, name, env=None, cwd=KVH):
    path = os.path.join(OUT, f"{name}.log")
    t0 = time.time()
    with open(path, "w") as f:
        rc = subprocess.run(cmd, cwd=cwd, env=env or env_base(), stdout=f, stderr=subprocess.STDOUT).returncode
    log(f"{name}: rc={rc} in {time.time() - t0:.0f}s -> {path}")
    if rc != 0:
        with open(path) as f:
            sys.stderr.write("".join(f.readlines()[-15:]))
    return rc


def selftest():
    """Cheap checks that need no GPU: the arm table, the bits/value arithmetic, the baseline file."""
    assert [c[0] for c in CELLS] == ["a", "b", "c"]
    for name, keep, sk, sv in CELLS:
        bits = 0.5 * (sk + sv)
        ratio = 16.0 / (keep * bits)  # ignoring the fixed per-item overheads
        log(f"arm {name}: keep {keep} step {sk}/{sv} -> {bits:.2f} bits/kept value -> ~{ratio:.0f}x predicted")
    assert 300 < 16.0 / (0.03 * 1.55) < 380, "the 343x prediction does not reproduce"
    rows = [json.loads(line) for line in open(BASE_R)]
    assert len(rows) == 26, len(rows)
    assert all("item_hash" in r and "score" in r for r in rows)
    log(f"baseline: {len(rows)} items, sum score {sum(r['score'] for r in rows):.2f}, "
        f"P={100.0:.0f} by construction")
    log("selftest ok")
    return 0


def data():
    from huggingface_hub import snapshot_download
    d = snapshot_download("simonjegou/ruler", repo_type="dataset", revision=RULER_REV, allow_patterns=["16384/*"])
    assert os.path.exists(os.path.join(d, "16384", "test-00000-of-00001.parquet")), d
    return d


def items(d):
    """The committed 26 RULER s16 items, interleaved across tasks so any prefix is balanced."""
    os.environ["KVH_DATA"] = d
    sys.path.insert(0, KVH)
    import harness
    base = {}
    for line in open(BASE_R):
        r = json.loads(line)
        base[r["id"]] = r
    rows = harness.load_items([16384], 2, "kvh", 2)
    by_task = {}
    for r in rows:
        by_task.setdefault(r["task"], []).append(r)
    order = []
    for i in range(2):
        for t in sorted(by_task):
            if i < len(by_task[t]):
                order.append(by_task[t][i])
    out = []
    for r in order:
        h = harness.item_identity(r)
        b = base.get(r["id"])
        if b is None or b["item_hash"] != h:
            log(f"skip {r['id']}: not the committed baseline item")
            continue
        out.append(dict(r, item_hash=h, base_score=b["score"], base_pred=b.get("pred")))
    log(f"{len(out)} items, baseline score sum {sum(r['base_score'] for r in out):.2f}")
    return out, base


def pack():
    """The assets every arm shares: the deployed per-head basis, int8, plus the KVzap scorer."""
    store = os.environ.get("KVH_STORE") or os.path.join(os.environ.get("XDG_CACHE_HOME", ""), "kvh-lowrank")
    for f in ("klt_v1.pt", "assets_kvzap.pt"):
        if not os.path.exists(os.path.join(store, f)):
            raise SystemExit(f"store {store} has no {f}")
    out = os.path.join(OUT, "s3_pack")
    rc = sh([PY, "tools/pack_v10.py", "--klt", os.path.join(store, "klt_v1.pt"),
             "--kvzap", os.path.join(store, "assets_kvzap.pt"), "--unit", "head", "--fit", "all",
             "--out-dir", out, "KVH_KEEP=0.05", "KVH_STEP_K=1.6", "KVH_STEP_V=1.5"], "s3_pack")
    if rc != 0:
        raise SystemExit("pack failed")
    return os.path.join(out, "assets.pt")


def run(rows, budget_s, assets, n_items):
    import torch
    sys.path.insert(0, KVH)
    import harness
    import solutions.v10 as v10
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

    cells_dir = os.path.join(OUT, "s3_cells")
    os.makedirs(cells_dir, exist_ok=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(harness.MODEL, revision=REV)
    model = AutoModelForCausalLM.from_pretrained(harness.MODEL, revision=REV, dtype=torch.bfloat16,
                                                 device_map="cuda", attn_implementation="kvh").eval()
    revision = getattr(model.config, "_commit_hash", None) or REV
    protocol = f"{harness.PROTOCOL}:model={harness.MODEL}@{revision}"
    harness.check_hooks(model)
    eos = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}
    os.environ["KVH_ASSETS"] = assets
    os.environ.pop("KVH_LOG", None)

    def make(keep, sk, sv):
        os.environ["KVH_KEEP"], os.environ["KVH_STEP_K"], os.environ["KVH_STEP_V"] = str(keep), str(sk), str(sv)
        os.environ["KVH_ROWNORM"] = "0"
        return v10.KVCompressor(model, tok)

    comps = {n: make(k, sk, sv) for n, k, sk, sv in CELLS}      # compress side, one per arm
    decs = {n: make(k, sk, sv) for n, k, sk, sv in CELLS}       # decompress side, as the judge's second process
    log(f"model loaded and {len(comps)} compressors built in {time.time() - t0:.0f}s; assets {assets}")

    @torch.no_grad()
    def prefill(item):
        sep = "\u2063KVHSPLIT\u2063"
        msgs = [{"role": "user", "content": item["context"] + sep + item["question"]}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        pre, post = prompt.split(sep)
        ctx = tok(pre, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
        tail = tok(post + item["answer_prefix"], return_tensors="pt",
                   add_special_tokens=False).input_ids.cuda()
        harness.ST.update(mode="prefill", W=64, queries={}, masks={})
        # Every arm's scorer reads the same prefill: one hook feeding all of them, not one prefill per arm.
        harness.ST["observe"] = lambda li, h, q, k, v: [c.observe_prefill(li, h, q, k, v) for c in comps.values()]
        hooks = [layer.self_attn.register_forward_pre_hook(
            lambda mod, a, k, i=i: harness.ST["hidden"].__setitem__(i, k["hidden_states"].clone()),
            with_kwargs=True) for i, layer in enumerate(model.model.layers)]
        try:
            cache = DynamicCache()
            model(input_ids=ctx, past_key_values=cache, use_cache=True, logits_to_keep=1)
        finally:
            for h in hooks:
                h.remove()
            harness.ST["observe"] = None
        return ctx, tail, [(layer.keys, layer.values) for layer in cache.layers]

    @torch.no_grad()
    def decode(out, tail, n, max_new):
        cache = DynamicCache()
        masks, kept = {}, 0
        for i, e in enumerate(out):
            k, v = e[0].to(torch.bfloat16), e[1].to(torch.bfloat16)
            assert k.shape == v.shape and k.shape[1] == 8 and k.shape[3] == 128, k.shape
            assert 1 <= k.shape[2] <= n, (k.shape, n)
            assert torch.isfinite(k).all() and torch.isfinite(v).all(), "non-finite KV"
            if len(e) == 3 and e[2] is not None:
                masks[i] = e[2]
                kept += int(e[2].sum())
            else:
                kept += 8 * k.shape[2]
            cache.update(k.contiguous(), v.contiguous(), i)
        harness.ST.update(mode="decode", masks=masks)
        pos = n
        for j in range(tail.shape[1] - 1):
            model(input_ids=tail[:, j:j + 1], position_ids=torch.tensor([[pos]], device="cuda"),
                  past_key_values=cache, use_cache=True)
            pos += 1
        nxt, gen = tail[:, -1:], []
        for _ in range(max_new):
            logits = model(input_ids=nxt, position_ids=torch.tensor([[pos]], device="cuda"),
                           past_key_values=cache, use_cache=True).logits[:, -1]
            t = int(logits.argmax(-1))
            if t in eos:
                break
            gen.append(t)
            nxt = torch.tensor([[t]], device="cuda")
            pos += 1
        return tok.decode(gen, skip_special_tokens=True), kept

    handles = {n: open(os.path.join(cells_dir, f"{n}.jsonl"), "w") for n, _, _, _ in CELLS}
    acc = {n: [] for n, _, _, _ in CELLS}
    per_cell = {n: 0.0 for n, _, _, _ in CELLS}
    done = 0
    t_loop = time.time()
    try:
        for item in rows[:n_items]:
            ti = time.time()
            ctx, tail, kv = prefill(item)
            n = ctx.shape[1]
            orig = sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in kv)
            del ctx
            for name, keep, sk, sv in CELLS:
                tc = time.time()
                c, d = comps[name], decs[name]
                obj = c.compress(kv, [None] * len(kv), {"input_ids": None, "context_length": n,
                                                        "query_window": 64})
                buf = io.BytesIO()
                torch.save(obj, buf)
                nbytes = buf.tell()
                del obj
                out = d.decompress(torch.load(io.BytesIO(buf.getvalue()), weights_only=False))
                pred, kept = decode(out, tail, n, item["max_new_tokens"])
                del out, buf
                sc = harness.score(pred, item["answer"], item["task"])
                r = dict(id=item["id"], task=item["task"], n=n, orig=orig, nbytes=nbytes,
                         kept_frac=kept / (8 * n * len(kv)), pred=pred, score=float(sc),
                         base_score=item["base_score"], item_hash=item["item_hash"], protocol=protocol,
                         arm=name, keep=keep, step_k=sk, step_v=sv)
                handles[name].write(json.dumps(r) + "\n")
                handles[name].flush()
                acc[name].append(r)
                per_cell[name] += time.time() - tc
            del kv, tail
            torch.cuda.empty_cache()
            done += 1
            el = time.time() - t_loop
            log(f"{item['id'][:34]:34s} {n:6d}tok {time.time() - ti:5.1f}s "
                f"[{done}/{len(rows[:n_items])}, loop {el:.0f}s] " +
                " ".join(f"{nm}={acc[nm][-1]['score']:.1f}/{acc[nm][-1]['orig'] / acc[nm][-1]['nbytes']:.0f}x"
                         for nm, _, _, _ in CELLS))
            if el > budget_s:
                log(f"budget {budget_s:.0f}s after {done} items; stopping in lockstep")
                break
    finally:
        for f in handles.values():
            f.close()

    # the decode must be the harness's decode, or nothing below counts: identity, one item, same pred
    agree = seen = 0
    if done:
        cc = harness.load_solution(os.path.join(KVH, "solutions", "identity.py"), model, tok)
        cd = harness.load_solution(os.path.join(KVH, "solutions", "identity.py"), model, tok)
        for item in rows[:done]:
            r = harness.run_item(model, tok, cc, cd, item)
            seen += 1
            agree += int(r["pred"] == item["base_pred"])
            log(f"identity cross-check {item['id']}: harness pred == committed baseline pred: "
                f"{r['pred'] == item['base_pred']}")
            break
    out = dict(items=done, cells_dir=cells_dir, per_cell={k: round(v, 1) for k, v in per_cell.items()},
               gpu_s=round(time.time() - t0, 1), su=round((time.time() - t0) / 60.0, 2),
               harness_identity_agreement=dict(agree=agree, of=seen))
    log(f"loop {time.time() - t_loop:.0f}s, total {out['gpu_s']}s = {out['su']} SU; "
        f"identity cross-check {agree}/{seen}")
    with open(os.path.join(OUT, "s3_timing.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out


def summary():
    cells_dir = os.path.join(OUT, "s3_cells")
    got = {}
    for name, _, _, _ in CELLS:
        p = os.path.join(cells_dir, f"{name}.jsonl")
        if os.path.exists(p):
            got[name] = [json.loads(x) for x in open(p) if x.strip()]
    if not got:
        raise SystemExit("no cells")
    common = set.intersection(*[{r["id"] for r in v} for v in got.values()])
    order = [r["id"] for r in got[CELLS[0][0]]]
    ids = [i for i in order if i in common]
    n = len(ids)
    log(f"analyse on {n} items across {len(got)} arms")

    table, base_sum = {}, None
    for name, keep, sk, sv in CELLS:
        if name not in got:
            continue
        m = {r["id"]: r for r in got[name]}
        rows = [m[i] for i in ids]
        base_sum = sum(r["base_score"] for r in rows)
        s = sum(r["score"] for r in rows)
        nbytes = sum(r["nbytes"] for r in rows)
        orig = sum(r["orig"] for r in rows)
        ntok = sum(r["n"] for r in rows)
        table[name] = dict(
            keep=keep, step_k=sk, step_v=sv, items=n,
            ratio=round(orig / nbytes, 2), kept_frac=round(sum(r["kept_frac"] for r in rows) / n, 4),
            bits_per_value=round(8.0 * nbytes / (ntok * VALUES_PER_TOKEN), 4),
            P=round(100.0 * s / base_sum, 2) if base_sum else None,
            score_sum=s, base_sum=base_sum, nbytes=nbytes, orig=orig,
            lost_items=sorted(r["id"] for r in rows if r["score"] < r["base_score"]),
            gained_items=sorted(r["id"] for r in rows if r["score"] > r["base_score"]),
            per_task={t: round(sum(r["score"] for r in rows if r["task"] == t) /
                               max(1e-9, sum(r["base_score"] for r in rows if r["task"] == t)), 3)
                      for t in sorted({r["task"] for r in rows})})

    # P = 95 contour, straight lines in (log ratio, P) between adjacent measured arms
    pts = sorted((t["ratio"], t["P"], k) for k, t in table.items())
    contour = dict(measured=[dict(arm=k, ratio=r, P=p) for r, p, k in pts], p_target=95.0)
    if all(p > 95.0 for _, p, _ in pts):
        contour.update(where="above every measured arm",
                       reading=f"P > 95 at every arm, including keep "
                               f"{min(t['keep'] for t in table.values())} ({pts[-1][0]}x); the contour lies at a "
                               f"ratio above {pts[-1][0]}x, i.e. at a smaller keep than any arm measured here")
    elif all(p < 95.0 for _, p, _ in pts):
        contour.update(where="below every measured arm",
                       reading=f"P < 95 at every arm, including keep "
                               f"{max(t['keep'] for t in table.values())} ({pts[0][0]}x); the contour lies at a "
                               f"ratio below {pts[0][0]}x, i.e. at a larger keep than any arm measured here")
    else:
        cross = None
        for (r0, p0, k0), (r1, p1, k1) in zip(pts, pts[1:]):
            if (p0 - 95.0) * (p1 - 95.0) <= 0 and p0 != p1:
                f = (95.0 - p0) / (p1 - p0)
                cross = dict(between=[k0, k1], ratio=round(r0 + f * (r1 - r0), 1),
                             keep=round(table[k0]["keep"] + f * (table[k1]["keep"] - table[k0]["keep"]), 4),
                             P=[p0, p1], ratio_endpoints=[r0, r1])
                break
        contour.update(where="between two measured arms", crossing=cross,
                       reading=(f"P = 95 at ratio {cross['ratio']}x (keep {cross['keep']}) between arms "
                                f"{cross['between']}, by straight interpolation on the two measured points"
                                if cross else "no bracketing pair, see measured points"))

    best = max(table.items(), key=lambda kv: kv[1]["ratio"])[1]
    board = sorted((b for b in BOARD if b["P"] is not None), key=lambda b: b["ratio"])
    matched = None
    for b0, b1 in zip(board, board[1:]):
        if b0["ratio"] <= best["ratio"] <= b1["ratio"]:
            f = (math.log(best["ratio"]) - math.log(b0["ratio"])) / (math.log(b1["ratio"]) - math.log(b0["ratio"]))
            matched = dict(ratio=best["ratio"], P=round(b0["P"] + f * (b1["P"] - b0["P"]), 2),
                           between=[b0, b1], how="linear in log(ratio) between the two board points that bracket it")
            break
    if matched is None:
        near = min(board, key=lambda b: abs(math.log(b["ratio"]) - math.log(best["ratio"])))
        matched = dict(ratio=best["ratio"], P=near["P"], nearest=near,
                       how="no board point brackets this ratio; the nearest one is quoted instead")
    report = dict(
        question="what is the deployed v10 codec's P at keep 0.03 / 0.05 / 0.08?",
        round="S3: keep sweep at step 1.6/1.5, RULER s16 26 items, one shared prefill per item",
        endpoint=dict(metric="P = 100 * sum(score) / sum(baseline score) on the same items",
                      score="harness.score (substring), the contest's designated metric",
                      baseline=BASE_R, baseline_protocol="agnostic:mask=normal, model pinned b968826d",
                      ratio="sum(orig)/sum(nbytes), nbytes = torch.save of the compress() object",
                      items=n, item_set="RULER s16, --skip 2 --per-task 2, 13 tasks x 2",
                      longbench="deferred under the 8 SU cap: 39 dev items cost another 153 s per arm of "
                                "identity-priced GPU time and identity scores only 28.2 % there"),
        arms=table, contour_p95=contour,
        leaderboard=[dict(**b, ours=bool(b["P"] is None)) for b in BOARD],
        gap_at_our_highest_ratio=dict(
            our_ratio=best["ratio"], our_P=best["P"], board_at_that_ratio=matched,
            points_behind=None if matched is None or best["P"] is None else round(matched["P"] - best["P"], 2),
            reading="what the board scores at our best arm's byte budget; the difference is what a better "
                    "selector (or a better coder at a fixed selector) would have to recover"),
        arithmetic=dict(
            orig_bytes_per_token=ORIG_PER_TOKEN, values_per_token=VALUES_PER_TOKEN,
            board_bits_per_value={str(b["ratio"]): round(16.0 / b["ratio"], 4) for b in BOARD},
            our_bits_per_value={k: t["bits_per_value"] for k, t in table.items()},
            note="bits per value = 8*nbytes / (tokens * 73728); keep x bits-per-kept-value = bits per value"),
    )
    t = os.path.join(OUT, "s3_timing.json")
    if os.path.exists(t):
        report["run"] = json.load(open(t))
    with open(os.path.join(OUT, "s3_report.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(dict(arms=table, contour=contour,
                          gap=report["gap_at_our_highest_ratio"], run=report.get("run")), indent=1))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", default="all", choices=("all", "selftest", "data", "run", "summary"))
    ap.add_argument("--items", type=int, default=26)
    ap.add_argument("--budget-s", type=float, default=380.0)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.step == "summary":
        return summary()
    rc = selftest()
    if rc != 0 or a.step == "selftest":
        return rc
    d = data()
    rows, _ = items(d)
    if a.step == "data":
        return 0
    assets = pack()
    run(rows, a.budget_s, assets, a.items)
    if a.step == "run":
        return 0
    return summary()


if __name__ == "__main__":
    raise SystemExit(main())
