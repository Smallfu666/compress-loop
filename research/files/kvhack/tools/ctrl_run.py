"""CTRL: does our ruler detect a method that is already known to work?

Tonight's 23 verdicts were all negative and the pipeline has never been shown to see a success. This runs the
two controls that decide whether those verdicts mean anything, on the same 26-item RULER s16 slice every other
ds try used:

    kvzap25  KVzap-Linear selection, keep 0.25, steps 0.5/0.7   the known-good arm  -> expected ~100
    rand25   random selection, keep 0.25, steps 0.5/0.7         the known-bad arm   -> expected far below 95
    identity the committed baseline rows themselves             -> 100 by construction, 0 SU

The public result being reproduced is KVzap-Linear + INT4 at 25 % keep, participant-reported P 99.85 (and P 99.86
on their own 100 RULER questions) in `notes/public_contest_recon.md`. INT4 is ~4 bits per value; our coder at steps
0.5/0.7 is coarser in bits but the per-head KLT makes it near-lossless (v10 handover: keep 0.20, steps 0.5/0.7,
P 100 on 11 RULER 4k items). The control is deliberately the most favourable coder we have: a positive control has
to give the known-good method its best shot, otherwise a low score does not indict the ruler.

The only difference between the two arms is which slots are kept. Same codec, same keep budget, same forced tail,
same assets, one shared prefill per item.

Decision rule, fixed before the run:
- kvzap25 P >= 95            -> the ruler sees a known-good method; the 23 negative verdicts stand.
- 90 <= kvzap25 P < 95      -> edge: record the local-vs-official offset, no verdict on the ruler.
- kvzap25 P < 90            -> the ruler is broken: every verdict it produced has to be re-examined.
- rand25 P >= 95            -> the item set is not discriminating; the pass above is void.
"""
import argparse
import io
import json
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
KEEP = 0.25
STEP_K, STEP_V = 0.5, 0.7
CELLS = [("kvzap25", "kvzap"), ("rand25", "random")]
ORIG_PER_TOKEN = 2 * 36 * 8 * 128 * 2
VALUES_PER_TOKEN = 2 * 36 * 8 * 128
PUBLIC = dict(method="KVzap-Linear + INT4", keep=0.25, official_P=99.85, local_P=99.86,
              source="kvhack/notes/public_contest_recon.md @ 51d4f62, participant-reported")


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
    """Cheap checks that need no GPU: the arms, the bake, the baseline file."""
    assert [c[0] for c in CELLS] == ["kvzap25", "rand25"]
    assert [c[1] for c in CELLS] == ["kvzap", "random"]
    assert abs(KEEP - PUBLIC["keep"]) < 1e-9, "the positive control must sit at the public keep"
    rows = [json.loads(line) for line in open(BASE_R)]
    assert len(rows) == 26, len(rows)
    assert all("item_hash" in r and "score" in r for r in rows)
    log(f"baseline: {len(rows)} items, sum score {sum(r['score'] for r in rows):.2f}, identity P=100 by construction")
    log("selftest ok")
    return 0


def cache_home():
    return os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")


def data():
    """The RULER parquet directory, resolved from the job's own HF cache: the compute nodes have no network."""
    d = os.environ.get("KVH_DATA", "")
    if not d or not os.path.isdir(d):
        import glob
        g = sorted(glob.glob(os.path.join(cache_home(), "huggingface", "hub",
                                         "datasets--simonjegou--ruler", "snapshots", "*", "")))
        d = g[-1].rstrip("/") if g else ""
    if not d or not os.path.isdir(d):
        raise SystemExit(f"KVH_DATA={d!r} is not a directory and the HF cache has no ruler snapshot")
    assert os.path.exists(os.path.join(d, "16384", "test-00000-of-00001.parquet")), d
    os.environ["KVH_DATA"] = d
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
    # A silent hash mismatch would run the job on a subset and waste the whole SU budget.
    assert len(out) == 26, f"only {len(out)} of the 26 committed s16 items matched the baseline"
    return out, base


def pack():
    """The assets every arm shares: the deployed per-head basis, int8, plus the KVzap scorer."""
    store = os.environ.get("KVH_STORE") or os.path.join(cache_home(), "kvh-lowrank")
    for f in ("klt_v1.pt", "assets_kvzap.pt"):
        if not os.path.exists(os.path.join(store, f)):
            raise SystemExit(f"store {store} has no {f}")
    out = os.path.join(OUT, "ctrl_pack")
    rc = sh([PY, "tools/pack_v10.py", "--klt", os.path.join(store, "klt_v1.pt"),
             "--kvzap", os.path.join(store, "assets_kvzap.pt"), "--unit", "head", "--fit", "all",
             "--out-dir", out, f"KVH_KEEP={KEEP}", f"KVH_STEP_K={STEP_K}", f"KVH_STEP_V={STEP_V}"], "ctrl_pack")
    if rc != 0:
        raise SystemExit("pack failed")
    # The packed file is solutions/v10.py with the KVH_* lookups baked to literals (pack_v10.bake). The arms run the
    # env-driven source, so the bake has to agree with the env this job sets, or the control is not the packed codec.
    text = open(os.path.join(out, "compress.py")).read()
    assert "os.environ" not in text, "compress.py still reads the environment"
    for line in (f"self.keep = float('{KEEP}')", f"float('{STEP_K}'), float('{STEP_V}')"):
        assert line in text, f"compress.py does not carry {line!r}"
        log(f"bake check: {line} is in compress.py")
    return os.path.join(out, "assets.pt")


def run(rows, budget_s, assets, n_items):
    import statistics
    import torch
    sys.path.insert(0, KVH)
    import harness
    import solutions.v10 as v10
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

    cells_dir = os.path.join(OUT, "ctrl_cells")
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
    os.environ["KVH_KEEP"], os.environ["KVH_STEP_K"], os.environ["KVH_STEP_V"] = str(KEEP), str(STEP_K), str(STEP_V)
    os.environ["KVH_ROWNORM"] = "0"

    def make(kind):
        c = v10.KVCompressor(model, tok)
        if kind == "random":
            # The same codec and the same selection code, with the KVzap score replaced by noise: only the ranking
            # changes, so the arms differ in exactly one thing. Seeded per item so the mask is reproducible.
            def _scores(kv, c=c):
                n, Hn, dev = kv[0][0].shape[2], kv[0][0].shape[1], kv[0][0].device
                g = torch.Generator(device=dev).manual_seed(1_000_003 + c.seed)
                return torch.rand((len(kv), Hn, n), device=dev, generator=g)
            c._scores = _scores
        c.seed = 0
        return c

    comps = {n: make(k) for n, k in CELLS}
    decs = {n: make(k) for n, k in CELLS}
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
        # One hook feeding every arm's scorer: one prefill per item, not one per arm.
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

    handles = {n: open(os.path.join(cells_dir, f"{n}.jsonl"), "w") for n, _ in CELLS}
    acc = {n: [] for n, _ in CELLS}
    per_cell = {n: 0.0 for n, _ in CELLS}
    done = 0
    cap = n_items
    times = []
    t_loop = time.time()
    try:
        for idx, item in enumerate(rows[:n_items]):
            ti = time.time()
            for c in comps.values():
                c.seed = idx
            ctx, tail, kv = prefill(item)
            n = ctx.shape[1]
            orig = sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in kv)
            del ctx
            for name, _ in CELLS:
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
                         arm=name, keep=KEEP, step_k=STEP_K, step_v=STEP_V)
                handles[name].write(json.dumps(r) + "\n")
                handles[name].flush()
                acc[name].append(r)
                per_cell[name] += time.time() - tc
            del kv, tail
            torch.cuda.empty_cache()
            done += 1
            el = time.time() - t_loop
            log(f"{item['id'][:34]:34s} {n:6d}tok {time.time() - ti:5.1f}s "
                f"[{done}/{min(cap, n_items)}, loop {el:.0f}s] " +
                " ".join(f"{nm}={acc[nm][-1]['score']:.1f}/{acc[nm][-1]['orig'] / acc[nm][-1]['nbytes']:.0f}x"
                         for nm, _ in CELLS))
            if done == 1:
                log(f"first item {time.time() - ti:.1f}s (not used alone: the first item pays warmup and is often "
                    f"the largest)")
            times.append(time.time() - ti)
            if len(times) >= 3:
                # Size the rest from the median of what the loop has actually cost, so one slow first item does not
                # throw away half the item set, and the job still stops inside its SU budget.
                per_item = statistics.median(times)
                cap = min(n_items, done + int(max(0.0, budget_s - sum(times)) / max(per_item, 1e-6)))
                log(f"median {per_item:.1f}s/item -> cap {cap} items (budget {budget_s:.0f}s, loop {el:.0f}s)")
            if el > budget_s or done >= cap:
                log(f"stopping after {done} items in lockstep (budget {budget_s:.0f}s, cap {cap})")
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
    with open(os.path.join(OUT, "ctrl_timing.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out


def summary(dirs=None):
    cells_dir = os.path.join(OUT, "ctrl_cells")
    got = {}
    for d in (dirs or [cells_dir]):
        for name, _ in CELLS:
            p = os.path.join(d, f"{name}.jsonl")
            if os.path.exists(p):
                got.setdefault(name, []).extend(json.loads(x) for x in open(p) if x.strip())
    if not got:
        raise SystemExit("no cells")
    for name in got:
        seen, uniq = set(), []
        for r in got[name]:
            if r["id"] not in seen:
                seen.add(r["id"])
                uniq.append(r)
        got[name] = uniq
    common = set.intersection(*[{r["id"] for r in v} for v in got.values()])
    order = [r["id"] for r in got[CELLS[0][0]]]
    ids = [i for i in order if i in common]
    n = len(ids)
    log(f"analyse on {n} items across {len(got)} arms from {len(dirs or [cells_dir])} cell dir(s)")

    table, base_sum = {}, None
    for name, kind in CELLS:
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
            selector=kind, keep=KEEP, step_k=STEP_K, step_v=STEP_V, items=n,
            ratio=round(orig / nbytes, 2), kept_frac=round(sum(r["kept_frac"] for r in rows) / n, 4),
            bits_per_value=round(8.0 * nbytes / (ntok * VALUES_PER_TOKEN), 4),
            P=round(100.0 * s / base_sum, 2) if base_sum else None,
            score_sum=s, base_sum=base_sum, nbytes=nbytes, orig=orig,
            lost_items=sorted(r["id"] for r in rows if r["score"] < r["base_score"]),
            gained_items=sorted(r["id"] for r in rows if r["score"] > r["base_score"]),
            per_task={t: round(sum(r["score"] for r in rows if r["task"] == t) /
                               max(1e-9, sum(r["base_score"] for r in rows if r["task"] == t)), 3)
                      for t in sorted({r["task"] for r in rows})})
    table["identity"] = dict(selector="none", items=n, P=100.0, score_sum=base_sum, base_sum=base_sum,
                             note="the committed baseline rows themselves: P is 100 by construction, 0 SU")

    pos = table["kvzap25"]["P"]
    neg = table["rand25"]["P"] if "rand25" in table else None
    if pos is None:
        verdict = dict(ruler="NO RESULT", why="no complete items")
    elif neg is not None and neg >= 95.0:
        verdict = dict(ruler="VOID", why=f"the negative control scored {neg}, so this slice cannot separate a "
                                        f"good selector from a random one; the positive control proves nothing")
    elif pos >= 95.0:
        verdict = dict(ruler="PASSES", why=f"the known-good arm scores {pos} on the same slice and metric that "
                                           f"produced 23 negative verdicts, so the ruler detects a known-good method")
    elif pos >= 90.0:
        verdict = dict(ruler="EDGE", why=f"the known-good arm scores {pos}, {PUBLIC['official_P'] - pos:.2f} below "
                                        f"the participant-reported official {PUBLIC['official_P']}; the offset is "
                                        f"recorded and no verdict is claimed on the ruler")
    else:
        verdict = dict(ruler="BROKEN", why=f"the known-good arm scores {pos}, below the 90 bar: a method the public "
                                          f"record scores {PUBLIC['official_P']} is not detected here, so every "
                                          f"verdict this pipeline produced has to be re-examined")

    report = dict(
        question="does our ruler detect a method that is already known to work?",
        round="CTRL: KVzap-Linear keep 0.25 vs random keep 0.25, RULER s16 26 items, one shared prefill per item",
        endpoint=dict(metric="P = 100 * sum(score) / sum(baseline score) on the same items",
                      score="harness.score (substring), the contest's designated metric",
                      baseline=BASE_R, baseline_protocol="agnostic:mask=normal, model pinned b968826d",
                      ratio="sum(orig)/sum(nbytes), nbytes = torch.save of the compress() object",
                      items=n, item_set="RULER s16, --skip 2 --per-task 2, 13 tasks x 2"),
        preregistered_rule=dict(
            source="kvhack/tools/ctrl_run.py docstring, written before the run",
            bands=dict(pass_="kvzap25 P >= 95", edge="90 <= P < 95", broken="P < 90",
                       void="rand25 P >= 95")),
        public_reference=PUBLIC,
        arms=table, verdict=verdict,
    )
    t = os.path.join(OUT, "ctrl_timing.json")
    runs = [json.load(open(t))] if os.path.exists(t) else []
    for d in (dirs or []):
        t2 = os.path.join(os.path.dirname(d.rstrip("/")), "ctrl_timing.json")
        if os.path.exists(t2):
            runs.append(json.load(open(t2)))
    if runs:
        report["runs"] = runs
        report["spend"] = dict(gpu_s=round(sum(r.get("gpu_s", 0) for r in runs), 1),
                               su=round(sum(r.get("su", 0) for r in runs), 2),
                               note="one GPU, H200 at 60 SU per GPU-hour: SU = gpu_s / 60")
    with open(os.path.join(OUT, "ctrl_report.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(dict(arms=table, verdict=verdict, runs=report.get("runs"), spend=report.get("spend")),
                     indent=1))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", default="all", choices=("all", "selftest", "data", "run", "summary"))
    ap.add_argument("--items", type=int, default=26)
    ap.add_argument("--budget-s", type=float, default=420.0)
    ap.add_argument("--ids", default="", help="comma-separated item ids: a top-up over the items an earlier job "
                                             "did not reach")
    ap.add_argument("--cells", default="", help="extra cell directories for --step summary, colon-separated")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.step == "summary":
        return summary([d for d in a.cells.split(":") if d] or None)
    rc = selftest()
    if rc != 0 or a.step == "selftest":
        return rc
    d = data()
    rows, _ = items(d)
    if a.ids:
        want = [x for x in a.ids.split(",") if x]
        have = {r["id"] for r in rows}
        missing = [x for x in want if x not in have]
        assert not missing, f"not committed s16 items: {missing}"
        rows = [r for r in rows if r["id"] in set(want)]
        assert len(rows) == len(want), (len(rows), len(want))
        log(f"running only {len(rows)} requested items")
    if a.step == "data":
        return 0
    assets = pack()
    run(rows, a.budget_s, assets, a.items)
    if a.step == "run":
        return 0
    return summary()


if __name__ == "__main__":
    raise SystemExit(main())
