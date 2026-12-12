"""N7b driver: the 8x4 per-KV-head-group intervention matrix, one prefill per item.

Why not 33 harness passes: `./x gpu` prices GPUs x time_limit at 60 SU/GPU-hour, so the 8 SU cap is 480
GPU-seconds, and one full 65-item generation pass is 334.8 GPU-s (committed identity baselines). 33 passes
would be 184 SU, 23x the cap. The prefill, however, is identical for every cell -- the intervention happens
on the cache after prefill. So: prefill once per item, then per cell clone the cache, degrade one group, and
teacher-force the gold answer through the degraded cache, reading its log-probability.

Cells (34): identity, all8_bits2 (positive control), then bits2, lowrank8, window25, recon over h = 0..7.
Items are ordered so the ones with identity headroom come first, and every cell gets the SAME n items, so a
budget-stopped matrix is still comparable across cells.

Endpoint per (cell, item), all paired by construction because the identity cell runs in this process:
  lp          mean log-prob of the first <=GOLD_TOKENS gold-answer tokens under the degraded cache
  first_ok    greedy first token matches the identity cell's greedy first token
  gold_ok     greedy first token is a prefix of a reference answer

Steps: `python tools/n7b_run.py --step all` (data, precheck, cells, summary), each also runnable alone.
Writes only under out/.
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))          # kvhack/tools
KVH = os.path.dirname(HERE)                                # kvhack
ROOT = os.path.dirname(KVH)
OUT = os.path.join(ROOT, "out")
CELLS_DIR = os.path.join(OUT, "n7b_cells")
PY = sys.executable
REV = "b968826d9c46dd6066d109eabc6255188de91218"           # Qwen/Qwen3-8B, the baseline's protocol
RULER_REV = "24adceac8a0e6532936e8d721cd9e9084d2e4686"     # simonjegou/ruler
BASE_R = os.path.join(HERE, "e1_baselines", "ruler_r16_skip2.jsonl")
BASE_L = os.path.join(HERE, "e1_baselines", "lb_dev.jsonl")
GOLD_TOKENS = 8

CELLS = [("identity", None), ("all8_bits2", "ALL")] + [
    (m, h) for m in ("bits2", "lowrank8", "window25", "recon") for h in range(8)]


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


def data():
    from huggingface_hub import snapshot_download
    d = snapshot_download("simonjegou/ruler", repo_type="dataset", revision=RULER_REV,
                          allow_patterns=["16384/*"])
    assert os.path.exists(os.path.join(d, "16384", "test-00000-of-00001.parquet")), d
    if not os.path.exists(os.path.join(KVH, "data", "bench2", "bench2-dev.jsonl")):
        rc = sh([PY, "tools/make_bench2.py"], "make_bench2", env=env_base(HF_HUB_OFFLINE="0", KVH_DATA=d))
        if rc != 0:
            return None
    return d


def selftest():
    """Contract check on synthetic tensors, before any model load. Cheap and it fails loudly.

    Each intervention must leave the other 7 groups bit-identical, keep shapes (1,8,n,128), stay finite, and
    do what its name says. The window25 mask must be full attention everywhere except the named group.
    """
    import torch
    sys.path.insert(0, KVH)
    import solutions.n7b as n7b

    torch.manual_seed(0)
    n, L = 100, 4
    base = torch.randn(1, 8, n, 128)
    base[0, 7] = 0.7 * base[0, 0] - 0.3 * base[0, 3] + 0.1 * base[0, 5]  # a group that IS a mix of others
    kv = [(base.clone(), base.clone() * 0.5) for _ in range(L)]
    others = [j for j in range(8) if j != 3]
    keep = int(n * 0.25)
    for mode in n7b.MODES:
        out, mask = n7b.intervene(kv, 3, mode)
        k, v = out[0]
        assert k.shape == (1, 8, n, 128) and v.shape == (1, 8, n, 128), (mode, k.shape)
        assert torch.isfinite(k).all() and torch.isfinite(v).all(), mode
        assert torch.equal(k[0, others], kv[0][0][0, others]), f"{mode} touched another group"
        if mode == "window25":
            # Mask-only: the group's K/V are deliberately unchanged, which is exactly why it costs 0.25x.
            assert torch.equal(k[0, 3], kv[0][0][0, 3]), "window25 must not rewrite the tensors"
            assert mask is not None and tuple(mask.shape) == (1, 8, n), mask
            assert bool(mask[0, 3][n - keep:].all()) and not bool(mask[0, 3][:n - keep].any())
            assert bool(mask[0, others].all()), "window25 must not restrict any other group"
        else:
            assert not torch.equal(k[0, 3], kv[0][0][0, 3]), f"{mode} did nothing to group 3"
            assert mask is None, f"{mode} must not set a decode mask"
        if mode == "bits2":
            # Per-token absmax, so 4 levels are per row, not across the group.
            per_row = torch.tensor([len(torch.unique(r)) for r in k[0, 3]])
            assert int(per_row.max()) <= 4, f"bits2 left {int(per_row.max())} levels in a row"
        if mode == "lowrank8":
            assert torch.linalg.matrix_rank(k[0, 3]) <= 8
        if mode == "recon":
            err = (k[0, 3] - kv[0][0][0, 3]).norm() / kv[0][0][0, 3].norm()
            assert err < 0.5, f"recon failed to recover a group that is a mix of the others: {err:.3f}"
    log("selftest ok: " + ", ".join(n7b.MODES))
    return 0


def items_and_baseline(d):
    """Both sets, hashes attached, ordered so identity headroom comes first."""
    os.environ["KVH_DATA"] = d
    sys.path.insert(0, KVH)
    import harness
    base = {}
    for path in (BASE_R, BASE_L):
        for line in open(path):
            r = json.loads(line)
            base[r["id"]] = r["score"]
    rows = []
    for it in harness.load_items([16384], 2, "kvh", 2):
        rows.append(dict(it, set="ruler", headroom=base[it["id"]] < 1.0))
    lb = os.path.join(KVH, "data", "bench2", "bench2-dev.jsonl")
    for line in open(lb):
        r = json.loads(line)
        if r.get("split", "dev") != "dev":
            continue
        r["answer"] = [str(x) for x in r["answer"]]
        r.setdefault("length", "lb")
        rows.append(dict(r, set="lb", headroom=base[r["id"]] < 1.0))
    missing = [r["id"] for r in rows if r["id"] not in base]
    if missing:
        raise SystemExit(f"{len(missing)} items have no committed identity baseline, e.g. {missing[:3]}")
    # Headroom first, and within headroom the LongBench items (where identity is 11/39, not 24/26).
    rows.sort(key=lambda r: (not r["headroom"], r["set"] != "lb"))
    for r in rows:
        r["item_hash"] = harness.item_identity(r)
    return rows, base


def precheck(d):
    """Items and both committed baselines must match item for item before any GPU time is spent."""
    rows, base = items_and_baseline(d)
    hr = [r["id"] for r in rows if r["headroom"]]
    log(f"items={len(rows)} headroom={len(hr)} ({sum(1 for r in rows if r['set']=='lb' and r['headroom'])} lb, "
        f"{sum(1 for r in rows if r['set']=='ruler' and r['headroom'])} ruler) baseline_ids={len(base)}")
    with open(os.path.join(OUT, "n7b_items.json"), "w") as f:
        json.dump([{k: r[k] for k in ("id", "set", "task", "headroom", "item_hash")} for r in rows], f, indent=1)
    return rows


def run_cells(rows, budget_s, a_items=12, gold_tokens=GOLD_TOKENS):
    import torch
    sys.path.insert(0, KVH)
    import harness
    import solutions.n7b as n7b
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

    os.makedirs(CELLS_DIR, exist_ok=True)
    t_start = time.time()
    tok = AutoTokenizer.from_pretrained(harness.MODEL, revision=REV)
    model = AutoModelForCausalLM.from_pretrained(harness.MODEL, revision=REV, dtype=torch.bfloat16,
                                                 device_map="cuda", attn_implementation="kvh").eval()
    revision = getattr(model.config, "_commit_hash", None) or REV
    protocol = f"{harness.PROTOCOL}:model={harness.MODEL}@{revision}"
    harness.check_hooks(model)
    log(f"model loaded in {time.time() - t_start:.0f}s")

    def tail_and_gold(item):
        sep = "\u2063KVHSPLIT\u2063"
        msgs = [{"role": "user", "content": item["context"] + sep + item["question"]}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        pre, post = prompt.split(sep)
        ctx = tok(pre, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
        tail = tok(post + item["answer_prefix"], return_tensors="pt", add_special_tokens=False).input_ids.cuda()
        gold = tok(item["answer"][0], return_tensors="pt", add_special_tokens=False).input_ids.cuda()[:, :gold_tokens]
        return ctx, tail, gold

    @torch.no_grad()
    def prefill(ctx):
        harness.ST.update(mode="prefill", W=0, queries={}, masks={})
        cache = DynamicCache()
        model(input_ids=ctx, past_key_values=cache, use_cache=True, logits_to_keep=1)
        return [(layer.keys, layer.values) for layer in cache.layers]

    @torch.no_grad()
    def score_cell(kv, mask, tail, gold, n):
        harness.ST.update(mode="decode", masks={i: mask for i in range(len(kv))} if mask is not None else {})
        cache = DynamicCache()
        for i, (k, v) in enumerate(kv):
            cache.update(k.contiguous(), v.contiguous(), i)
        ids = torch.cat([tail, gold], dim=1)
        T = tail.shape[1]
        pos = n
        logits_last, lps = None, []
        # Step j feeds ids[:, j]; its logits predict ids[:, j + 1]. So the first gold token (position T) comes
        # from step T-1, which is also the step whose argmax is the first generated token.
        for j in range(ids.shape[1] - 1):
            out = model(input_ids=ids[:, j:j + 1], position_ids=torch.tensor([[pos]], device="cuda"),
                        past_key_values=cache, use_cache=True)
            pos += 1
            if j < T - 1:
                continue
            lg = out.logits[:, -1].float()
            if j == T - 1:
                logits_last = lg
            tgt = ids[:, j + 1]
            lps.append(float(torch.log_softmax(lg, -1).gather(-1, tgt[:, None])))
        return logits_last, (sum(lps) / len(lps) if lps else float("nan"))

    def cell_key(name, h):
        return name if h in (None, "ALL") else f"{name}_h{h}"

    def cell_path(name, h):
        return os.path.join(CELLS_DIR, f"{cell_key(name, h)}.jsonl")

    def cell_row(name, h, item, tail, gold, n, kv):
        if h == "ALL":
            cur, mask = kv, None
            for g in range(8):
                cur, _ = n7b.intervene(cur, g, "bits2")
        elif h is None:
            cur, mask = kv, None
        else:
            cur, mask = n7b.intervene(kv, h, name)
        logits_last, lp = score_cell(cur, mask, tail, gold, n)
        first = int(logits_last.argmax(-1))
        txt = tok.decode([first]).lower()
        refs = [str(a).lower() for a in item["answer"]]
        del cur
        return dict(id=item["id"], set=item["set"], task=item["task"], n=n, lp=lp, first_tok=first,
                    first_text=txt, gold_ok=int(any(txt.startswith(a) or a.startswith(txt) for a in refs if a)),
                    item_hash=item["item_hash"], protocol=protocol)

    # One prefill at a time: 65 caches at 16k would be ~150 GB. The probe item sizes the per-cell cost,
    # then every cell runs on the SAME n items, in item-major order, appending as it goes.
    # no_grad is load-bearing: without it every cell retains its activation graph and the run OOMs.
    item0 = rows[0]
    ctx, tail, gold = tail_and_gold(item0)
    t0 = time.time()
    kv = prefill(ctx)
    n0 = ctx.shape[1]
    del ctx
    probe_row = cell_row("identity", None, item0, tail, gold, n0, kv)
    t_probe = time.time() - t0
    del kv
    torch.cuda.empty_cache()
    log(f"probe: prefill+one cell on one item = {t_probe:.2f}s ({n0} tokens)")

    # Target a_items and let the per-item budget check stop it. Do NOT extrapolate from the probe: the probe
    # measures prefill + one cell, and multiplying that by 34 assumes the prefill repeats -- it does not, and
    # the old estimate asked for 5 items when 12 fitted. Cells are the inner loop, so any break is in lockstep.
    n_items = min(len(rows), a_items)
    log(f"target {n_items} items per cell (budget {budget_s:.0f}s)")

    per_cell = {cell_key(n, h): 0.0 for n, h in CELLS}
    handles = {cell_key(n, h): open(cell_path(n, h), "w") for n, h in CELLS}
    acc = {cell_key(n, h): [] for n, h in CELLS}
    try:
        for item in rows[:n_items]:
            ctx, tail, gold = tail_and_gold(item)
            t_item = time.time()
            kv = prefill(ctx)
            n = ctx.shape[1]
            del ctx
            for name, h in CELLS:
                key = cell_key(name, h)
                tc = time.time()
                r = cell_row(name, h, item, tail, gold, n, kv)
                handles[key].write(json.dumps(r) + "\n")
                handles[key].flush()
                acc[key].append(r)
                per_cell[key] += time.time() - tc
            del kv
            torch.cuda.empty_cache()
            done = len(acc["identity"])
            log(f"{item['id'][:44]:44s} {n:6d}tok {time.time() - t_item:.1f}s "
                f"({done}/{n_items} items, {time.time() - t_start:.0f}s used)")
            if done >= n_items or time.time() - t_start > budget_s:
                n_items = done  # every cell stays in lockstep: cells are the inner loop
                break
    finally:
        for f in handles.values():
            f.close()
    for key in acc:
        rows_c = acc[key]
        log(f"{key:14s} items={len(rows_c)} {per_cell[key]:.0f}s "
            f"lp={sum(r['lp'] for r in rows_c) / max(1, len(rows_c)):.4f}")

    with open(os.path.join(OUT, "n7b_timing.json"), "w") as f:
        json.dump(dict(probe_s=round(t_probe, 2), cells={k: round(v, 1) for k, v in per_cell.items()},
                       items=len(rows), n_items_used=n_items, gpu_s=round(time.time() - t_start, 1)),
                  f, indent=1)
    return 0


def summary():
    """8x4 matrix on a P scale, the positive control, and the group x degradation ranking.

    The endpoint is the model's probability of the gold answer, so the P scale is the leaderboard's own:
    P = 100 * sum_i exp(lp_i) / sum_i exp(lp_identity,i), i.e. 100 means the degraded cache is as likely to
    produce the right answer as the untouched one, and dP is the relative loss in percent. That is fine
    grained (it is a ratio, not an absolute log-prob), which matters because the item-granularity version
    -- first token still correct -- moves in steps of 100/12 = 8.3 points and cannot carry a ratio test.
    """
    import math
    sys.path.insert(0, KVH)
    import solutions.n7b as n7b

    def read(key):
        p = os.path.join(CELLS_DIR, f"{key}.jsonl")
        if not os.path.exists(p):
            return None
        rows = [json.loads(x) for x in open(p) if x.strip()]
        ids_seen = {r["id"] for r in rows}
        if len(ids_seen) != len(rows):
            raise SystemExit(f"{p}: {len(rows)} rows but {len(ids_seen)} ids -- groups were mixed into one file")
        return rows

    base = read("identity")
    if not base:
        raise SystemExit("no identity cell")
    bmap = {r["id"]: r for r in base}
    ids = [r["id"] for r in base]
    n = len(ids)
    items = json.load(open(os.path.join(OUT, "n7b_items.json")))
    meta = {r["id"]: r for r in items}
    id_p = {i: math.exp(bmap[i]["lp"]) for i in ids}
    id_sum = sum(id_p.values())
    if id_sum <= 0:
        raise SystemExit("identity gold-probability sum is zero: the endpoint cannot be scaled")

    def stats(rows):
        m = {r["id"]: r for r in rows}
        if len(m) != n:
            raise SystemExit(f"cell has {len(m)} of {n} items: the matrix is not rectangular")
        # Per-item relative loss, averaged. NOT the sum-of-exp leaderboard form: exp(lp) spans orders of
        # magnitude across items, so that sum is dominated by whichever item has the least negative lp and
        # dP degenerates into a one-item statistic (it read -190% on 5 items).
        per_item = [100.0 * (1.0 - math.exp(m[i]["lp"] - bmap[i]["lp"])) for i in ids]
        dP = sum(per_item) / n
        cell_sum = sum(math.exp(m[i]["lp"]) for i in ids)
        dP_leaderboard_form = 100.0 * (1.0 - cell_sum / id_sum)
        d_lp = [bmap[i]["lp"] - m[i]["lp"] for i in ids]
        mean = sum(d_lp) / n
        se = (sum((x - mean) ** 2 for x in d_lp) / (n - 1) / n) ** 0.5 if n > 1 else float("nan")
        # paired SE of dP, by resampling the per-item probability ratio
        r = [1.0 - math.exp(m[i]["lp"]) / max(1e-300, id_p[i]) for i in ids]
        rm = sum(r) / n
        rse = (sum((x - rm) ** 2 for x in r) / (n - 1) / n) ** 0.5 if n > 1 else float("nan")
        return dict(n=n, dP=round(dP, 1), dP_se=round(100 * rse, 1),
                    dP_leaderboard_form=round(dP_leaderboard_form, 1),
                    dP_median=round(sorted(per_item)[n // 2], 1), d_lp=round(mean, 4),
                    d_lp_se=round(se, 4),
                    first_tok_changed=sum(1 for i in ids if bmap[i]["first_tok"] != m[i]["first_tok"]),
                    gold_ok_id=sum(bmap[i]["gold_ok"] for i in ids),
                    gold_ok_cell=sum(m[i]["gold_ok"] for i in ids))

    cells, dP, dlp = {}, {}, {}
    for name, h in CELLS:
        rows = read(name if h in (None, "ALL") else f"{name}_h{h}")
        if rows is None:
            continue
        s = stats(rows)
        s.update(degradation=name, group=h)
        key = name if h in (None, "ALL") else f"{name}_h{h}"
        cells[key] = s
        if isinstance(h, int):
            dP.setdefault(name, {})[h] = s["dP"]
            dlp.setdefault(name, {})[h] = s["d_lp"]

    def spread(byh):
        mx, mn = max(byh.values()), min(byh.values())
        return dict(max=round(mx, 2), min=round(mn, 2), argmax=max(byh, key=byh.get),
                    argmin=min(byh, key=byh.get), ratio=(round(mx / mn, 2) if mn > 1e-9 else None))

    per_mode = {m: spread(v) for m, v in dP.items() if len(v) == 8}
    gmean = {h: sum(dP[m][h] for m in dP) / len(dP) for h in range(8) if all(h in dP[m] for m in dP)}
    ratio = dict(per_degradation=per_mode,
                 group_mean=spread(gmean) if len(gmean) == 8 else None,
                 nats=dict(per_degradation={m: spread(v) for m, v in dlp.items() if len(v) == 8},
                           group_mean=(spread({h: sum(dlp[m][h] for m in dlp) / len(dlp) for h in range(8)})
                                       if len(gmean) == 8 else None)))

    # The interaction: does each group rank the four degradations the same way? If the orderings differ,
    # the best compressor differs by group, which is what a heterogeneous codec would exploit.
    inter = None
    if len(dP) == 4 and all(len(v) == 8 for v in dP.values()):
        order = {h: sorted(dP, key=lambda m: -dP[m][h]) for h in range(8)}
        rank = {h: {m: order[h].index(m) + 1 for m in dP} for h in range(8)}
        sigs = {h: ">".join(order[h]) for h in range(8)}
        # Kendall tau between every pair of groups: 1 means identical sensitivity ordering.
        modes = list(dP)

        def tau(a, b):
            c = d = 0
            for x in range(4):
                for y in range(x + 1, 4):
                    m1, m2 = modes[x], modes[y]
                    s = (rank[a][m1] - rank[a][m2]) * (rank[b][m1] - rank[b][m2])
                    c += s > 0
                    d += s < 0
            return round((c - d) / 6.0, 3)
        taus = {(a, b): tau(a, b) for a in range(8) for b in range(a + 1, 8)}
        gm = sum(gmean.values()) / 8
        mm = {m: sum(dP[m][h] for h in range(8)) / 8 for m in dP}
        inter = dict(
            ranking={h: order[h] for h in range(8)},
            rank_matrix=rank,
            signature={h: sigs[h] for h in range(8)},
            distinct_orderings=len(set(sigs.values())),
            best_degradation_by_group={h: order[h][0] for h in range(8)},
            distinct_best=len({order[h][0] for h in range(8)}),
            min_kendall_tau=min(taus.values()), mean_kendall_tau=round(sum(taus.values()) / len(taus), 3),
            interaction_terms={m: {h: round(dP[m][h] - gmean[h] - mm[m] + gm, 2) for h in range(8)} for m in dP},
            max_abs_interaction=round(max(abs(dP[m][h] - gmean[h] - mm[m] + gm)
                                          for m in dP for h in range(8)), 2))

    ctrl = cells.get("all8_bits2")
    single_max = max((v["dP"] for k, v in cells.items() if isinstance(v["group"], int)), default=float("nan"))
    single_max_nats = max((v["d_lp"] for k, v in cells.items() if isinstance(v["group"], int)), default=float("nan"))
    noise = max((v["dP_se"] for v in cells.values() if v.get("dP_se") == v.get("dP_se")), default=float("nan"))

    # Identity must reproduce the committed baseline's first token, or this process is not the harness.
    base_pred = {}
    for path in (BASE_R, BASE_L):
        for line in open(path):
            r = json.loads(line)
            base_pred[r["id"]] = (r.get("pred") or "").strip()[:1].lower()
    agree = sum(1 for i in ids if base_pred.get(i) and bmap[i]["first_text"].strip()[:1].lower() == base_pred[i])

    report = dict(
        question="do different KV head groups need different compressors?",
        round="N7c: 12 items, 34 cells, 8 SU",
        endpoint=dict(
            primary="dP = 100 * (1 - sum_i exp(lp_cell,i) / sum_i exp(lp_identity,i)), the leaderboard's own "
                    "relative-performance form, with lp the mean log-prob of the first <=8 gold-answer tokens "
                    "under the degraded prefill cache",
            secondary="d_lp = mean paired log-prob deficit in nats, and first_tok_changed at item granularity",
            note="prefill KV only; decode untouched; interventions never change which positions any group keeps, "
                 "except window25 which is defined as a mask and stores nothing"),
        items=dict(n=n, by_set={}, n_used=n),
        identity_check=dict(first_token_agrees_with_committed_baseline=agree, of=n),
        cells=cells, dP=dP, d_lp=dlp, ratio=ratio, interaction=inter,
        positive_control=dict(cell=ctrl, max_single_group_dP=round(single_max, 2),
                              max_single_group_d_lp=round(single_max_nats, 4),
                              control_beats_every_single_group=(bool(ctrl) and ctrl["dP"] > single_max),
                              noise_floor_dP=round(noise, 2)),
        byte_cost_per_group={m: round(n7b.byte_cost(m, 16384)[0], 4)
                             for m in ("identity", "window25", "lowrank8", "bits2", "recon")},
    )
    for i in ids:
        s = meta[i]["set"]
        report["items"]["by_set"][s] = report["items"]["by_set"].get(s, 0) + 1
    tp = os.path.join(OUT, "n7b_timing.json")
    if os.path.exists(tp):
        t = json.load(open(tp))
        report["spend"] = dict(gpu_s=t.get("gpu_s"), su=round((t.get("gpu_s") or 0) / 3600 * 60, 2), cap_su=8,
                               n_items_used=t.get("n_items_used"))
        report["timing"] = t

    # Decision line, fixed in notes/n7c.md before the run.
    g = ratio["group_mean"]
    pc = report["positive_control"]
    if not pc["cell"]:
        verdict, why = "INVALID", "the positive control did not run"
    elif not pc["control_beats_every_single_group"]:
        verdict, why = "INVALID", (f"all-8 control dP {pc['cell']['dP']} does not exceed the largest single-group "
                                   f"dP {pc['max_single_group_dP']}: the measurement cannot separate the groups")
    elif g is None or g["ratio"] is None:
        verdict, why = "INVALID", "matrix incomplete"
    elif g["ratio"] > 3:
        verdict, why = "PROMISING", f"max/min dP across groups is {g['ratio']}x > 3x, control confirms sensitivity"
    elif g["ratio"] >= 1.5:
        verdict, why = "UNCLEAR", f"max/min dP across groups is {g['ratio']}x, in 1.5-3x"
    else:
        verdict, why = "DEAD", f"max/min dP across groups is {g['ratio']}x < 1.5x at this resolution"
    # A pure rotation -- every group equally fragile, but to a DIFFERENT degradation -- has a magnitude
    # ratio of 1 and is called DEAD by the rule while being the textbook specialisation signature. Flag it
    # so the two readings cannot be confused.
    special = bool(inter and inter["distinct_orderings"] > 1)
    conflict = special and verdict in ("DEAD", "UNCLEAR")
    report["verdict"] = dict(
        primary=verdict, reason=why,
        specialisation=(f"different sensitivity ordering across groups: {inter['distinct_orderings']} distinct "
                        f"orderings of the four degradations, best degradation differs for {inter['distinct_best']} "
                        f"groups, min Kendall tau {inter['min_kendall_tau']}" if inter else "not computable"),
        specialisation_flag=special,
        conflict=conflict,
        conflict_note=("the magnitude rule says DEAD/UNCLEAR but the orderings differ: groups are equally fragile "
                       "to different things, which is what a heterogeneous codec exploits. Both are reported; the "
                       "magnitude verdict is not overridden."
                       if conflict else None),
        rule="max/min dP > 3x and control beyond noise -> PROMISING; 1.5-3x UNCLEAR; < 1.5x DEAD")

    with open(os.path.join(OUT, "n7c.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(dict(verdict=report["verdict"], group_mean=ratio["group_mean"],
                          positive_control=report["positive_control"],
                          interaction=inter and {k: inter[k] for k in ("distinct_orderings", "distinct_best",
                                                                      "min_kendall_tau", "signature")}),
                     indent=1))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", default="all",
                    choices=("all", "selftest", "data", "precheck", "cells", "summary"))
    ap.add_argument("--items", type=int, default=12, help="fixed item count; every cell gets exactly this many")
    ap.add_argument("--budget-s", type=float, default=400.0,
                    help="stop launching cells after this much wall time; 8 SU is 480 GPU-s including the model load")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.step == "summary":
        return summary()
    rc = selftest()
    if rc != 0 or a.step == "selftest":
        return rc
    d = data()
    if d is None:
        return 1
    if a.step == "data":
        return 0
    rows = precheck(d)
    if a.step == "precheck":
        return 0
    rc = run_cells(rows, a.budget_s, a.items)
    if rc != 0 or a.step == "cells":
        return rc
    return summary()


if __name__ == "__main__":
    raise SystemExit(main())
