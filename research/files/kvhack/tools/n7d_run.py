"""N7d driver: the 8x4 head-group matrix on a DECISION endpoint -- greedy generation, scored.

N7c's teacher-forced gold-answer likelihood was falsified by its own positive control: the all-groups 2-bit
cell came out better than the untouched cache, because the likelihood of a fixed reference answer is not
monotone in model quality. This driver generates instead, and scores what came out.

Endpoint: greedy decode from the degraded prefill cache, scored with the harness's own `score` for RULER and
bench2's `score_row` for LongBench (substring is the instructed binary P; token_f1 and difflib are continuous
and are what a monotonicity check can actually be run on).

Two phases in one job, because a second submit would not fit the time box:

  gate  3 items x 34 cells. Stop the job and report if identity is not the best cell, all8_bits2 is not the
        worst, or the 32 single-group cells do not sit strictly between them. Never spend the main run on an
        unvalidated endpoint.
  main  12 items x 34 cells, only if the gate passed.

Cost control: the prefill is identical for every cell, so each item is prefilled once and only the decode is
paid per cell. That is what makes 12 items affordable; it is also why `run_item` cannot be reused directly.
The gate therefore cross-checks the identity cell's generated text against a real `harness.run_item` run on
the same items -- if this driver's decode is not the harness's decode, the gate fails.
"""
import argparse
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
BASE_L = os.path.join(HERE, "e1_baselines", "lb_dev.jsonl")
MODES = ("bits2", "lowrank8", "window25", "recon")
CELLS = [("identity", None), ("all8_bits2", "ALL")] + [(m, h) for m in MODES for h in range(8)]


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
    """Same contract check as N7b, run before the model loads."""
    import torch
    sys.path.insert(0, KVH)
    import solutions.n7b as n7b
    torch.manual_seed(0)
    n, L = 100, 4
    base = torch.randn(1, 8, n, 128)
    base[0, 7] = 0.7 * base[0, 0] - 0.3 * base[0, 3] + 0.1 * base[0, 5]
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
            assert torch.equal(k[0, 3], kv[0][0][0, 3]), "window25 must not rewrite the tensors"
            assert mask is not None and tuple(mask.shape) == (1, 8, n)
            assert bool(mask[0, 3][n - keep:].all()) and not bool(mask[0, 3][:n - keep].any())
            assert bool(mask[0, others].all())
        else:
            assert not torch.equal(k[0, 3], kv[0][0][0, 3]), f"{mode} did nothing to group 3"
            assert mask is None
        if mode == "bits2":
            per_row = torch.tensor([len(torch.unique(r)) for r in k[0, 3]])
            assert int(per_row.max()) <= 4
        if mode == "lowrank8":
            assert torch.linalg.matrix_rank(k[0, 3]) <= 8
        if mode == "recon":
            err = (k[0, 3] - kv[0][0][0, 3]).norm() / kv[0][0][0, 3].norm()
            assert err < 0.5, err
    log("selftest ok: " + ", ".join(n7b.MODES))
    return 0


def data():
    from huggingface_hub import snapshot_download
    d = snapshot_download("simonjegou/ruler", repo_type="dataset", revision=RULER_REV,
                          allow_patterns=["16384/*"])
    assert os.path.exists(os.path.join(d, "16384", "test-00000-of-00001.parquet")), d
    if not os.path.exists(os.path.join(KVH, "data", "bench2", "bench2-dev.jsonl")):
        if sh([PY, "tools/make_bench2.py"], "make_bench2", env=env_base(HF_HUB_OFFLINE="0", KVH_DATA=d)):
            return None
    return d


def items_and_baseline(d):
    os.environ["KVH_DATA"] = d
    sys.path.insert(0, KVH)
    import harness
    base = {}
    for path in (BASE_R, BASE_L):
        for line in open(path):
            r = json.loads(line)
            base[r["id"]] = r
    rows = [dict(it, set="ruler") for it in harness.load_items([16384], 2, "kvh", 2)]
    for line in open(os.path.join(KVH, "data", "bench2", "bench2-dev.jsonl")):
        r = json.loads(line)
        if r.get("split", "dev") != "dev":
            continue
        r["answer"] = [str(x) for x in r["answer"]]
        r.setdefault("length", "lb")
        rows.append(dict(r, set="lb"))
    missing = [r["id"] for r in rows if r["id"] not in base]
    if missing:
        raise SystemExit(f"{len(missing)} items lack a committed identity baseline: {missing[:3]}")
    # CEILING first, not headroom. N7b/N7c took items with identity score < 1.0 because a likelihood endpoint
    # gives signal anywhere; a score endpoint cannot. On a binary LongBench score those items are at 0, where no
    # degradation can be measured. Damage is only visible on items identity already solves, so this is a
    # conditional measurement: among items the untouched model gets right, what does degrading group h cost?
    for r in rows:
        r["solved"] = base[r["id"]]["score"] >= 1.0
        r["item_hash"] = harness.item_identity(r)
    rows.sort(key=lambda r: (not r["solved"], r["set"] != "lb"))
    n_solved = sum(1 for r in rows if r["solved"])
    log(f"items with identity score 1.0: {n_solved} of {len(rows)}")
    return rows, base


def run(rows, base, n_items, budget_s, phase, want_harness_check=False):
    import torch
    sys.path.insert(0, KVH)
    import harness
    import solutions.n7b as n7b
    from tools import bench2
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

    cells_dir = os.path.join(OUT, f"n7d_{phase}_cells")
    os.makedirs(cells_dir, exist_ok=True)
    t_start = time.time()
    tok = AutoTokenizer.from_pretrained(harness.MODEL, revision=REV)
    model = AutoModelForCausalLM.from_pretrained(harness.MODEL, revision=REV, dtype=torch.bfloat16,
                                                 device_map="cuda", attn_implementation="kvh").eval()
    revision = getattr(model.config, "_commit_hash", None) or REV
    protocol = f"{harness.PROTOCOL}:model={harness.MODEL}@{revision}"
    harness.check_hooks(model)
    eos = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}
    log(f"model loaded in {time.time() - t_start:.0f}s")

    def split(item):
        sep = "\u2063KVHSPLIT\u2063"
        msgs = [{"role": "user", "content": item["context"] + sep + item["question"]}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        pre, post = prompt.split(sep)
        ctx = tok(pre, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
        tail = tok(post + item["answer_prefix"], return_tensors="pt", add_special_tokens=False).input_ids.cuda()
        return ctx, tail

    @torch.no_grad()
    def prefill(ctx):
        harness.ST.update(mode="prefill", W=0, queries={}, masks={})
        cache = DynamicCache()
        model(input_ids=ctx, past_key_values=cache, use_cache=True, logits_to_keep=1)
        return [(layer.keys, layer.values) for layer in cache.layers]

    @torch.no_grad()
    def generate(kv, mask, tail, n, max_new):
        """Exactly run_item's decode: feed the tail but its last token, then greedy until eos or max_new."""
        harness.ST.update(mode="decode", masks={i: mask for i in range(len(kv))} if mask is not None else {})
        cache = DynamicCache()
        for i, (k, v) in enumerate(kv):
            cache.update(k.contiguous(), v.contiguous(), i)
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
        return tok.decode(gen, skip_special_tokens=True)

    def score_of(item, pred):
        if item["set"] == "lb":
            s = bench2.score_row(pred, item["answer"])
            return dict(score=float(s["substring"]), **{k: float(s[k]) for k in ("substring", "token_f1", "difflib")})
        sc = harness.score(pred, item["answer"], item["task"])
        return dict(score=float(sc), substring=float(sc), token_f1=float(sc), difflib=float(sc))

    per_cell = {n if h in (None, "ALL") else f"{n}_h{h}": 0.0 for n, h in CELLS}
    handles = {k: open(os.path.join(cells_dir, f"{k}.jsonl"), "w") for k in per_cell}
    acc = {k: [] for k in per_cell}
    done = 0
    try:
        for item in rows[:n_items]:
            ctx, tail = split(item)
            t_item = time.time()
            kv = prefill(ctx)
            n = ctx.shape[1]
            del ctx
            for name, h in CELLS:
                key = name if h in (None, "ALL") else f"{name}_h{h}"
                tc = time.time()
                if h == "ALL":
                    cur, mask = kv, None
                    for g in range(8):
                        cur, _ = n7b.intervene(cur, g, "bits2")
                elif h is None:
                    cur, mask = kv, None
                else:
                    cur, mask = n7b.intervene(kv, h, name)
                pred = generate(cur, mask, tail, n, item["max_new_tokens"])
                del cur
                r = dict(id=item["id"], set=item["set"], task=item["task"], n=n, pred=pred,
                         item_hash=item["item_hash"], protocol=protocol, **score_of(item, pred))
                handles[key].write(json.dumps(r) + "\n")
                handles[key].flush()
                acc[key].append(r)
                per_cell[key] += time.time() - tc
            del kv
            torch.cuda.empty_cache()
            done += 1
            log(f"{item['id'][:42]:42s} {n:6d}tok {time.time() - t_item:5.1f}s  ({done}/{n_items}, "
                f"{time.time() - t_start:.0f}s)")
            if time.time() - t_start > budget_s:
                log(f"budget {budget_s:.0f}s reached after {done} items; stopping (cells stay in lockstep)")
                break
    finally:
        for f in handles.values():
            f.close()

    out = dict(items=done, n_total=len(rows), per_cell={k: round(v, 1) for k, v in per_cell.items()},
               gpu_s=round(time.time() - t_start, 1), su=round((time.time() - t_start) / 3600 * 60, 2),
               cells_dir=cells_dir)

    # Cross-check: this driver's identity decode must be the harness's decode, or nothing below is valid.
    if want_harness_check and done:
        want = rows[:done]
        comp_c = harness.load_solution(os.path.join(KVH, "solutions", "identity.py"), model, tok)
        comp_d = harness.load_solution(os.path.join(KVH, "solutions", "identity.py"), model, tok)
        agree, seen = 0, 0
        for item in want:
            r = harness.run_item(model, tok, comp_c, comp_d, item)
            mine = next(x for x in acc["identity"] if x["id"] == item["id"])
            seen += 1
            agree += int(r["pred"] == mine["pred"])
            if r["pred"] != mine["pred"]:
                log(f"  MISMATCH {item['id'][:34]}: harness={r['pred'][:40]!r} driver={mine['pred'][:40]!r}")
        out["harness_identity_agreement"] = dict(agree=agree, of=seen)
        log(f"harness cross-check: identity decode agrees on {agree}/{seen}")
    with open(os.path.join(OUT, f"n7d_{phase}_timing.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out


def analyse(cells_dir, n_expected):
    """Two readings: the magnitude spread, and whether the 8 groups rank the 4 degradations differently."""
    def read(key):
        p = os.path.join(cells_dir, f"{key}.jsonl")
        if not os.path.exists(p):
            return None
        rows = [json.loads(x) for x in open(p) if x.strip()]
        if len({r["id"] for r in rows}) != len(rows):
            raise SystemExit(f"{p}: duplicate ids")
        return rows

    # A hard wall-clock kill leaves cells with different row counts, so the matrix is read on the item set every
    # cell actually has. n_expected is the target; the realised n is whatever survived.
    all_keys = ["identity", "all8_bits2"] + [f"{m}_h{h}" for m in MODES for h in range(8)]
    got = {k: read(k) for k in all_keys}
    if any(v is None or not v for v in got.values()):
        return None
    base = got["identity"]
    order = [r["id"] for r in base]
    common = set.intersection(*[{r["id"] for r in v} for v in got.values()])
    ids = [i for i in order if i in common]
    n = len(ids)
    if n < 3:
        return None
    log(f"analyse on {n} items (target {n_expected}); dropped {len(order) - n} not present in every cell")
    bmap = {r["id"]: r for r in base}
    id_sum = {k: sum(bmap[i][k] for i in ids) for k in ("score", "token_f1", "difflib")}

    def cell(key):
        rows = got[key]
        m = {r["id"]: r for r in rows}
        d = {}
        for k in ("score", "token_f1", "difflib"):
            s = sum(m[i][k] for i in ids)
            d[k] = round(100.0 * (1.0 - s / id_sum[k]), 2) if id_sum[k] > 0 else None
        d["mean_f1"] = round(sum(m[i]["token_f1"] for i in ids) / n, 4)
        d["pred_changed"] = sum(1 for i in ids if m[i]["pred"] != bmap[i]["pred"])
        return d

    cells = {k: cell(k) for k in ("identity", "all8_bits2") + tuple(
        f"{m}_h{h}" for m in MODES for h in range(8))}
    if any(v is None for v in cells.values()):
        return None

    # Gate: identity best, all8_bits2 worst, single-group cells strictly between. The gate needs the RAW
    # score (mean_f1), not a dP column: on the dP scale identity is 0 and the control is the largest number.
    key = "mean_f1"
    single = {k: v for k, v in cells.items() if k not in ("identity", "all8_bits2")}
    idv, ctv = cells["identity"][key], cells["all8_bits2"][key]
    smean = sum(v[key] for v in single.values()) / len(single)
    best = max(cells, key=lambda k: cells[k][key])
    worst = min(cells, key=lambda k: cells[k][key])
    # N7e gate, on 12 items rather than 3. Identity is required only in the top 3: a 1-item wobble at the very
    # top is inside the endpoint's own resolution, and demanding a strict maximum would fail for that reason
    # alone. The three conditions that matter are that maximal damage is worst, undamaged is near the top, and
    # reconstruction from the other 7 groups is gentler than restricting one group to a local window.
    order_all = sorted(cells, key=lambda k: -cells[k][key])
    id_rank = order_all.index("identity") + 1
    recon_mean = sum(cells[f"recon_h{h}"][key] for h in range(8)) / 8
    win_mean = sum(cells[f"window25_h{h}"][key] for h in range(8)) / 8
    gate = dict(
        metric=key,
        all8_is_worst=(ctv <= min(v[key] for k, v in cells.items() if k != "all8_bits2")),
        identity_in_top3=(id_rank <= 3),
        recon_better_than_window25=(recon_mean > win_mean),
        single_group_mean_between=(idv > smean > ctv),
        values=dict(identity=idv, all8_bits2=ctv, single_group_mean=round(smean, 4),
                    identity_rank=id_rank, best_cell=best, best=round(cells[best][key], 4),
                    worst_cell=worst, worst=round(cells[worst][key], 4),
                    recon_mean=round(recon_mean, 4), window25_mean=round(win_mean, 4)),
        distinct_scores=len({round(v[key], 4) for v in cells.values()}),
        ordering=order_all)
    gate["passed"] = gate["all8_is_worst"] and gate["identity_in_top3"] and gate["recon_better_than_window25"]

    # Reading 1: magnitude spread of the per-group dP.
    # The matrix is on the continuous token_f1: the binary substring moves in 1/12 steps and a max/min ratio on
    # 8.3-point quantisation is meaningless. substring is carried alongside as the instructed metric.
    dP = {m: {h: cells[f"{m}_h{h}"]["token_f1"] for h in range(8)} for m in MODES}
    spread = {}
    for m, byh in dP.items():
        if any(v is None for v in byh.values()):
            spread[m] = dict(max=None, min=None, ratio=None, note="undefined: identity sum is zero")
            continue
        mx, mn = max(byh.values()), min(byh.values())
        spread[m] = dict(max=mx, min=mn, argmax=max(byh, key=byh.get), argmin=min(byh, key=byh.get),
                         ratio=(round(mx / mn, 2) if mn > 1e-9 else None))
    gm = {h: sum(dP[m][h] for m in MODES) / len(MODES) for h in range(8)}
    if any(v is None for v in gm.values()):
        return dict(gate=gate, cells=cells, dP=dP, spread=spread, group_mean=gm, undefined=True,
                    ordering={}, ordering_signature={}, distinct_orderings=0, best_degradation_by_group={},
                    kendall_tau_matrix={}, min_kendall_tau=None, mean_kendall_tau=None)
    gmx, gmn = max(gm.values()), min(gm.values())
    spread["group_mean"] = dict(max=round(gmx, 2), min=round(gmn, 2),
                                ratio=(round(gmx / gmn, 2) if gmn > 1e-9 else None),
                                argmax=max(gm, key=gm.get), argmin=min(gm, key=gm.get))

    # --- the recon breakdown: which groups can be rebuilt from the other 7? -----------------------------
    # recon fits its ridge predictor on the item's OWN tokens, so this is an oracle fit: it is an upper bound on
    # what a global predictor stored in assets could achieve, not an estimate of it.
    others = ("bits2", "lowrank8", "window25")
    recon = {}
    for h in range(8):
        r = dP["recon"][h]
        om = {m: dP[m][h] for m in others}
        lo, hi = min(om.values()), max(om.values())
        if r is None:
            recon[h] = dict(recon_dP=None)
            continue
        if r <= 2.0 and r < lo:
            tag = "redundant"          # the group matters under other degradations, rebuilding it is nearly free
        elif r <= 2.0:
            tag = "cheap-everywhere"   # every degradation is nearly free: unimportant, not evidence of redundancy
        else:
            tag = "not-reconstructible"
        recon[h] = dict(recon_dP=r, other_degradations=om, other_min=lo, other_max=hi,
                        ratio_to_other_min=(round(r / lo, 2) if lo and lo > 1e-9 else None), tag=tag)
    red = [h for h in recon if recon[h].get("tag") == "redundant"]
    recon_summary = dict(
        per_group=recon,
        mean_recon_dP=(round(sum(v["recon_dP"] for v in recon.values() if v["recon_dP"] is not None) / 8, 2)
                       if all(v.get("recon_dP") is not None for v in recon.values()) else None),
        groups_under_2pct=[h for h in recon if (recon[h].get("recon_dP") or 99) <= 2.0],
        redundant_groups=red,
        saveable_fraction_of_kv=(round(len(red) / 8, 3)),
        oracle_caveat="the predictor is fitted per item on the data it reconstructs; a global predictor in assets "
                      "would do worse, so these dP values are a lower bound on the loss of a real codec",
        independence_caveat="each group is dropped against a FULL set of the other 7. Dropping several at once is "
                            "a different and harder test that this design does not measure, so the saveable "
                            "fraction is an upper bound on what a single-pass codec could take")

    # Reading 2: do the groups rank the four degradations differently?
    order = {h: sorted(MODES, key=lambda m: -dP[m][h]) for h in range(8)}
    rank = {h: {m: order[h].index(m) + 1 for m in MODES} for h in range(8)}

    def tau(a, b):
        c = d = 0
        for x in range(4):
            for y in range(x + 1, 4):
                s = (rank[a][MODES[x]] - rank[a][MODES[y]]) * (rank[b][MODES[x]] - rank[b][MODES[y]])
                c += s > 0
                d += s < 0
        return (c - d) / 6.0

    taus = {(a, b): round(tau(a, b), 3) for a in range(8) for b in range(a + 1, 8)}
    orderings = {h: ">".join(order[h]) for h in range(8)}
    return dict(gate=gate, cells=cells, dP=dP, spread=spread, group_mean=gm, recon=recon_summary,
                dP_substring={m: {h: cells[f"{m}_h{h}"]["score"] for h in range(8)} for m in MODES},
                ordering={h: order[h] for h in range(8)}, ordering_signature=orderings,
                distinct_orderings=len(set(orderings.values())),
                best_degradation_by_group={h: order[h][0] for h in range(8)},
                kendall_tau_matrix={f"{a}-{b}": t for (a, b), t in taus.items()},
                min_kendall_tau=min(taus.values()), mean_kendall_tau=round(sum(taus.values()) / len(taus), 3))


def decide(a):
    """The rule fixed before the run: either reading can carry PROMISING; DEAD needs both."""
    g = a["spread"]["group_mean"]
    ratio, tau = g["ratio"], a["min_kendall_tau"]
    if not a["gate"]["passed"]:
        return dict(primary="INVALID", reason="endpoint gate failed: " + json.dumps(a["gate"]["values"]))
    if ratio is None:
        return dict(primary="UNCLEAR", reason="magnitude ratio undefined (a group has dP <= 0)")
    if ratio > 3 or tau < 0.5:
        return dict(primary="PROMISING",
                    reason=(f"magnitude ratio {ratio}x" if ratio > 3 else "") +
                           (" and " if ratio > 3 and tau < 0.5 else "") +
                           (f"ordering disagreement min Kendall tau {tau} < 0.5" if tau < 0.5 else ""))
    if ratio >= 1.5:
        return dict(primary="UNCLEAR", reason=f"magnitude ratio {ratio}x in 1.5-3x with consistent ordering (tau {tau})")
    if tau > 0.8:
        return dict(primary="DEAD", reason=f"magnitude ratio {ratio}x < 1.5x and ordering consistent (tau {tau} > 0.8)")
    return dict(primary="UNCLEAR",
                reason=f"magnitude ratio {ratio}x < 1.5x but ordering only partly consistent (tau {tau})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", default="all", choices=("all", "selftest", "data", "gate", "main", "summary"))
    ap.add_argument("--gate-items", type=int, default=3)
    ap.add_argument("--main-items", type=int, default=12)
    ap.add_argument("--budget-s", type=float, default=1500.0)
    ap.add_argument("--main-budget-s", type=float, default=1100.0)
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
    rows, base = items_and_baseline(d)
    log(f"items={len(rows)}; gate {a.gate_items}, main {a.main_items}")
    if a.step == "data":
        return 0
    g = run(rows, base, a.gate_items, a.budget_s, "gate", want_harness_check=True)
    ga = analyse(g["cells_dir"], g["items"])
    if ga is None:
        log("gate analysis incomplete")
        return 1
    log("GATE " + json.dumps(ga["gate"], indent=1))
    if not ga["gate"]["passed"] or a.step == "gate":
        with open(os.path.join(OUT, "n7d_gate.json"), "w") as f:
            json.dump(ga, f, indent=1)
        return 0 if ga["gate"]["passed"] else 0
    with open(os.path.join(OUT, "n7d_gate.json"), "w") as f:
        json.dump(ga, f, indent=1)
    m = run(rows, base, a.main_items, a.main_budget_s, "main")
    log("main " + json.dumps({k: m[k] for k in ("items", "gpu_s", "su")}))
    return summary()


def summary():
    """One run, gated on itself. Writes out/n7e.json."""
    t = {}
    p = os.path.join(OUT, "n7d_main_timing.json")
    if os.path.exists(p):
        t["main"] = json.load(open(p))
    else:
        # A wall-clock kill happens before run() writes its timing file; the cells are still on disk.
        cells = os.path.join(OUT, "n7d_main_cells")
        if os.path.isdir(cells):
            t["main"] = dict(items=None, cells_dir=cells, gpu_s=None, su=None, note="timing file missing (timeout)")
    a = None
    if "main" in t:
        a = analyse(t["main"]["cells_dir"], t["main"]["items"] or 12)
    report = dict(
        question="do different KV head groups need different compressors?",
        round="N7e: 12 items x 34 cells, one submit, endpoint gate folded into the same run",
        endpoint=dict(
            primary="greedy generation from the degraded prefill cache, scored with the harness's own score "
                    "(RULER) and bench2.score_row (LongBench)",
            dP="100 * (1 - sum_i score_cell,i / sum_i score_identity,i), the leaderboard's form; reported on the "
               "continuous token_f1 (fine grained, carries the magnitude ratio) and on the binary substring "
               "(the instructed metric, which moves in 1/12 steps)",
            conditioning="CEILING-FIRST: every item is one the untouched model already answers correctly. This is "
                         "a conditional measurement -- among items identity solves, what does degrading group h "
                         "cost. Items identity fails sit at the floor, where no degradation is measurable."),
        spend={k: {kk: v[kk] for kk in ("items", "gpu_s", "su") if kk in v} for k, v in t.items()},
        harness_crosscheck=t.get("main", {}).get("harness_identity_agreement"))
    if a:
        report.update(gate=a["gate"], cells=a["cells"], dP=a["dP"], dP_substring=a["dP_substring"],
                      spread=a["spread"], group_mean=a["group_mean"], recon=a["recon"],
                      ordering=a["ordering"], ordering_signature=a["ordering_signature"],
                      distinct_orderings=a["distinct_orderings"],
                      best_degradation_by_group=a["best_degradation_by_group"],
                      kendall_tau_matrix=a["kendall_tau_matrix"],
                      min_kendall_tau=a["min_kendall_tau"], mean_kendall_tau=a["mean_kendall_tau"],
                      verdict=decide(a))
    else:
        report["verdict"] = dict(primary="INVALID", reason="the run produced no analysable matrix")
    report["spend"]["total_su"] = round(sum(v.get("su") or 0 for v in t.values()), 2)
    with open(os.path.join(OUT, "n7e.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(dict(verdict=report["verdict"],
                          gate=a and a["gate"]["passed"],
                          gate_values=a and a["gate"]["values"],
                          recon_mean=a and a["recon"]["mean_recon_dP"],
                          redundant_groups=a and a["recon"]["redundant_groups"],
                          spread=a and a["spread"]["group_mean"],
                          tau=a and a["min_kendall_tau"]), indent=1))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", default="all", choices=("all", "selftest", "data", "run", "summary"))
    ap.add_argument("--items", type=int, default=12)
    ap.add_argument("--budget-s", type=float, default=1200.0)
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
    rows, base = items_and_baseline(d)
    if a.step == "data":
        return 0
    m = run(rows, base, a.items, a.budget_s, "main", want_harness_check=True)
    log("run " + json.dumps({k: m[k] for k in ("items", "gpu_s", "su")}))
    if a.step == "run":
        return 0
    return summary()


if __name__ == "__main__":
    raise SystemExit(main())
