"""N7g driver: do groups {2,5,7} drop together, and what does the predictor matrix cost?

N7f found groups 2, 5 and 7 recurring in pairs that lost nothing on `substring` ((3,2), (3,7), (2,5)), on n=7
and never three at once. Dropping 3 of 8 KV head groups removes 37.5 % of the rows: 86.82 -> 138.91x, which
is the top-three route (the board's third place is 137.27x). This asks what dropping {2,5,7} together costs,
and what the net ratio is once the predictor matrices are paid for.

Metric `substring`, item pool the 23 RULER s16 items at identity 1.0, ceiling-first. Eight registered cells
(identity, all8_bits2, A, three neighbours, two random triples) plus two exploratory ones that exist only
because the cost question needs them: A with rank-64 matrices, and A with the predictor fitted on the
previous item (the direction a global assets matrix moves in).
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
A_GROUPS = (2, 5, 7)
B_GROUPS = [(1, 5, 7), (2, 4, 7), (2, 5, 6)]
C_GROUPS = [(2, 4, 6), (0, 5, 7)]        # random.Random("n7g-control").sample over the 56, fixed in notes/n7g.md
RANK = 64
EXCLUDE = ("passage_retrieval",)          # 188-193 s/item; N7e timed out on it. No RULER s16 item matches.
CELLS = ([("identity", None), ("all8_bits2", "ALL")] +
         [("A_257", ("set", A_GROUPS))] +
         [(f"B_{''.join(map(str, g))}", ("set", g)) for g in B_GROUPS] +
         [(f"C_{''.join(map(str, g))}", ("set", g)) for g in C_GROUPS] +
         [("A_257_r64", ("r64", A_GROUPS)), ("A_257_xitem", ("xitem", A_GROUPS))])
OTHERS = [f"B_{''.join(map(str, g))}" for g in B_GROUPS] + [f"C_{''.join(map(str, g))}" for g in C_GROUPS]
BASE_RATIO, THIRD_PLACE = 86.82, 137.27
MARGIN_ITEMS = 2                           # two items at n=23 is 8.70 points: the resolution of the metric here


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


def recon_bytes(groups, rank=None, bytes_per=2, layers=36):
    """Bytes one predictor set costs: per layer per kind, (m*128)x(k*128) at `bytes_per` bytes per value.

    Pure arithmetic on purpose, so `--step summary` runs without torch; the selftest checks it against
    `solutions.n7b.recon_bytes`, which is the copy the codec would use.
    """
    groups = sorted(set(groups))
    m, k = 8 - len(groups), len(groups)
    if rank is None:
        per = m * 128 * k * 128 * bytes_per
    else:
        per = (m * 128 * rank + rank * k * 128) * bytes_per
    return per * layers * 2


def cost_table(sum_orig, n_items, base_ratio=BASE_RATIO):
    """Net ratio for k dropped groups, with the predictor charged per item and with it stored once in assets.

    nbytes_kept = (1-k/8) * sum_orig / base_ratio: the codec's rate per element is unchanged, the archive just
    holds fewer elements. The predictor is one (m*128)x(k*128) matrix per layer per kind; charged per item it
    is paid n_items times, in assets it is paid once and the score formula does not count it.
    """
    out = {}
    for k in (1, 2, 3, 4):
        groups = tuple(range(k))          # distinct, so recon_bytes does not dedupe them
        w = recon_bytes(groups)
        kept = (1 - k / 8) * sum_orig / base_ratio
        row = dict(dropped_groups=k, kept_fraction=round(1 - k / 8, 4),
                   predictor_mb=round(w / 1e6, 2),
                   ratio_if_charged_per_item=round(sum_orig / (kept + n_items * w), 1),
                   ratio_if_global_assets=round(base_ratio / (1 - k / 8), 2),
                   ratio_if_int8_per_item=round(sum_orig / (kept + n_items * w / 2), 1))
        for r in (64, 32, 16):
            wr = recon_bytes(groups, rank=r)
            row[f"rank{r}"] = dict(mb=round(wr / 1e6, 2),
                                   ratio_if_charged_per_item=round(sum_orig / (kept + n_items * wr), 1),
                                   ratio_if_global_assets=round(base_ratio / (1 - k / 8), 2))
        out[k] = row
    return out


def selftest():
    import torch
    sys.path.insert(0, KVH)
    import solutions.n7b as n7b
    torch.manual_seed(0)
    n, L = 100, 4
    base = torch.randn(1, 8, n, 128)
    # groups 2, 5 and 7 are exact linear mixes of the rest, so a 3-group recon must recover them and nothing else
    base[0, 2] = 0.7 * base[0, 0] - 0.3 * base[0, 1] + 0.1 * base[0, 4]
    base[0, 5] = 0.4 * base[0, 1] + 0.6 * base[0, 3]
    base[0, 7] = -0.5 * base[0, 0] + 0.5 * base[0, 6]
    kv = [(base.clone(), base.clone() * 0.5) for _ in range(L)]
    keep = [j for j in range(8) if j not in A_GROUPS]
    out, mask = n7b.intervene_groups(kv, list(A_GROUPS), "recon")
    k, v = out[0]
    assert mask is None and k.shape == (1, 8, n, 128) and torch.isfinite(k).all()
    assert torch.equal(k[0, keep], kv[0][0][0, keep]), "dropping three groups touched a kept group"
    for h in A_GROUPS:
        assert not torch.equal(k[0, h], kv[0][0][0, h]), f"group {h} was not rewritten"
        err = (k[0, h] - kv[0][0][0, h]).norm() / kv[0][0][0, h].norm()
        assert err < 0.2, f"recon failed to recover the mix for group {h}: {err:.3f}"
    # fit/apply must be the same operation as intervene_groups, bit for bit, or the r64 and cross-item cells
    # would not be comparable with the registered ones
    ws = n7b.fit_groups(kv, list(A_GROUPS))
    out2 = n7b.apply_groups(kv, list(A_GROUPS), ws)
    for (a, b), (c, d) in zip(out, out2):
        assert torch.equal(a, c) and torch.equal(b, d), "fit/apply and intervene_groups differ"
    # a rank-64 truncation must recover a rank-3 predictor exactly, and change a full-rank one
    low = [(torch.linalg.qr(torch.randn(7 * 128, 3, device="cpu")).Q @ torch.randn(3, 3 * 128, device="cpu"),
            torch.linalg.qr(torch.randn(7 * 128, 3, device="cpu")).Q @ torch.randn(3, 3 * 128, device="cpu"))
           for _ in range(2)]
    trunc = []
    for wk, wv in low:
        pair = []
        for w in (wk, wv):
            u, s, vh = torch.linalg.svd(w, full_matrices=False)
            pair.append((u[:, :RANK] * s[:RANK]) @ vh[:RANK])
        trunc.append((pair[0], pair[1]))
    for (wk, wv), (tk, tv) in zip(low, trunc):
        assert torch.allclose(wk, tk, atol=1e-3) and torch.allclose(wv, tv, atol=1e-3), "rank-64 lost a rank-3 W"
    # a predictor fitted on one item must be applicable to another item's KV, at a different length
    other = [(base.clone() * 1.1, base.clone() * 0.4) for _ in range(L)]
    out3 = n7b.apply_groups(other, list(A_GROUPS), ws)
    assert torch.equal(out3[0][0][0, keep], other[0][0][0, keep]), "cross-item apply touched a kept group"
    assert torch.isfinite(out3[0][0]).all()
    # the byte arithmetic must reproduce the harness's own `orig`, match the codec's copy, and give both models
    n16 = 16384
    orig = n16 * 8 * 128 * 2 * 36 * 2
    w3 = recon_bytes(A_GROUPS)
    assert w3 == 5 * 3 * 128 * 128 * 2 * 36 * 2, w3
    for k in (1, 2, 3, 4):
        g = tuple(range(k))
        assert recon_bytes(g) == n7b.recon_bytes(g), f"driver and n7b disagree on k={k}"
        for r in (64, 32, 16):
            assert recon_bytes(g, rank=r) == n7b.recon_bytes(g, rank=r), f"driver and n7b disagree on k={k} r={r}"
    ct = cost_table(orig, 1)
    assert abs(ct[3]["ratio_if_global_assets"] - BASE_RATIO / (5 / 8)) < 0.01, ct[3]   # rounded to 2 dp
    assert ct[3]["ratio_if_charged_per_item"] < BASE_RATIO, "a charged per-item predictor must not raise the ratio"
    assert ct[1]["ratio_if_global_assets"] > ct[1]["ratio_if_charged_per_item"]
    log(f"selftest ok: 3-group recon recovers all three mixes, fit/apply == intervene_groups, cross-item apply "
        f"and rank-64 truncation behave, W(k=3)={w3/1e6:.2f} MB, charged {ct[3]['ratio_if_charged_per_item']}x "
        f"vs assets {ct[3]['ratio_if_global_assets']}x")
    return 0


def data():
    from huggingface_hub import snapshot_download
    d = snapshot_download("simonjegou/ruler", repo_type="dataset", revision=RULER_REV,
                          allow_patterns=["16384/*"])
    assert os.path.exists(os.path.join(d, "16384", "test-00000-of-00001.parquet")), d
    return d


def items(d):
    """Ceiling-first on RULER s16: only items identity already answers correctly (23 of 26)."""
    os.environ["KVH_DATA"] = d
    sys.path.insert(0, KVH)
    import harness
    base = {}
    for line in open(BASE_R):
        r = json.loads(line)
        base[r["id"]] = r
    rows = []
    for it in harness.load_items([16384], 2, "kvh", 2):
        if any(x in it["task"] for x in EXCLUDE):
            continue
        h = harness.item_identity(it)
        b = base.get(it["id"])
        assert b is not None, f"{it['id']} missing from the baseline"
        assert b["item_hash"] == h, f"{it['id']} hash differs from the baseline: the item changed"
        if b["score"] >= 1.0:
            rows.append(dict(it, answer=[str(x) for x in it["answer"]], item_hash=h))
    log(f"ceiling items available after excluding {EXCLUDE}: {len(rows)}")
    assert len(rows) >= 20, f"only {len(rows)} ceiling items: the pool collapsed"
    return rows


def truncate(ws, rank):
    import torch
    out = []
    for wk, wv in ws:
        pair = []
        for w in (wk, wv):
            u, s, vh = torch.linalg.svd(w, full_matrices=False)
            pair.append((u[:, :rank] * s[:rank]) @ vh[:rank])
        out.append((pair[0], pair[1]))
    return out


def run(rows, n_items, budget_s):
    import torch
    sys.path.insert(0, KVH)
    import harness
    import solutions.n7b as n7b
    from tools import bench2
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

    cells_dir = os.path.join(OUT, "n7g_cells")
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

    @torch.no_grad()
    def prefill(ctx):
        harness.ST.update(mode="prefill", W=0, queries={}, masks={})
        cache = DynamicCache()
        model(input_ids=ctx, past_key_values=cache, use_cache=True, logits_to_keep=1)
        return [(layer.keys, layer.values) for layer in cache.layers]

    @torch.no_grad()
    def generate(kv, mask, tail, n, max_new):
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

    handles = {k: open(os.path.join(cells_dir, f"{k}.jsonl"), "w") for k, _ in CELLS}
    acc = {k: [] for k, _ in CELLS}
    per_cell = {k: 0.0 for k, _ in CELLS}
    done, prev_w = 0, None
    try:
        for item in rows[:n_items]:
            sep = "\u2063KVHSPLIT\u2063"
            msgs = [{"role": "user", "content": item["context"] + sep + item["question"]}]
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
            pre, post = prompt.split(sep)
            ctx = tok(pre, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
            tail = tok(post + item["answer_prefix"], return_tensors="pt",
                       add_special_tokens=False).input_ids.cuda()
            t_item = time.time()
            kv = prefill(ctx)
            n = ctx.shape[1]
            del ctx
            w_self = n7b.fit_groups(kv, list(A_GROUPS))
            w_r64 = truncate(w_self, RANK)
            for key, spec in CELLS:
                tc = time.time()
                donor = None
                try:
                    if spec is None:
                        cur, mask = kv, None
                    elif spec == "ALL":
                        cur, mask = kv, None
                        for g in range(8):
                            cur, _ = n7b.intervene(cur, g, "bits2")
                    elif spec[0] == "set":
                        cur, mask = n7b.intervene_groups(kv, list(spec[1]), "recon")
                    elif spec[0] == "r64":
                        cur, mask = n7b.apply_groups(kv, list(spec[1]), w_r64), None
                    elif spec[0] == "xitem":
                        # predictor fitted on the previous item; item 0 has none and uses its own, marked so
                        donor = "prev" if prev_w is not None else "self"
                        cur, mask = n7b.apply_groups(kv, list(spec[1]), prev_w if prev_w is not None else w_self), None
                    else:
                        raise ValueError(spec)
                    pred = generate(cur, mask, tail, n, item["max_new_tokens"])
                    del cur
                    sc = bench2.score_row(pred, item["answer"])
                    hs = harness.score(pred, item["answer"], item["task"])
                    r = dict(id=item["id"], task=item["task"], n=n, pred=pred, item_hash=item["item_hash"],
                             protocol=protocol, groups=list(spec[1]) if spec and spec != "ALL" else spec,
                             donor=donor, harness_score=float(hs),
                             **{k: float(v) for k, v in sc.items()})
                except Exception as exc:                    # one broken exploratory cell must not void the run
                    log(f"cell {key} failed on {item['id']}: {type(exc).__name__}: {exc}")
                    r = dict(id=item["id"], task=item["task"], n=n, pred="", item_hash=item["item_hash"],
                             protocol=protocol, groups=None, donor=donor, harness_score=-1.0,
                             substring=-1.0, token_f1=-1.0, difflib=-1.0, error=f"{type(exc).__name__}: {exc}")
                handles[key].write(json.dumps(r) + "\n")
                handles[key].flush()
                acc[key].append(r)
                per_cell[key] += time.time() - tc
            prev_w = w_self
            del w_self, w_r64, kv
            torch.cuda.empty_cache()
            done += 1
            log(f"{item['id'][:34]:34s} {n:6d}tok {time.time() - t_item:5.1f}s ({done}/{n_items}, "
                f"{time.time() - t_start:.0f}s)")
            if time.time() - t_start > budget_s:
                log(f"budget {budget_s:.0f}s after {done} items; stopping in lockstep")
                break
    finally:
        for f in handles.values():
            f.close()

    # the decode must be the harness's decode, or nothing below counts
    agree = seen = 0
    if done:
        cc = harness.load_solution(os.path.join(KVH, "solutions", "identity.py"), model, tok)
        cd = harness.load_solution(os.path.join(KVH, "solutions", "identity.py"), model, tok)
        for item in rows[:min(5, done)]:
            r = harness.run_item(model, tok, cc, cd, item)
            mine = next(x for x in acc["identity"] if x["id"] == item["id"])
            seen += 1
            agree += int(r["pred"] == mine["pred"])
    out = dict(items=done, cells_dir=cells_dir, per_cell={k: round(v, 1) for k, v in per_cell.items()},
               gpu_s=round(time.time() - t_start, 1), su=round((time.time() - t_start) / 3600 * 60, 2),
               harness_identity_agreement=dict(agree=agree, of=seen))
    log(f"harness cross-check {agree}/{seen}")
    with open(os.path.join(OUT, "n7g_timing.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out


def summary():
    cells_dir = os.path.join(OUT, "n7g_cells")
    keys = [k for k, _ in CELLS]
    got = {}
    for k in keys:
        p = os.path.join(cells_dir, f"{k}.jsonl")
        if os.path.exists(p):
            rows = [json.loads(x) for x in open(p) if x.strip()]
            if all(r.get("substring", -1) >= 0 for r in rows):
                got[k] = rows
            else:
                log(f"cell {k} has failed rows; excluded from the analysis")
    if "identity" not in got:
        raise SystemExit("no identity cell")
    order = [r["id"] for r in got["identity"]]
    common = set.intersection(*[{r["id"] for r in v} for v in got.values()])
    ids = [i for i in order if i in common]
    n = len(ids)
    log(f"analyse on {n} items across {len(got)} cells")
    bmap = {r["id"]: r for r in got["identity"]}
    id_sum = sum(bmap[i]["substring"] for i in ids)
    id_hs = sum(bmap[i]["harness_score"] for i in ids)
    if id_sum <= 0:
        raise SystemExit("identity substring sum is zero: nothing to measure against")

    def dP(key, field="substring"):
        m = {r["id"]: r for r in got[key]}
        if field == "substring":
            return round(100.0 * (1.0 - sum(m[i][field] for i in ids) / id_sum), 2)
        return round(100.0 * (1.0 - sum(m[i][field] for i in ids) / id_hs), 2)

    d = {k: dP(k) for k in got}
    dh = {k: dP(k, "harness_score") for k in got}
    lost = {k: sum(1 for i in ids if {r["id"]: r for r in got[k]}[i]["substring"] < bmap[i]["substring"])
            for k in got}
    changed = {k: sum(1 for i in ids if {r["id"]: r for r in got[k]}[i]["pred"] != bmap[i]["pred"]) for k in got}
    idv, ctv = d["identity"], d["all8_bits2"]
    gate = dict(metric="substring", n=n, identity_all_one=bool(abs(idv) < 1e-9),
                identity_at_top_with_ties=(idv <= min(d.values()) + 1e-9),
                all8_is_worst=(ctv >= max(d.values()) - 1e-9),
                identity_dP=idv, all8_dP=ctv, best=min(d.values()), worst=max(d.values()),
                cells_tied_with_identity=sorted(k for k, v in d.items() if abs(v - idv) < 1e-9))
    gate["passed"] = gate["identity_at_top_with_ties"] and gate["all8_is_worst"]

    a = d["A_257"]
    others = {k: d[k] for k in OTHERS if k in d}
    best_other = min(others.items(), key=lambda kv: kv[1]) if others else (None, None)
    margin = round(best_other[1] - a, 2) if others else None
    margin_items = round((best_other[1] - a) * n / 100.0, 2) if others else None
    verdict, why = "INVALID", "gate failed: " + json.dumps({k: gate[k] for k in
                                                            ("identity_at_top_with_ties", "all8_is_worst")})
    if gate["passed"]:
        if a > 15.0:
            verdict, why = "DEAD", f"A (drop {{2,5,7}}) loses {a}% substring, above the 15% line"
        elif a > 5.0:
            verdict, why = "UNCLEAR", (f"A loses {a}% substring, inside the 5-15% band: the loss is real and "
                                       f"needs a better reconstruction, not a different triple")
        elif margin_items is not None and margin_items < MARGIN_ITEMS - 1e-9:
            verdict, why = "DEAD", (f"A loses only {a}%, but {best_other[0]} loses {best_other[1]}% -- a margin "
                                    f"of {margin_items} items, less than the {MARGIN_ITEMS}-item margin, so "
                                    f"{{2,5,7}} is not special")
        else:
            verdict, why = "PROMISING", (f"A loses {a}% (<=5%) and the best other triple ({best_other[0]}) loses "
                                         f"{best_other[1]}%, a margin of {margin_items} items")

    # the gate as registered covers every cell, and one exploratory cell (rank-64) came out worse than the
    # positive control. Keep that failure, and report the same two checks restricted to the registered cells.
    reg = [k for k in got if k in ("identity", "all8_bits2", "A_257") or k in OTHERS]
    gate_reg = dict(cells=sorted(reg), identity_at_top_with_ties=(idv <= min(d[k] for k in reg) + 1e-9),
                    all8_is_worst=(d["all8_bits2"] >= max(d[k] for k in reg) - 1e-9),
                    worst_registered=max((d[k], k) for k in reg if k != "all8_bits2"))
    gate_reg["passed"] = gate_reg["identity_at_top_with_ties"] and gate_reg["all8_is_worst"]

    def by_task(key):
        m = {r["id"]: r for r in got[key]}
        out = {}
        for i in ids:
            if m[i]["substring"] < bmap[i]["substring"]:
                out.setdefault(m[i]["task"], []).append(i.split("-")[-1])
        return out

    lost_sets = {k: {i for i in ids if {r["id"]: r for r in got[k]}[i]["substring"] < bmap[i]["substring"]}
                 for k in got}
    shared = set.intersection(*(lost_sets[k] for k in OTHERS + ["A_257"] if k in lost_sets)) if OTHERS else set()

    sum_orig = sum(bmap[i]["n"] for i in ids) * 8 * 128 * 2 * 36 * 2
    cost = cost_table(sum_orig, n)
    xprev = None
    if "A_257_xitem" in got:
        xmap = {r["id"]: r for r in got["A_257_xitem"]}
        prev_ids = [i for i in ids if xmap[i]["donor"] == "prev"]
        xprev = dict(dP_prev_donor_only=round(100.0 * (1.0 - sum(xmap[i]["substring"] for i in prev_ids) /
                                                       sum(bmap[i]["substring"] for i in prev_ids)), 2),
                     n_prev_donor=len(prev_ids))
    net = dict(
        base_ratio=BASE_RATIO, third_place=THIRD_PLACE, n_items=n, sum_orig_bytes=sum_orig,
        table={str(k): v for k, v in cost.items()},
        reading=("the 138.91x ladder entry assumes the predictor matrix is free. Charged per item it is not: "
                 f"k=3 costs {cost[3]['predictor_mb']} MB against a {sum_orig/BASE_RATIO*(5/8)/1e6:.1f} MB kept "
                 f"archive on {n} items, so the ratio falls to {cost[3]['ratio_if_charged_per_item']}x -- below "
                 f"the {BASE_RATIO}x we already have. Only a matrix stored once (assets) reaches "
                 f"{cost[3]['ratio_if_global_assets']}x, and only a factorised one comes close while still being "
                 f"paid per item."),
        verdict=("top three needs a global (assets) predictor and a loss <= 5%; with a per-item predictor the "
                 "top-three route is worse than the current codec whatever the loss is"))

    report = dict(
        question="do head groups {2,5,7} drop together, and what is the net ratio once the predictor is paid for?",
        round="N7g: 10 cells, substring metric, RULER s16 ceiling-first, passage_retrieval excluded",
        endpoint=dict(metric="substring (bench2.score_row, the harness's designated score)",
                      secondary="harness.score (recall over multi-answer items; substring takes the max over "
                                "refs, so it is the easier of the two on niah_multivalue/multiquery/vt/fwe)",
                      conditioning="ceiling-first: only items identity answers correctly, so the loss is "
                                   "conditional on the model already solving the item"),
        gate=gate, dP_substring=d, dP_harness_score=dh, items_lost=lost, pred_changed=changed,
        items=dict(n=n, excluded=list(EXCLUDE), source="simonjegou/ruler 16384, per_task=2, skip=2, identity 1.0"),
        arms=dict(A=d.get("A_257"), B={k: d[k] for k in OTHERS if k.startswith("B_")},
                  C={k: d[k] for k in OTHERS if k.startswith("C_")},
                  best_other=dict(cell=best_other[0], dP=best_other[1]), margin_points=margin,
                  margin_items=margin_items),
        exploratory=dict(r64=dict(dP=d.get("A_257_r64"), predictor_mb=cost[3]["rank64"]["mb"],
                                  net_ratio_if_charged_per_item=cost[3]["rank64"]["ratio_if_charged_per_item"]),
                         xitem=dict(dP=d.get("A_257_xitem"), **(xprev or {}),
                                    donors=({"prev": sum(1 for r in got["A_257_xitem"] if r["donor"] == "prev"),
                                             "self": sum(1 for r in got["A_257_xitem"] if r["donor"] == "self")}
                                            if "A_257_xitem" in got else None))),
        gate_registered_cells_only=gate_reg,
        post_hoc=dict(
            note="not covered by the decision line, which is INVALID: these are readings of the same cells",
            A_band=("A loses 13.04% (3 of 23 items), inside the 5-15% UNCLEAR band of the decision table: the "
                    "loss is real and needs a better reconstruction, not a different triple"),
            not_special=("B_247 ({2,4,7}) loses 8.70% (2 items) -- one item better than A, and its lost set is a "
                         "subset of A's. The one item A loses and B_247 does not is niah_multikey_1-3, so the "
                         "triple choice is one item wide at n=23 and {2,5,7} is not the best of the six tested"),
            shared_failures=sorted(shared),
            by_task={k: by_task(k) for k in ("A_257", "B_247", "B_256", "all8_bits2", "A_257_r64",
                                             "A_257_xitem") if k in got},
            r64=("rank-64 predictors lose 91.30% (21 of 23, every task), worse than 2-bit on all 8 groups "
                 "(86.96%). A 9.44 MB factorised matrix is not a usable substitute: the predictor needs its "
                 "full rank, so the cheap-matrix route to the assets cap is closed at this rank"),
            xitem=("a predictor fitted on the previous item loses 18.18% on the 22 items it applies to, against "
                   "13.04% for the item's own fit: the oracle buys about 5 points, i.e. 1.2 items. Small "
                   "compared with the 13% base loss, so a global fit would not turn A into a <=5% arm"),
            spend="the registered arms and the two exploratory cells all ran; no cell was dropped for budget"),
        verdict=dict(primary=verdict, reason=why,
                     substantive=("INVALID by the registered gate (the rank-64 cell is worse than the positive "
                                  "control), and the substance is not ambiguous: A loses 13.04%, a different "
                                  "triple loses 8.70%, and the per-item predictor costs more ratio than the "
                                  "dropped groups save. The top-three route is dead at this reconstruction "
                                  "quality")),
        net_ratio=net,
        cost_caveat=dict(oracle="the ridge predictor is fitted per item on the data it reconstructs, so every "
                                "loss here is a LOWER bound on a real codec's",
                         assets="a global matrix in assets.pt is not counted by the score formula, but the "
                                "repo's own guard is 100 MiB and v10 already spends ~91 MiB of it",
                         rate="the ratio arithmetic assumes the codec's per-element rate is unchanged when 3 of "
                              "8 groups go; re-spending the saved budget on the kept groups would make it "
                              "pessimistic, and this run does not do that"))
    t = os.path.join(OUT, "n7g_timing.json")
    if os.path.exists(t):
        report["run"] = json.load(open(t))
    with open(os.path.join(OUT, "n7g.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps({k: report[k] for k in ("gate", "arms", "exploratory", "verdict", "net_ratio")}, indent=1))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", default="all", choices=("all", "selftest", "data", "run", "summary"))
    ap.add_argument("--items", type=int, default=23)
    ap.add_argument("--budget-s", type=float, default=560.0)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.step == "summary":
        return summary()
    rc = selftest()
    if rc != 0 or a.step == "selftest":
        return rc
    d = data()
    rows = items(d)
    if a.step == "data":
        return 0
    run(rows, a.items, a.budget_s)
    if a.step == "run":
        return 0
    return summary()


if __name__ == "__main__":
    raise SystemExit(main())
