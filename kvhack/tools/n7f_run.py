"""N7f driver: can h3 be dropped, and does that compose with a second group?

N7e found h3 as the only group whose reconstruction from the other 7 was free on both metrics. This asks the
question an eviction codec actually needs: does that survive dropping a second group with it, and is it
special at all compared with dropping two arbitrary groups?

13 cells: identity, recon_h3, recon_h3+h for the 7 other groups, three non-h3 control pairs, all8_bits2.
Metric is `substring`, the harness's designated score, because N7e showed token_f1 tracks output length on
substring-selected items. Gate allows identity to tie for best: substring is binary and ties are normal.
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
H3 = 3
EXCLUDE = ("lb_passage_retrieval_en",)   # 188-193 s/item vs 30-50 s: N7e timed out on these
CONTROL_PAIRS = [(0, 1), (2, 5), (4, 7)]
CELLS = ([("identity", None), ("recon_h3", (H3,))] +
         [(f"recon_h3_{h}", (H3, h)) for h in range(8) if h != H3] +
         [(f"control_{a}_{b}", (a, b)) for a, b in CONTROL_PAIRS] +
         [("all8_bits2", "ALL")])
ARM2 = [f"recon_h3_{h}" for h in range(8) if h != H3]
ARM3 = [f"control_{a}_{b}" for a, b in CONTROL_PAIRS]
BASE_RATIO, TARGET_RATIO = 86.82, 150.0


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
    import torch
    sys.path.insert(0, KVH)
    import solutions.n7b as n7b
    torch.manual_seed(0)
    n, L = 100, 4
    base = torch.randn(1, 8, n, 128)
    # groups 3 and 6 are exact linear mixes of the rest, so recon must recover them and nothing else may move
    base[0, 3] = 0.7 * base[0, 0] - 0.3 * base[0, 2] + 0.1 * base[0, 5]
    base[0, 6] = 0.4 * base[0, 1] + 0.6 * base[0, 4]
    kv = [(base.clone(), base.clone() * 0.5) for _ in range(L)]
    keep = [j for j in range(8) if j not in (3, 6)]
    out, mask = n7b.intervene_groups(kv, [3, 6], "recon")
    k, v = out[0]
    assert mask is None
    assert k.shape == (1, 8, n, 128) and torch.isfinite(k).all() and torch.isfinite(v).all()
    assert torch.equal(k[0, keep], kv[0][0][0, keep]), "dropping two groups touched a kept group"
    for h in (3, 6):
        assert not torch.equal(k[0, h], kv[0][0][0, h]), f"group {h} was not rewritten"
        err = (k[0, h] - kv[0][0][0, h]).norm() / kv[0][0][0, h].norm()
        assert err < 0.2, f"recon failed to recover the mix for group {h}: {err:.3f}"
    # single-group path still behaves
    out1, _ = n7b.intervene(kv, 3, "recon")
    assert torch.equal(out1[0][0][0, 6], kv[0][0][0, 6]), "single-group recon touched group 6"
    log("selftest ok: intervene_groups recovers both mixes, kept groups bit-identical")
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


def items(d):
    """Ceiling-first: only items identity already answers correctly. passage_retrieval excluded."""
    os.environ["KVH_DATA"] = d
    sys.path.insert(0, KVH)
    import harness
    base = {}
    for path in (BASE_R, BASE_L):
        for line in open(path):
            r = json.loads(line)
            base[r["id"]] = r
    rows = []
    for line in open(os.path.join(KVH, "data", "bench2", "bench2-dev.jsonl")):
        r = json.loads(line)
        if r.get("split", "dev") != "dev" or r["task"] in EXCLUDE:
            continue
        r["answer"] = [str(x) for x in r["answer"]]
        r.setdefault("length", "lb")
        if r["id"] in base and base[r["id"]]["score"] >= 1.0:
            rows.append(dict(r, set="lb", item_hash=harness.item_identity(r)))
    log(f"ceiling items available after excluding {EXCLUDE}: {len(rows)}")
    return rows, base


def run(rows, n_items, budget_s):
    import torch
    sys.path.insert(0, KVH)
    import harness
    import solutions.n7b as n7b
    from tools import bench2
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

    cells_dir = os.path.join(OUT, "n7f_cells")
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
    done = 0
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
            for key, spec in CELLS:
                tc = time.time()
                if spec == "ALL":
                    cur, mask = kv, None
                    for g in range(8):
                        cur, _ = n7b.intervene(cur, g, "bits2")
                elif spec is None:
                    cur, mask = kv, None
                elif len(spec) == 1:
                    cur, mask = n7b.intervene(kv, spec[0], "recon")
                else:
                    cur, mask = n7b.intervene_groups(kv, list(spec), "recon")
                pred = generate(cur, mask, tail, n, item["max_new_tokens"])
                del cur
                sc = bench2.score_row(pred, item["answer"])
                r = dict(id=item["id"], task=item["task"], n=n, pred=pred, item_hash=item["item_hash"],
                         protocol=protocol, groups=list(spec) if isinstance(spec, tuple) else spec,
                         **{k: float(v) for k, v in sc.items()})
                handles[key].write(json.dumps(r) + "\n")
                handles[key].flush()
                acc[key].append(r)
                per_cell[key] += time.time() - tc
            del kv
            torch.cuda.empty_cache()
            done += 1
            log(f"{item['id'][:40]:40s} {n:6d}tok {time.time() - t_item:5.1f}s ({done}/{n_items}, "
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
        for item in rows[:done]:
            r = harness.run_item(model, tok, cc, cd, item)
            mine = next(x for x in acc["identity"] if x["id"] == item["id"])
            seen += 1
            agree += int(r["pred"] == mine["pred"])
    out = dict(items=done, cells_dir=cells_dir, per_cell={k: round(v, 1) for k, v in per_cell.items()},
               gpu_s=round(time.time() - t_start, 1), su=round((time.time() - t_start) / 3600 * 60, 2),
               harness_identity_agreement=dict(agree=agree, of=seen))
    log(f"harness cross-check {agree}/{seen}")
    with open(os.path.join(OUT, "n7f_timing.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out


def summary():
    cells_dir = os.path.join(OUT, "n7f_cells")
    keys = [k for k, _ in CELLS]
    got = {}
    for k in keys:
        p = os.path.join(cells_dir, f"{k}.jsonl")
        if os.path.exists(p):
            got[k] = [json.loads(x) for x in open(p) if x.strip()]
    if "identity" not in got:
        raise SystemExit("no identity cell")
    order = [r["id"] for r in got["identity"]]
    common = set.intersection(*[{r["id"] for r in v} for v in got.values()])
    ids = [i for i in order if i in common]
    n = len(ids)
    log(f"analyse on {n} items across {len(got)} cells")
    bmap = {r["id"]: r for r in got["identity"]}
    id_sum = sum(bmap[i]["substring"] for i in ids)
    if id_sum <= 0:
        raise SystemExit("identity substring sum is zero: nothing to measure against")

    def dP(key):
        m = {r["id"]: r for r in got[key]}
        return round(100.0 * (1.0 - sum(m[i]["substring"] for i in ids) / id_sum), 2)

    d = {k: dP(k) for k in got}
    changed = {k: sum(1 for i in ids if {r["id"]: r for r in got[k]}[i]["pred"] != bmap[i]["pred"]) for k in got}
    idv, ctv = d["identity"], d["all8_bits2"]
    gate = dict(metric="substring", n=n,
                identity_at_top_with_ties=(idv <= min(d.values()) + 1e-9),
                all8_is_worst=(ctv >= max(d.values()) - 1e-9),
                identity_dP=idv, all8_dP=ctv, best=min(d.values()), worst=max(d.values()),
                cells_tied_with_identity=sorted(k for k, v in d.items() if abs(v - idv) < 1e-9))
    gate["passed"] = gate["identity_at_top_with_ties"] and gate["all8_is_worst"]

    a2 = {k: d[k] for k in ARM2 if k in d}
    a3 = {k: d[k] for k in ARM3 if k in d}
    a2m = round(sum(a2.values()) / len(a2), 2) if a2 else None
    a3m = round(sum(a3.values()) / len(a3), 2) if a3 else None
    verdict, why = "INVALID", "gate failed: " + json.dumps({k: gate[k] for k in
                                                            ("identity_at_top_with_ties", "all8_is_worst")})
    if gate["passed"] and a2 and a3:
        n_le5 = sum(1 for v in a2.values() if v <= 5.0)
        margin = round(a3m - a2m, 2)
        if n_le5 >= 3 and margin >= 5.0:
            verdict, why = "PROMISING", (f"{n_le5} of {len(a2)} arm-2 pairs lose <=5% substring and arm 3 is "
                                         f"clearly worse ({a3m}% vs {a2m}%, margin {margin})")
        elif abs(margin) < 5.0:
            verdict, why = "DEAD", (f"arm 2 ({a2m}%) and arm 3 ({a3m}%) are within 5 points: dropping two groups "
                                    f"is cheap regardless of h3, so h3 is not special")
        else:
            verdict, why = "UNCLEAR", f"{n_le5} of {len(a2)} arm-2 pairs <=5%, margin {margin}"

    # what it would buy, against the 150x bar
    ladder = {}
    for drop in range(1, 6):
        r = round(BASE_RATIO / (1 - drop / 8), 2)
        ladder[f"drop_{drop}_of_8"] = dict(rows_removed_pct=round(100 * drop / 8, 1), ratio=r,
                                           clears_150x=(r >= TARGET_RATIO),
                                           short_by=round(TARGET_RATIO - r, 1) if r < TARGET_RATIO else 0.0)
    need_pct = round(100 * (1 - BASE_RATIO / TARGET_RATIO), 1)

    report = dict(
        question="can h3 be dropped, and does that compose with a second group?",
        round="N7f: 13 cells, substring metric, passage_retrieval excluded",
        endpoint=dict(metric="substring (the harness's designated score)",
                      conditioning="ceiling-first: only items identity answers correctly. Conditional "
                                   "measurement -- among items identity solves, what does dropping these cost.",
                      why_not_token_f1="N7e: token_f1 on substring-selected items tracks output length "
                                       "(identity spans 0.154-1.000) and a degradation can raise it"),
        gate=gate, dP_substring=d, pred_changed=changed, items=dict(n=n, excluded=list(EXCLUDE)),
        arms=dict(arm1_h3_only=d.get("recon_h3"), arm2_h3_plus_one=a2, arm3_control_pairs=a3,
                  arm2_mean=a2m, arm3_mean=a3m, arm2_pairs_le_5pct=sum(1 for v in a2.values() if v <= 5.0)),
        verdict=dict(primary=verdict, reason=why),
        worth_continuing=dict(base_ratio=BASE_RATIO, target_ratio=TARGET_RATIO, ladder=ladder,
                              fraction_of_archive_needed_pct=need_pct,
                              groups_needed=int(need_pct * 8 / 100) + 1,
                              reading=f"150x needs {need_pct}% of the archive gone, i.e. 4 of the 8 head "
                                      f"groups. h3 alone reaches 99.2x (short 50.8x); h3 + one reaches "
                                      f"115.8x (short 34.2x); three reaches 138.9x (short 11.1x); four clears "
                                      f"at 173.6x. A fully successful arm 2 is therefore necessary but 34x "
                                      f"short on its own -- the try is worth continuing only if the pattern "
                                      f"extends to about four groups."),
        cost_caveat=dict(oracle="the ridge predictor is fitted per item on the data it reconstructs, so every "
                                "loss here is a LOWER bound on a real codec's",
                         multi_group="with two groups dropped the predictors cost 1.5x the bytes of the two "
                                     "groups themselves per item, so this is a probe of existence, not a "
                                     "costed codec"))
    t = os.path.join(OUT, "n7f_timing.json")
    if os.path.exists(t):
        report["run"] = json.load(open(t))
    with open(os.path.join(OUT, "n7f.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps({k: report[k] for k in ("gate", "arms", "verdict")}, indent=1))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", default="all", choices=("all", "selftest", "data", "run", "summary"))
    ap.add_argument("--items", type=int, default=18)
    ap.add_argument("--budget-s", type=float, default=380.0)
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
    rows, base = items(d)
    if a.step == "data":
        return 0
    run(rows, a.items, a.budget_s)
    if a.step == "run":
        return 0
    return summary()


if __name__ == "__main__":
    raise SystemExit(main())
