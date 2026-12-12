"""r3b gate driver: controller-callable stages for the public-calibration kill gate.

Stages (see ../notes/r3b_gate_prereg.md, frozen before implementation):

  plan    CPU-only. Prints prerequisites, the frozen protocol, the SU estimate with its
          assumptions, and the failure classifications. Safe to run anywhere.
  capture H200 (model + parent assets). For each of the 12 disjoint public WikiText train
          captures: frozen deterministic tokenize, prefill through the parent's real
          KVCompressor (kvzap scoring, keep 0.2, forced tail), and write the schema-1 capture
          file: the parent's actual mask, fp16 mu/s, coded sinks, the RoPE-removed selected K
          rows, the parent-decoded V rows, the capture's own prefill Sigma_q, the token ids
          and their hashes.  Also writes parent-assets.pt (the orthonormalized basis and
          fitted spreads the arms consume).
  fit     CPU. Loads the four FIT captures, fits H and B on real serialized bytes against A
          (r3b_arms.fit_arm), freezes the step tables and saves them with the FIT payload
          accounting. Never touches KILL data.
  kill    H200 (model). For each of the eight KILL captures: encode/decode A/H/B, check the
          +-0.5% payload rule in real torch.save bytes, and measure teacher-forced
          KL(reference || compressed) at the 128 continuation positions through the SAME
          cache/mask semantics the contest harness uses (compacted rows, per-layer validity
          masks, one-token-at-a-time kvh decode attention). Paired bootstrap CI over the 8
          segment means; pass/fail JSON with every hash identity.

  run     capture + fit + kill in one job (the controller's intended H200 invocation).

This module is written but NOT executed here beyond `--stage plan`: no GPU, no model forward,
no benchmark data (gpu_su = 0, dev_eval_used = false). The capture/kill stages check the
interpreter preconditions BEFORE any model use (torch present, transformers==5.19.0, pyarrow
importable); nothing assumes an sglang or serving environment - the model loads through
AutoModelForCausalLM with the harness's own kvh attention, imported from harness.py.

Usage (controller, on an H200 allocation, from the repo root):
  python kvhack/solutions/r3b_gate_driver.py --stage plan
  python kvhack/solutions/r3b_gate_driver.py --stage run \
      --assets <parent assets.pt> --data <wikitext parquet file> --out <run dir> \
      [--model Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218]
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

SOL = Path(__file__).resolve().parent
sys.path.insert(0, str(SOL))

import r3b_arms as arms  # noqa: E402  (CPU-verifiable core; unit-tested)

MODEL = "Qwen/Qwen3-8B"
MODEL_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
DATA_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
DATA_FILE = "wikitext-103-raw-v1/train-00000-of-00002.parquet"
DATA_SHA = "74da360f23826045b3e6ac6377411fdb15f003030aa74f2596ed08b859cb9212"
TEXT_COLUMN = "text"

N_FIT, N_KILL = 4, 8
CTX, CONT = 4096, 128
KEEP, STEP_K, STEP_V, TAILSTEP = 0.20, 1.6, 1.5, 0.5
PARENT_ENV = dict(KVH_SCORE="kvzap", KVH_KEEP=str(KEEP), KVH_STEP_K=str(STEP_K),
                  KVH_STEP_V=str(STEP_V), KVH_TAILSTEP=str(TAILSTEP), KVH_RND="0.5",
                  KVH_TIERS="", KVH_ROWNORM="0", KVH_NORM_K="0", KVH_NORM_V="0",
                  KVH_SHRINK="0", KVH_PRED="0", KVH_PACK2="0")

SU_PER_GPU_MIN = 1.0  # H200: 60 SU per GPU-hour, so one GPU-minute is one SU
# Timing assumptions for the SU estimate (stated, not measured here):
ASSUMPTIONS = dict(startup_s=60.0, prefill_s=3.0, parent_compress_s=10.0,
                   arm_encode_decode_s=3.0, kl_scoring_pass_s=5.0)


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_env(need_model=False):
    """Interpreter preconditions, BEFORE any model use. Fails closed with a clear message."""
    problems = []
    try:
        import torch  # noqa: F401
    except Exception as e:
        problems.append(f"torch import failed: {e}")
    if need_model:
        try:
            import transformers
            if transformers.__version__ != "5.19.0":
                problems.append(f"transformers {transformers.__version__} != 5.19.0 (the "
                                "pinned parent/harness version; do not upgrade blindly)")
        except Exception as e:
            problems.append(f"transformers import failed: {e}")
        try:
            import pyarrow  # noqa: F401
        except Exception as e:
            problems.append(f"pyarrow import failed: {e}")
    if problems:
        raise SystemExit("environment preconditions failed:\n  " + "\n  ".join(problems))
    return True


def load_model_and_harness(args, need_harness):
    check_env(need_model=True)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    impl = "kvh" if need_harness else "sdpa"
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, dtype=torch.bfloat16, device_map="cuda",
        attn_implementation=impl).eval()
    if need_harness:
        sys.path.insert(0, str(SOL.parent))  # harness.py lives in kvhack/
        import harness  # registers the kvh attention the parent's decode semantics use
        return model, tok, harness
    return model, tok, None


# ------------------------------------------------------------------ frozen public loader


def load_capture_ids(data_path, tokenizer, n_captures, ctx=CTX, cont=CONT):
    """The frozen deterministic loader: disjoint ctx+cont token blocks of the pinned shard.

    Each capture's context starts with the tokenizer's chat prefix (the only shared tokens,
    allowed by the prereg), followed by never-reused shard tokens. Returns (ctx_ids, cont_ids,
    sha256 of the full id block) per capture, in consumption order.
    """
    import torch
    import pyarrow.parquet as pq

    marker = "\u2063"
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": marker}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
    prefix = tokenizer(prompt.split(marker)[0], add_special_tokens=False).input_ids
    buf, out = [], []
    for batch in pq.ParquetFile(data_path).iter_batches(batch_size=64, columns=[TEXT_COLUMN]):
        for row in batch.to_pylist():
            buf.extend(tokenizer(row[TEXT_COLUMN] or "", add_special_tokens=False).input_ids)
            while len(buf) >= ctx - len(prefix) + cont:
                body = buf[:ctx - len(prefix) + cont]
                del buf[:ctx - len(prefix) + cont]  # disjoint: consumed tokens never return
                ids = prefix + body
                digest = hashlib.sha256(torch.tensor([ids], dtype=torch.int32)
                                        .numpy().tobytes()).hexdigest()
                out.append((ids[:ctx], ids[ctx:], digest))
                if len(out) == n_captures:
                    return out
    raise SystemExit(f"the shard supplied only {len(out)} disjoint captures, {n_captures} needed")


# ------------------------------------------------------------------ capture stage (H200)


def stage_capture(args):
    import torch
    model, tok, harness = load_model_and_harness(args, need_harness=True)
    if file_sha256(args.data) != DATA_SHA:
        raise SystemExit(f"{args.data} is not the pinned WikiText shard ({DATA_FILE})")
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    os_env = dict(os.environ)
    os.environ.update(PARENT_ENV)
    import v10
    comp = v10.KVCompressor(model, tok)
    if comp.unit != "head":
        raise SystemExit("the parent assets must hold the per-head basis this gate freezes")
    dev = next(model.parameters()).device
    assets = dict(basis=comp._dev(dev)[0].cpu(), var=comp._V.cpu())
    torch.save(assets, outdir / "parent-assets.pt")

    captures = load_capture_ids(args.data, tok, N_FIT + N_KILL)
    manifest = []
    for idx, (ctx_ids, cont_ids, digest) in enumerate(captures):
        ctx = torch.tensor([ctx_ids], device="cuda")
        # parent prefill exactly like the harness: observe hooks feed the kvzap scorer, and a
        # chained observer accumulates this capture's own Sigma_q from the same post-RoPE queries
        sigma = {}

        def chained(orig):
            def fn(li, hidden, query, key, value):
                q = query[0].detach().double()  # [q_heads, m, d], post-RoPE, the layer's own
                H, d = comp_q_heads(model)
                groups = q.shape[0] // H
                per = torch.einsum("htd,hte->hde", q, q)
                tot, seen = sigma.get(li, (torch.zeros(H, d, d, dtype=torch.float64,
                                                        device=q.device), 0))
                sigma[li] = (tot + per.view(H, groups, d, d).sum(1), seen + q.shape[1])
                if orig is not None:
                    return orig(li, hidden, query, key, value)
            return fn

        orig = getattr(comp, "observe_prefill", None)
        harness.ST.update(mode="prefill", W=comp.query_window, queries={}, masks={},
                          observe=chained(orig))
        harness.ST["hidden"] = {}
        hooks = [layer.self_attn.register_forward_pre_hook(
            lambda mod, a, k, i=i: harness.ST["hidden"].__setitem__(i, k["hidden_states"].clone()),
            with_kwargs=True) for i, layer in enumerate(model.model.layers)]
        from transformers import DynamicCache
        cache = DynamicCache()
        with torch.no_grad():
            model(input_ids=ctx, past_key_values=cache, use_cache=True, logits_to_keep=1)
        for h in hooks:
            h.remove()
        harness.ST["observe"] = None
        kv = [(layer.keys, layer.values) for layer in cache.layers]
        queries = [harness.ST["queries"][i] for i in range(len(kv))]
        obj = comp.compress(kv, queries, {"input_ids": ctx, "context_length": CTX,
                                          "query_window": comp.query_window})
        H, d = comp_q_heads(model)
        scale_t = torch.tensor([max(sigma[i][1], 1) for i in range(len(kv))],
                               dtype=torch.float64, device="cuda")
        sig = torch.stack([(sigma[i][0] / (scale_t[i] * (model.config.num_attention_heads // H)
                                           * d * d)).float().cpu() for i in range(len(kv))])
        cap = freeze_capture(obj, kv, sig, ctx_ids, cont_ids, digest, idx)
        path = outdir / f"capture-{idx:02d}.pt"
        torch.save(cap, path)
        manifest.append(dict(index=idx, split="fit" if idx < N_FIT else "kill",
                             path=str(path), sha256=file_sha256(path), ids_sha256=digest,
                             tokens=CTX + CONT))
        print(json.dumps(manifest[-1]), flush=True)
    os.environ.clear()
    os.environ.update(os_env)
    (outdir / "captures.json").write_text(json.dumps(
        dict(model=args.model, revision=args.revision, assets_sha256=file_sha256(args.assets),
             data_file=DATA_FILE, data_sha256=DATA_SHA, captures=manifest,
             parent_env=PARENT_ENV), indent=2))


def comp_q_heads(model):
    cfg = model.config
    return cfg.num_key_value_heads, (getattr(cfg, "head_dim", None)
                                     or cfg.hidden_size // cfg.num_attention_heads)


def freeze_capture(obj, kv, sig, ctx_ids, cont_ids, digest, idx):
    """The schema-1 capture: the parent's actual selection and constants, RoPE-removed K rows."""
    import torch
    import v10
    L, H = obj["layers"], obj["heads"]
    d, n, nsink, ntail = obj["dim"], obj["n"], obj["nsink"], obj["ntail"]
    nbody = n - nsink
    mask = v10._decode_mask2(obj["mask"], L * H, nbody, ntail).view(L, H, nbody)
    cos, sin = v10.rope_cos_sin(n, d, "cpu")
    K_sel, V_dec, rows_l, head_l, counts_l = [], [], [], [], []
    for l in range(L):
        Kp = kv[l][0][0].float().cpu()  # [H, n, d] post-RoPE
        Vp = kv[l][1][0].float().cpu()
        rows, head = mask[l].nonzero(as_tuple=True)
        pos = (nsink + rows).long()  # absolute token positions of the selected rows
        # v10's own de-rotation on the selected rows (mu/s live in this domain)
        kr = v10.rope(Kp[head.long(), pos], cos[pos, 0], sin[pos, 0], inverse=True)
        K_sel.append(kr.bfloat16())
        V_dec.append(Vp[head.long(), pos].bfloat16())
        rows_l.append(rows.int())
        head_l.append(head.short())
        counts_l.append(mask[l].sum(1).long())
    return dict(schema=1, kind="r3b-capture", split="fit" if idx < N_FIT else "kill", index=idx,
                heads=H, dim=d, n=n, nsink=nsink, ntail=ntail, keep=KEEP,
                step_k=STEP_K, step_v=STEP_V, tailstep=TAILSTEP,
                K_sel=K_sel, V_dec=V_dec, rows=rows_l, head=head_l, counts=counts_l,
                mask=mask, mu=obj["mu"], s=obj["s"],
                sink_k=list(obj["sink"]["k"]), sink_v=list(obj["sink"]["v"]),
                sigma_q=sig, ids=list(ctx_ids + cont_ids), cont=CONT, ids_sha256=digest,
                source=f"public WikiText train, {DATA_FILE} @ {DATA_REVISION}")


# ------------------------------------------------------------------ fit stage (CPU)


def stage_fit(args):
    import torch
    capdir = Path(args.captures)
    meta = json.loads((capdir / "captures.json").read_text())
    fits = []
    for entry in meta["captures"][:N_FIT]:
        cap = torch.load(entry["path"], map_location="cpu", weights_only=True)
        arms.validate_capture(cap)
        if cap["split"] != "fit":
            raise SystemExit(f"capture {entry['index']} is not a FIT capture")
        fits.append(cap)
    assets = torch.load(str(capdir / "parent-assets.pt"), map_location="cpu",
                        weights_only=True)
    grid = tuple(2.0 ** x for x in [-3 + 6 * i / 39 for i in range(40)])
    t0 = time.monotonic()
    h_steps = arms.fit_arm(fits, assets, "H", grid=grid)
    b_steps = arms.fit_arm(fits, assets, "B", grid=grid)
    a_ref = arms.arm_steps("A", fits[0], None)
    payload_fit = {arm: sum(arms.encode_arm(cap, st, kinds=("k",), assets=assets)["bytes"]
                            for cap in fits)
                   for arm, st in (("A", a_ref), ("H", h_steps), ("B", b_steps))}
    fitted = dict(H=h_steps, B=b_steps)
    torch.save(fitted, args.out)
    summary = dict(fitted_path=str(args.out), payload_fit_bytes=payload_fit,
                   fit_s=round(time.monotonic() - t0, 1), grid=grid,
                   assets_sha256=file_sha256(str(capdir / "parent-assets.pt")))
    Path(str(args.out) + ".json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


# ------------------------------------------------------------------ kill stage (H200)


def stage_kill(args):
    import torch
    model, tok, harness = load_model_and_harness(args, need_harness=True)
    capdir = Path(args.captures)
    meta = json.loads((capdir / "captures.json").read_text())
    fitted = torch.load(args.fitted, map_location="cpu", weights_only=True)
    assets = torch.load(str(capdir / "parent-assets.pt"), map_location="cpu",
                        weights_only=True)
    results = []
    for entry in meta["captures"][N_FIT:]:
        cap = torch.load(entry["path"], map_location="cpu", weights_only=True)
        arms.validate_capture(cap)
        archs, decoded, v_rows = {}, {}, arms.rebuild_v(cap)
        for arm, st in (("A", arms.arm_steps("A", cap, None)),
                        ("H", arms.arm_steps("H", cap, fitted["H"]["h_steps"].float())),
                        ("B", arms.arm_steps("B", cap, fitted["B"]["b_steps"].float()))):
            archs[arm] = arms.encode_arm(cap, st, kinds=("k",), assets=assets)
            decoded[arm] = arms.decode_arm(archs[arm], cap, assets=assets, check=True)
        ratios = arms.compare_arms(archs, cap)["payload_ratios"]
        if max(abs(r - 1.0) for r in ratios.values()) > 0.005:
            results.append(dict(index=entry["index"], status="payload_violation",
                                ratios=ratios))
            print(json.dumps(results[-1]), flush=True)
            continue
        kls = {arm: continuation_kl(model, harness, decoded[arm], v_rows, cap["ids"])
               for arm in ("A", "H", "B")}
        results.append(dict(index=entry["index"], status="ok", ratios=ratios,
                            kl={k: float(v) for k, v in kls.items()},
                            bytes={k: v["bytes"] for k, v in archs.items()}))
        print(json.dumps(results[-1]), flush=True)
    report = decide(results)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps(report["decision"], indent=2))


def prefill_cache(model, harness, ctx_ids):
    """The fresh reference cache: full uncompressed prefill of the context, no masks."""
    import torch
    from transformers import DynamicCache
    harness.ST.update(mode="prefill", W=1, queries={}, masks={}, observe=None)
    cache = DynamicCache()
    with torch.no_grad():
        model(input_ids=torch.tensor([ctx_ids], device="cuda"), past_key_values=cache,
              use_cache=True, logits_to_keep=1)
    return cache


def continuation_kl(model, harness, decoded, v_rows, ids):
    """Teacher-forced KL(reference || compressed) over the 128 continuation positions.

    Both paths score one token at a time through the harness's own kvh decode attention: the
    compressed cache carries the parent's compacted rows plus per-layer validity masks
    (exactly what v10's decompress returns and the harness feeds); the reference runs the same
    loop with no masks over the full uncompressed cache. The KL never feeds allocation.
    """
    import torch
    import torch.nn.functional as F
    from transformers import DynamicCache

    def run(cache, masks):
        harness.ST.update(mode="decode", masks=masks)
        logps = []
        for t in range(CONT):
            step = torch.tensor([[ids[CTX - 1] if t == 0 else ids[CTX + t - 1]]], device="cuda")
            with torch.no_grad():
                out = model(input_ids=step, past_key_values=cache, use_cache=True)
            logps.append(F.log_softmax(out.logits[0, -1].float(), -1))
        return torch.stack(logps)

    comp_cache = DynamicCache()
    masks = {}
    for i, k in enumerate(decoded["K"]):
        v = v_rows[i].to(torch.bfloat16).cuda()
        comp_cache.update(k.to(torch.bfloat16).cuda().contiguous(), v.contiguous(), i)
        masks[i] = decoded["valid"][i].cuda()
    ref_cache = prefill_cache(model, harness, ids[:CTX])
    lp_ref = run(ref_cache, {})
    lp_comp = run(comp_cache, masks)
    p = lp_ref.softmax(-1)
    return float((p * (lp_ref - lp_comp)).sum(-1).mean())  # mean KL over the 128 positions


def decide(results):
    """The frozen pass rule: B >= 10% better than BOTH A and H, paired 95% CI excluding zero."""
    import random
    ok = [r for r in results if r["status"] == "ok"]
    seg = {arm: [r["kl"][arm] for r in ok] for arm in ("A", "H", "B")}
    n = len(ok)
    out = dict(n_segments=n, violations=[r for r in results if r["status"] != "ok"],
               means={k: sum(v) / max(len(v), 1) for k, v in seg.items()})
    if n < N_KILL:
        out["decision"] = dict(passed=False, reason=f"only {n} valid kill segments")
        return out
    diffs = {ref: [a - b for a, b in zip(seg[ref], seg["B"])] for ref in ("A", "H")}
    rng = random.Random(0)
    cis = {}
    for ref, d in diffs.items():
        boots = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(10000))
        cis[ref] = dict(mean=sum(d) / n, ci95=[boots[249], boots[9749]],
                        rel_improvement=(sum(d) / n) / (sum(seg[ref]) / n))
    passed = all(cis[r]["ci95"][0] > 0 and cis[r]["rel_improvement"] >= 0.10
                 for r in ("A", "H")) and not out["violations"]
    out.update(paired_differences=cis,
               decision=dict(passed=passed,
                             rule="B >= 10% lower KL than BOTH A and H, paired bootstrap 95% "
                                  "CI (10000 resamples, 2.5/97.5 percentiles) excluding zero, "
                                  "unit = segment mean over 128 positions, payload within 0.5%"))
    return out


# ------------------------------------------------------------------ plan stage (CPU)


def stage_plan(args):
    total_s = ASSUMPTIONS["startup_s"] + (N_FIT + N_KILL) * (
        ASSUMPTIONS["prefill_s"] + ASSUMPTIONS["parent_compress_s"]
        + 3 * ASSUMPTIONS["arm_encode_decode_s"] + 4 * ASSUMPTIONS["kl_scoring_pass_s"])
    su = total_s / 60.0 * SU_PER_GPU_MIN
    print(json.dumps(dict(
        stage="plan", model=MODEL, revision=MODEL_REVISION, data_file=DATA_FILE,
        data_sha256=DATA_SHA,
        protocol=dict(fit=N_FIT, kill=N_KILL, ctx=CTX, cont=CONT, keep=KEEP, step_k=STEP_K,
                      step_v=STEP_V, tailstep=TAILSTEP, nsink=4, tail=128, parent_env=PARENT_ENV),
        su_estimate=dict(total_s=round(total_s, 1), su=round(su, 2),
                         su_per_gpu_minute=SU_PER_GPU_MIN, assumptions=ASSUMPTIONS,
                         note="stated assumptions, not measurements; re-measure the arm and "
                              "KL timings on the job and report them with the result"),
        prerequisites=[
            "torch importable; transformers==5.19.0; pyarrow importable (checked before any "
            "model use by capture/kill/run)",
            "the parent's assets.pt (per-head basis, fitted spreads, mult) at the pinned hash; "
            "the driver sets the KVH_* parent env itself - do not pre-set KVH_PRED",
            "the pinned WikiText shard (sha256 above) at the pinned revision",
            "no serving/sglang environment is assumed or needed; the model loads through "
            "AutoModelForCausalLM with the harness's kvh attention (imported from harness.py)",
            "unit tests green: python kvhack/solutions/test_r3b_arms.py (9 tests)",
        ],
        failure_classification=[
            "env_precondition: torch/transformers/pyarrow version mismatch, before any model use",
            "data_pin: shard hash mismatch",
            "capture_schema: a capture fails r3b_arms.validate_capture",
            "fidelity: decode_arm(check=True) or the v10 bit-exact equivalence fails",
            "payload_violation: any A/H/B kill archive outside +-0.5% of A (stop, no re-fit)",
            "kill_fail: B misses 10% vs A or H, or a paired CI includes zero (stop)",
            "insufficient_segments: fewer than 8 valid kill segments (stop)",
        ],
        gpu_su=0.0, dev_eval_used=False,
    ), indent=2))


STAGES = dict(plan=stage_plan, capture=stage_capture, fit=stage_fit, kill=stage_kill)


def main(argv=None):
    import os
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", required=True, choices=sorted(STAGES) + ["run"])
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--revision", default=MODEL_REVISION)
    ap.add_argument("--assets", default="", help="the parent's assets.pt (capture/run)")
    ap.add_argument("--data", default="", help="the pinned WikiText parquet shard")
    ap.add_argument("--out", default="r3b-out", help="output directory (capture/run) or file")
    ap.add_argument("--captures", default="", help="capture directory (fit/kill)")
    ap.add_argument("--fitted", default="", help="fitted.pt from the fit stage (kill)")
    a = ap.parse_args(argv)
    if a.stage == "run":
        stage_capture(a)
        a.captures, a.out = a.out, str(Path(a.out) / "fitted.pt")
        stage_fit(a)
        a.fitted = a.out
        a.out = str(Path(a.captures) / "kill-report.json")
        stage_kill(a)
        return 0
    STAGES[a.stage](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
