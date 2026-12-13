"""sc3: where the bytes go at keep .03, and where the answer sits. CPU only, no model forward.

Inputs: the committed r18 run (keep .18 vs keep .03, same prefill, 26 RULER 16k items) and the cached RULER data.
Output: JSON to stdout with the byte model fit, the per-item table and the answer-depth table.
"""
import json
import os
import sys

import numpy as np
import pyarrow.parquet as pq

RUN = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(
    "~/compress-loop-worktrees/research-ds-lead/.runs/gpu-1027045")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.environ.get("TMPDIR", "/tmp"), "sc3_oracle03_raw.json")
L, H, NSINK, NTAIL = 36, 8, 4, 128
KV = 2  # K and V rows
DIM = 128


def load(p):
    return {r["id"]: r for r in map(json.loads, open(p))}


base, k18, k03 = load(f"{RUN}/base_r16.jsonl"), load(f"{RUN}/r16_k18.jsonl"), load(f"{RUN}/r16_k03.jsonl")
ids = list(base)
assert set(ids) == set(k18) == set(k03)

# ---- Part A: nbytes = body_rows*x + tail_rows*y + sink_rows*z, fitted over 52 points -------------
# kept_frac is total kept rows / (L*H*n) and includes sink and tail (harness.py: kept/(8*n*len(out))).
rows = []
for tag, d in (("k18", k18), ("k03", k03)):
    for i in ids:
        r = d[i]
        n = r["n"]
        M = r["kept_frac"] * L * H * n          # total kept rows over all layers and heads
        ntail = min(NTAIL, n - NSINK)
        A = np.array([M - L * H * ntail, L * H * ntail])
        rows.append((tag, i, A, r["nbytes"], M, n))
SINK_BYTES = L * H * NSINK * 2 * DIM * 0.5   # v8's 4-bit sink row quantiser, 4 bits per value, K and V
A = np.stack([r[2] for r in rows])
y = np.array([r[3] for r in rows], dtype=float) - SINK_BYTES
(x, yt), *_ = np.linalg.lstsq(A, y, rcond=None)
z = SINK_BYTES / (L * H * NSINK)
pred = A @ np.array([x, yt]) + SINK_BYTES
resid = pred - y
print(f"fit: body {x:.2f} B/row  tail {yt:.2f} B/row  sink {z:.2f} B/row   "
      f"max |resid| {np.abs(resid).max():.0f} B  median {np.median(np.abs(resid)):.0f} B", file=sys.stderr)

per_item = []
for tag, i, _, nb, M, n in rows:
    ntail = min(NTAIL, n - NSINK)
    tail_rows = L * H * ntail
    body_rows = M - tail_rows
    tail_bytes = tail_rows * yt
    body_bytes = body_rows * x
    sink_bytes = SINK_BYTES
    per_item.append(dict(arm=tag, id=i, n=n, nbytes=nb, resid_bytes=float(pred[rows.index((tag, i, _, nb, M, n))] - nb),
                         kept_rows=int(M), body_rows_per_head=body_rows / (L * H),
                         body_coverage=body_rows / (L * H * (n - NSINK)),
                         tail_row_share=tail_rows / M,
                         tail_byte_share=tail_bytes / nb,
                         body_byte_share=body_bytes / nb,
                         sink_byte_share=sink_bytes / nb,
                         bits_per_value=nb * 8 / (M * KV * DIM)))

# ---- Part B: where the answer literal sits in the context -------------------------------------
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from harness import load_items, item_identity  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

items = {item_identity(it): it for it in load_items([16384], 2, "kvh", 2)}
assert set(items) == {r["item_hash"] for r in base.values()}, "item set does not match the run"
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")

depth = []
for i in ids:
    it = items[base[i]["item_hash"]]
    ctx_txt = it["context"]
    ans = it["answer"]
    # char position of the *first* answer literal; niah/vt embed it once, cwe/fwe/qa do not embed a count
    pos = min((ctx_txt.lower().find(a.lower()) for a in ans if a), default=-1)
    if pos < 0:
        depth.append(dict(id=i, task=it["task"], found=False, base=base[i]["score"],
                          k18=k18[i]["score"], k03=k03[i]["score"]))
        continue
    ntok_ctx = len(tok(ctx_txt[:pos], add_special_tokens=False).input_ids)
    n = k03[i]["n"]
    depth.append(dict(id=i, task=it["task"], found=True, base=base[i]["score"],
                      k18=k18[i]["score"], k03=k03[i]["score"],
                      answer_tok_pos=ntok_ctx, ctx_tokens=n,
                      depth_frac=ntok_ctx / n, in_tail=ntok_ctx >= n - NTAIL))

# ---- Part C: what P an oracle on the retrieval half would reach, holding the rest at k03 --------
sb = sum(r["score"] for r in base.values())
sk03 = sum(r["score"] for r in k03.values())
sk18 = sum(r["score"] for r in k18.values())
retrieval = {"niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1", "niah_multikey_2",
             "niah_multikey_3", "niah_multivalue", "niah_multiquery", "vt"}
sum_ret_base = sum(base[i]["score"] for i in ids if base[i]["task"] in retrieval)
sum_oth_k03 = sum(k03[i]["score"] for i in ids if base[i]["task"] not in retrieval)
sum_oth_k18 = sum(k18[i]["score"] for i in ids if base[i]["task"] not in retrieval)
oracle_lo = 100 * (sum_ret_base + sum_oth_k03) / sb          # retrieval perfect, others unchanged
oracle_hi = 100 * (sum_ret_base + sum_oth_k18) / sb          # others at their keep .18 level
by_task = {}
for i in ids:
    t = base[i]["task"]
    g = by_task.setdefault(t, dict(n=0, base=0.0, k18=0.0, k03=0.0))
    g["n"] += 1
    g["base"] += base[i]["score"]; g["k18"] += k18[i]["score"]; g["k03"] += k03[i]["score"]

out = dict(
    source=dict(run=RUN, sha="6187bb0", items=len(ids), n_range=[min(k03[i]["n"] for i in ids), max(k03[i]["n"] for i in ids)]),
    measured=dict(P_k18=89.46, P_k03=30.03, ratio_k18=87.89, ratio_k03=393.63,
                  bytes_per_token_k18=147456 / 87.89, bytes_per_token_k03=147456 / 393.63),
    byte_model=dict(body_bytes_per_row=x, tail_bytes_per_row=yt, sink_bytes_per_row=z,
                    max_abs_residual_bytes=float(np.abs(resid).max()),
                    median_abs_residual_bytes=float(np.median(np.abs(resid)))),
    summary_k03=dict(
        body_rows_per_head=float(np.mean([p["body_rows_per_head"] for p in per_item if p["arm"] == "k03"])),
        body_coverage=float(np.mean([p["body_coverage"] for p in per_item if p["arm"] == "k03"])),
        tail_row_share=float(np.mean([p["tail_row_share"] for p in per_item if p["arm"] == "k03"])),
        tail_byte_share=float(np.mean([p["tail_byte_share"] for p in per_item if p["arm"] == "k03"])),
        body_byte_share=float(np.mean([p["body_byte_share"] for p in per_item if p["arm"] == "k03"])),
        sink_byte_share=float(np.mean([p["sink_byte_share"] for p in per_item if p["arm"] == "k03"])),
        bits_per_value=float(np.mean([p["bits_per_value"] for p in per_item if p["arm"] == "k03"])),
    ),
    summary_k18=dict(
        body_rows_per_head=float(np.mean([p["body_rows_per_head"] for p in per_item if p["arm"] == "k18"])),
        body_coverage=float(np.mean([p["body_coverage"] for p in per_item if p["arm"] == "k18"])),
        tail_byte_share=float(np.mean([p["tail_byte_share"] for p in per_item if p["arm"] == "k18"])),
        bits_per_value=float(np.mean([p["bits_per_value"] for p in per_item if p["arm"] == "k18"])),
    ),
    oracle_bound=dict(
        rule="P = 100 * sum(score) / sum(base); retrieval tasks (niah*, vt) set to their identity score, the rest held at k03 (lo) or at k18 (hi)",
        sum_base=sb, sum_k03=sk03, sum_k18=sk18,
        sum_retrieval_base=sum_ret_base, sum_other_k03=sum_oth_k03, sum_other_k18=sum_oth_k18,
        P_lo=oracle_lo, P_hi=oracle_hi, P_measured_k03=100 * sk03 / sb, P_measured_k18=100 * sk18 / sb,
    ),
    by_task={k: dict(n=v["n"], base=round(v["base"], 2), k18=round(v["k18"], 2), k03=round(v["k03"], 2))
             for k, v in by_task.items()},
    answer_depth=depth,
    per_item=per_item,
)
json.dump(out, open(OUT, "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k not in ("per_item", "answer_depth")}, indent=1))
