"""CPU slot accounting for v16's KVH_SELMODE=span: what the forced span costs, and what it changes.

No GPU, no model, no store.  It builds a fake assets.pt at Qwen3-8B's real selection shape (36 layers x 8 kv heads,
so 288 (layer, head) cells) and calls the real `_select`, so the counts are the code's, not a re-derivation of it.

Two outputs:
  * the slot table -- exact integer accounting of budget / tail / span / competing slots per (n, keep);
  * the structure table -- on a stated synthetic score field, how the kept mask's run lengths, per-segment coverage
    and retained score mass differ between selmode=top and selmode=span at the same keep.

    python tools/span_slots.py --out ../reports/span.json
"""
import argparse
import json
import math
import os
import sys

import torch
import torch.nn.functional as F

torch.set_num_threads(2)  # 3060 is the control machine: this is a counting job, not a compute job

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "solutions"))
import v16span as v16  # noqa: E402

L, H, D = 36, 8, 128  # Qwen3-8B: 36 layers, 8 kv heads, 128 head dim -> 288 (layer, head) cells
SINK, TAIL = v16.SINK, v16.TAIL  # 4, 128


def compressor(tmp, unit="head", selmode="span", span=8, spanseg=2048, spanagg="all", keep=0.03):
    """A real KVCompressor on a synthetic-but-shaped assets.pt.  model=None skips the QR, which _select never uses."""
    path = os.path.join(tmp, "assets.pt")
    g = torch.Generator().manual_seed(0)
    q = (torch.randn(L, 2, H, D, D, generator=g).clamp(-3, 3) * 40).to(torch.int8)
    var = torch.rand(L, 2, H, D, generator=g) + 0.1
    torch.save(dict(w=torch.zeros(L, H, 8), b=torch.zeros(L, H), q=q,
                    scale=torch.full((L, 2, H, D), 0.01), var=var, unit=unit), path)
    for k, v in dict(KVH_ASSETS=path, KVH_KEEP=str(keep), KVH_SELMODE=selmode, KVH_SPAN=str(span),
                     KVH_SPANSEG=str(spanseg), KVH_SPANAGG=spanagg).items():
        os.environ[k] = v
    return v16.KVCompressor(None, None)


def score_field(n, seed, spikes=6):
    """A stated stand-in for KVzap's per-slot score, not a measurement of it.

    KVzap-Linear is a linear read of one hidden state, so its score is smooth in position (neighbouring tokens are
    similar) and heavy-tailed (a few highly attended positions).  Modelled as a smoothed log-space random walk plus
    `spikes` point spikes, per layer, with a per-head gain and noise so the cells are not identical.
    """
    g = torch.Generator().manual_seed(seed)
    S = torch.empty(L, H, n)
    k = torch.ones(1, 1, 65) / 65
    for l in range(L):
        w = torch.randn(n, generator=g)
        w = F.conv1d(w[None, None], k, padding=32)[0, 0] * 8.0
        idx = torch.randint(0, n, (spikes,), generator=g)
        w[idx] += 9.0
        gain = 0.6 + torch.rand(H, generator=g) * 0.8
        S[l] = w[None] * gain[:, None] + torch.randn(H, n, generator=g) * 0.5
    return S


def runs(mask):
    """Lengths of every maximal run of kept positions, for all cells at once.  mask [cells, tokens] bool."""
    C, N = mask.shape
    z = torch.zeros(C, 1, dtype=torch.bool)
    start = mask & ~torch.cat([z, mask[:, :-1]], 1)
    end = mask & ~torch.cat([mask[:, 1:], z], 1)
    si, ei = start.nonzero(), end.nonzero()  # row-major, so the k-th start pairs with the k-th end
    return ei[:, 1] - si[:, 1] + 1


def run_share(lens):
    out, tot = {}, int(lens.sum())
    for lo, hi, name in ((1, 1, "1"), (2, 3, "2-3"), (4, 7, "4-7"), (8, 10 ** 9, "8+")):
        n = int(((lens >= lo) & (lens <= hi)).sum())
        if n:
            out[name] = round(int(lens[(lens >= lo) & (lens <= hi)].sum()) / max(tot, 1), 4)
    return out


def slots_row(n, keep, span=8, spanseg=2048):
    """Closed-form accounting, checked against _select below.  Cells = 288 (layer, head) pairs."""
    cells = L * H
    nbody = n - SINK
    ntail = min(TAIL, nbody)
    ncomp = nbody - ntail
    nseg = -(-ncomp // spanseg)
    span_per_cell = sum(min(span, spanseg, ncomp - i * spanseg) for i in range(nseg))
    total = cells * nbody
    budget = int(round(keep * total))
    tail_slots = cells * ntail
    span_slots = cells * span_per_cell
    forced = tail_slots + span_slots
    kept = min(total, max(budget, forced))
    free = kept - forced
    return dict(
        n=n, keep=keep, cells=cells, body_tokens=nbody, ntail=ntail, ncomp=ncomp, nseg=nseg,
        slots_total=total, budget=budget, tail_slots=tail_slots, span_slots=span_slots,
        forced_slots=forced, competing_slots=free, kept_slots=kept,
        kept_frac=round(kept / total, 6),
        span_share_of_budget=round(span_slots / budget, 4) if budget else None,
        tail_share_of_budget=round(tail_slots / budget, 4) if budget else None,
        # what the tail alone would leave for the whole ranking, per (cell, segment)
        top_only_per_cell_seg=round(max(budget - tail_slots, 0) / cells / nseg, 2),
        span_mode_per_cell_seg=round(free / cells / nseg, 2),
        # the span's share of what one cell keeps in one segment under span mode: 8 of (free + 8)
        span_frac_of_cell_seg=round(span / (free / cells / nseg + span), 4) if nseg else None,
        tail_floor_binds=forced > budget,
        keep_floor=round(forced / total, 6),
        ratio_penalty=round(kept / budget, 4),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    ap.add_argument("--tmp", default=os.environ.get("TMPDIR", "/tmp"))
    ap.add_argument("--keep", default="0.03,0.05,0.10,0.20,0.25")
    ap.add_argument("--lengths", default="4096,8192,16384,32768")
    ap.add_argument("--seeds", default="0,1,2")
    a = ap.parse_args()
    keeps = [float(x) for x in a.keep.split(",")]
    lengths = [int(x) for x in a.lengths.split(",")]

    out = dict(
        id="span", agent="ds-SPAN", date="2026-12-13", gpu_used=0,
        question="at keep 0.03, does sgoina's per-2048-token 8-token span still mean anything, and what does it cost?",
        shape=dict(layers=L, kv_heads=H, head_dim=D, cells=L * H, sink=SINK, tail=TAIL, span=8, spanseg=2048),
        source=dict(
            mechanism="sgoina/KV-Cache-Compression #783: full-length KVTC + one 8-token contiguous KVzap span per "
                      "~2048 prompt tokens, first 4 / last 32 / 8 GQA anchors elementwise BF16; 15.14x, P 99.87, "
                      "100 % of tokens retained",
            code="kvhack/solutions/v16.py, KVH_SELMODE=span, KVH_SPAN=8, KVH_SPANSEG=2048",
        ),
        slot_table=[], structure={}, arithmetic_check={}, caveats=[],
    )

    # 1. exact accounting, and the closed form checked against the real _select
    for n in lengths:
        for keep in keeps:
            r = slots_row(n, keep)
            comp = compressor(a.tmp, keep=keep, selmode="span")
            comp.seen = {}
            S = score_field(n, seed=0)
            mask = comp._select(S, SINK, n - SINK, min(TAIL, n - SINK))
            got = int(mask.sum())
            r["select_agrees"] = got == r["kept_slots"]
            # how many of the kept slots are span slots in the code's own mask (span is over the non-tail body)
            sp = comp._spans(S, SINK, n - SINK - min(TAIL, n - SINK))
            r["span_slots_in_mask"] = int(sp.sum()) * (L if sp.shape[0] == 1 else 1)
            out["slot_table"].append(r)
    bad = [r for r in out["slot_table"] if not r["select_agrees"]]
    out["arithmetic_check"] = dict(rows=len(out["slot_table"]), disagreements=len(bad),
                                   note="kept_slots from the closed form against int(_select(...).sum())")

    # 2. structure: run lengths, per-segment coverage, retained score mass, top vs span at the same budget
    for n in lengths:
        for keep in keeps:
            seeds = [int(x) for x in a.seeds.split(",")]
            agg = dict(top=dict(seg_empty=0, mass=0.0, max_gap=0.0, gap_p90=0.0),
                       span=dict(seg_empty=0, mass=0.0, max_gap=0.0, gap_p90=0.0))
            lens = dict(top=[], span=[])
            for seed in seeds:
                S = score_field(n, seed=seed)
                for mode in ("top", "span"):
                    comp = compressor(a.tmp, keep=keep, selmode=mode)
                    m = comp._select(S, SINK, n - SINK, min(TAIL, n - SINK))
                    nbody = n - SINK
                    ncomp = nbody - min(TAIL, nbody)
                    nseg = -(-ncomp // 2048)
                    cells = m.reshape(-1, nbody)
                    mass = (S[:, :, SINK:] * cells.float().view(L, H, nbody)).sum()
                    agg[mode]["mass"] += float(mass / S[:, :, SINK:].clamp_min(0).sum()) / len(seeds)
                    for i in range(nseg):
                        lo, hi = i * 2048, min((i + 1) * 2048, ncomp)
                        agg[mode]["seg_empty"] += int((~cells[:, lo:hi].any(1)).sum())
                    # run lengths over the competing body only: the tail is a forced 128-run in both modes
                    comp_body = cells[:, :ncomp]
                    lens[mode].append(runs(comp_body))
                    p = comp_body.nonzero()
                    gaps = (p[1:, 1] - p[:-1, 1])[p[1:, 0] == p[:-1, 0]]
                    agg[mode]["max_gap"] += float(gaps.max()) / len(seeds) if gaps.numel() else 0.0
                    agg[mode]["gap_p90"] += float(gaps.float().quantile(0.9)) / len(seeds) if gaps.numel() else 0.0
            for mode in ("top", "span"):
                agg[mode]["run_token_share"] = run_share(torch.cat(lens[mode]))
                agg[mode]["score_mass_kept"] = round(agg[mode]["mass"], 4)
                agg[mode]["max_gap_tokens"] = round(agg[mode]["max_gap"], 1)
                agg[mode]["gap_p90_tokens"] = round(agg[mode]["gap_p90"], 1)
                for k in ("mass", "max_gap", "gap_p90"):
                    del agg[mode][k]
            out["structure"][f"n{n}_k{keep:g}"] = agg

    # 3. the same accounting with sgoina's 32-token tail: the tail and the span compete for one budget, and at
    # keep 0.03 the tail is the larger of the two, so this is the cheaper knob for coverage
    cf = []
    for n in lengths:
        for keep in keeps:
            a_ = slots_row(n, keep)
            cells, nbody = L * H, n - SINK
            budget, span_slots = a_["budget"], a_["span_slots"]
            now = min(cells * nbody, max(budget, a_["tail_slots"] + span_slots))
            for tail in (32, 64):
                t = cells * min(tail, nbody)
                forced = t + span_slots
                kept = min(cells * nbody, max(budget, forced))
                cf.append(dict(n=n, keep=keep, tail=tail, budget=budget, tail_slots=t, span_slots=span_slots,
                               forced_slots=forced, competing_slots=kept - forced,
                               kept_frac=round(kept / (cells * nbody), 6),
                               kept_frac_tail128=round(now / (cells * nbody), 6),
                               tail_floor_binds=forced > budget))
    out["counterfactual_tail"] = cf

    out["caveats"] = [
        "The slot table is exact: it is the code's own integer accounting, verified against _select's mask sum on "
        "every row (see arithmetic_check).",
        "The structure table runs on a stated synthetic score field (score_field: a smoothed log-space random walk "
        "plus 6 point spikes per layer, per-head gain and noise), not on KVzap's measured scores: no per-slot score "
        "dump exists in this repo and a CPU run of the 8B model to make one is out of scope. It shows what the mask "
        "shape does to coverage at a fixed budget; it says nothing about which tokens KVzap would have chosen.",
        "P is not measured here at all. Nothing in this file is a quality claim.",
    ]
    txt = json.dumps(out, indent=1)
    if a.out:
        with open(a.out, "w") as f:
            f.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
