import json

p = "reports/cov2.json"
d = json.load(open(p))

d["answer"] = {
    "k_should_be": (
        "9 at keep .03 is budget-correct, but keep .03 is the wrong keep to test coverage at: on a 4k context the "
        "forced tail costs 288*128 = 36864 slots and the whole keep-.03 budget is 36864, so the global baseline at "
        "keep .03 keeps the 128 tail tokens and 3964 of 4092 body positions get ZERO cells. A win by A there is a "
        "tail/body effect, not a coverage effect. The smallest keep where global stops starving positions on this "
        "prefill is .08 (k=23, 0 starved); .05 starves 256, .12 starves 0."
    ),
    "keep_to_run": "0.08 (k=23) or 0.12 (k=35). If .03 is the only affordable cell, set KVH_TAIL=0 on both arms.",
    "B_is_not_a_coverage_variant": (
        "coverage_floor keeps 96.0% (keep .03), 100.0% (.05), 99.9% (.08), 98.7% (.12) and 99.6% (.18) of the same "
        "slots the no-tail global selection keeps. Its distribution is global's with a 1-cell floor on the 108-155 "
        "starved positions: min 1, median 8-52, max 33-118, against global's min 0/1, median 8-52, max 33-118. It "
        "repairs starvation at ~0.4% of the budget but does not move the allocation, so as an arm it duplicates global."
    ),
    "C_is_A_with_a_small_spread": (
        "coverage_tier reproduces A's median at every keep (9, 14, 23, 35, 52) and only stretches the top: max 27 at "
        "keep .03 against A's flat 9, 116 at .12 against 35, with 1-7 positions left at the floor. Overlap with "
        "global is 0.72-0.92, so it does sit between A and global, but the tier has very little to work with: the "
        "per-position score total spans only 2.0x after removing its offset (min -251, median -186, max -121), and "
        "the two weight choices disagree on the ranking (Spearman(max, zsum) = 0.15)."
    ),
    "verdict": (
        "A and C are the two arms worth a GPU hour; B is a duplicate of global. At keep .08 the pair is A 23/23/23 "
        "against C 1/22/76 at the same 94116 slots, which is exactly 'should important positions take more' with the "
        "ratio held fixed. My prior from the slot table: C wins only if depth at the top positions is worth more "
        "than the ~22 extra cells A hands to the ~1600 positions C keeps at the floor."
    ),
}

d["variants"] = {
    "A_coverage": "k = round(keep*L*H) cells on every body position; k = 9/14/23/35/52 at keep .03/.05/.08/.12/.18",
    "B_coverage_floor": (
        "1 cell per position from its own best cell, then the remaining k*nbody - nbody slots go to the globally "
        "highest-scoring cells the floor did not already take, so the spend is exact rather than a union."
    ),
    "C_coverage_tier": (
        "1 cell per position, then the rest is water-filled by the position's own score total: "
        "counts_p = min(288, 1 + floor(alpha * w_p)) with alpha bisected so the sum is exactly k*nbody. KVH_COVW "
        "picks w: sum, max, zsum, zmax (z* standardises each of the 288 cells first, removing the per-cell offset)."
    ),
}

d["tail_arithmetic"]["A_tail_note"] = (
    "coverage with ntail=128 gives the same counts (9/9/9) as with ntail=0; the tail flag changes WHICH 9 cells the "
    "tail positions keep, not how many. So A as shipped thins the tail from 288 cells to 9 cells chosen arbitrarily "
    "among the +inf ties."
)

d["not_done"] = [
    "No GPU, no P number: this is allocation arithmetic on one 4k prefill, not a score.",
    "One prefill, one item, one 4096-token WikiText segment. The starvation counts at keep .03 follow from the "
    "budget (36864 >= 288*128), not from sampling: global starves positions whenever keep <= TAIL/nbody. The "
    "B-vs-global overlap and the C spread are one-item measurements.",
    "Layers 1-35 need a real prefill; it ran on dell (CPU, 16 threads, avx512_bf16, 47 s), 0 GPU, 0 SU.",
]

json.dump(d, open(p, "w"), indent=1)
print("ok", len(json.dumps(d)))
