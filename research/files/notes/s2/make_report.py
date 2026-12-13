#!/usr/bin/env python3
"""Turn out/s2/cpu/results.json into reports/sc2_gradient.json (the S2 CPU deliverable)."""
import json
import os
import sys

SRC = os.environ.get("S2_SRC", "out/s2/cpu/results.json")
DST = os.environ.get("S2_DST", "reports/sc2_gradient.json")
r = json.load(open(SRC))
items = r["items"]
p = r["phases"]["probes"]
dmg = r["phases"].get("damage")

rho_probe = p["probe_to_grad_rho_heldout_mean"]
lam_sweep = {str(row["lam"]): round(row["mean"], 4) for row in p["rows"]}

gate1 = dict(
    question="is the gradient ranking reproducible by a KVzap-shaped linear read of the hidden state?",
    reading="Spearman rho(probe->grad prediction, gradient saliency), held-out RULER item",
    value=round(rho_probe, 4),
    per_heldout_item={items[i]["task"]: round(p["probe_to_grad_rho_heldout"][i], 4) for i in range(len(items))},
    in_sample=[round(x, 4) for x in p["probe_to_grad_rho_insample"]],
    lambda_sweep=lam_sweep,
    lambda_chosen=p["lam_grad"],
    threshold_dead=0.8,
    same_signal=bool(rho_probe > 0.8),
    probes_are_an_upper_bound=True,
    caveats=[
        "The shipped nvidia/KVzap-linear-Qwen3-8B probe cannot be applied here: its input_dim is 4096, Qwen3-0.6B's "
        "hidden is 1024. This is a form-matched refit at KVzap's own tap point (self_attn module input), not the "
        "shipped probe.",
        "The probe is fitted to the gradient itself, which is the most favourable possible linear read; a probe fitted "
        "to a proxy target would score lower.",
        "1536 training rows against 1024 features is far weaker than KVzap's 1.2M training samples, so this number is "
        "a lower bound on what a well-trained probe could reach. The lambda sweep (0.37-0.38 flat over four orders of "
        "magnitude) shows the fit is not on a knife edge, but the bias direction is toward 'not the same signal'.",
        "In-sample rho is 0.40/0.53/0.88, so the fit is not broken; the gap to held-out is the signal being "
        "context-specific, which is exactly the claim under test.",
    ],
)

bl = dict(
    rho_grad_norm_l0={items[i]["task"]: round(items[i]["rho_grad_norm_l0"], 4) for i in range(len(items))},
    rho_grad_mass_l0={items[i]["task"]: round(items[i]["rho_grad_mass_l0"], 4) for i in range(len(items))},
    rho_grad_wanda_l0={items[i]["task"]: round(items[i]["rho_grad_wanda_l0"], 4) for i in range(len(items))},
    rho_grad_wanda_mean_all_layers=[round(items[i]["rho_grad_wanda_mean_all_layers"], 4) for i in range(len(items))],
    rho_grad_norm_mean_all_layers=[round(items[i]["rho_grad_norm_mean_all_layers"], 4) for i in range(len(items))],
    reading="the gradient is not a norm heuristic (rho ~ 0); it is not attention mass (0.28-0.47); "
            "the two gradient forms are redundant with each other (0.87-0.99)",
)

gate2 = None
if dmg:
    m, sem = dmg["d_uniform_mean"], dmg["d_uniform_sem"]
    resolvable = bool(m > 0 and sem < abs(m))
    rand_sd = dmg["set_damage"]["random_sd"]
    sig = {k: ((v - dmg["set_damage"]["random_mean"]) / rand_sd if rand_sd else None)
           for k, v in dmg["set_damage"].items() if k.startswith(("grad", "norm", "mass", "wanda", "probe"))}
    gate2 = dict(
        question="does the gradient's top 3 % cover the measured removal damage?",
        reading="cov_grad = sum of individual damages of the top-3 % rows / (nrow * mean damage of a uniform sample)",
        value=round(dmg["cov_grad"], 4),
        random_expectation=round(dmg["cov_random_expect"], 4),
        threshold_promising=0.40, threshold_dead=0.20,
        item=dmg["task"], n=dmg["n"], nrow=dmg["nrow"], nsel=dmg["nsel"], keep=dmg["keep"],
        base_loss=round(dmg["base_loss"], 6),
        grad_path_loss=round(dmg["grad_path_loss"], 6),
        noise_sd=dmg["noise_sd"],
        d_uniform_mean=m, d_uniform_sem=sem, d_uniform_n=dmg["d_uniform_n"],
        d_grad_mean=dmg["d_grad_mean"], d_grad_sem=dmg["d_grad_sem"], d_grad_n=dmg["d_grad_n"],
        d_grad_over_uniform=round(dmg["d_grad_over_uniform"], 4),
        joint_set_damage={k: (round(v, 6) if isinstance(v, float) else v) for k, v in dmg["set_damage"].items()},
        joint_set_over_random={k: round(v, 3) for k, v in dmg["set_over_random"].items()},
        joint_set_sigma_over_random={k: (round(v, 2) if v is not None else None) for k, v in sig.items()},
        damage_resolvable=resolvable,
        contradiction=("the additive reading says the gradient's top-3 % rows are individually BELOW average "
                       f"({dmg['d_grad_over_uniform']:.2f}x a uniform row, cov_grad {dmg['cov_grad']:.3f} < the "
                       f"{dmg['cov_random_expect']:.3f} random expectation), while removing the same set jointly "
                       f"costs {dmg['set_over_random']['grad']:.2f}x a random set "
                       f"({sig.get('grad', 0):.1f} sigma over 8 random sets). Per-row damage is not additive here; "
                       "the two readings point in opposite directions and neither is a contest score."),
        caveats=[
            "One item only (niah_single_1:0), and its loss is 0.368 nats: the context is nearly deterministic, so "
            "there is little headroom and every damage is small in absolute terms. Batch-to-batch noise is 0, so the "
            "numbers are exactly reproducible, but they are still one context.",
            "Per-row damage is not additive (notes/s2.md, declared deviation 1), so cov_grad and the joint "
            "set-over-random ratio answer different questions; both are reported.",
            "Position 0 is excluded from every sampled set: removing it leaves query 0 with no key in both code paths.",
            "The joint set reading uses 8 random 3 % sets; its sd is 0.029 against a mean of 0.082, so a 3.58x ratio "
            "is 7.4 sd, but 8 sets is a small sample.",
        ],
    )
    if not resolvable:
        gate2["warning"] = ("mean uniform damage is not distinguishable from zero (sem >= mean), so cov_grad is a "
                            "ratio of two small numbers and must not carry the verdict")

verdict_label, why = "UNCLEAR", ""
if rho_probe > 0.8:
    verdict_label = "DEAD"
    why = (f"a linear read of the hidden state, fitted to the gradient itself, reproduces the gradient ranking at "
           f"rho={rho_probe:.3f} > 0.8: the gradient is a hidden-state functional, i.e. KVzap's shape")
elif gate2 and gate2["damage_resolvable"]:
    cov = gate2["value"]
    if rho_probe < 0.5 and cov > 0.40:
        verdict_label = "PROMISING"
        why = f"rho(probe->grad)={rho_probe:.3f} < 0.5 and the gradient top 3 % covers {cov:.2f} of the damage"
    elif rho_probe < 0.5 and cov < 0.20:
        verdict_label = "DEAD"
        why = (f"not a hidden-state read (rho={rho_probe:.3f}) but the top 3 % covers only {cov:.2f} of the additive "
               "damage: the ranking is different and also not the one that matters")
    else:
        why = f"rho(probe->grad)={rho_probe:.3f}, cov_grad={cov:.3f}: between the pre-registered edges"
elif gate2 is None:
    why = f"rho(probe->grad)={rho_probe:.3f} < 0.5 (not a hidden-state read), damage phase did not finish"
else:
    why = (f"rho(probe->grad)={rho_probe:.3f} < 0.5 (not a hidden-state read), but the damage measurement is not "
           f"resolvable on this item (uniform mean {gate2['d_uniform_mean']:.2e} +- {gate2['d_uniform_sem']:.2e}), "
           "so the coverage half of the rule could not be applied")

# the gradient itself: does autograd's dL/dkv agree with a converged finite difference?
certification = None
fdp = os.environ.get("S2_FD", "out/s2/cpu/fd_check.json")
if os.path.isfile(fdp):
    fd = json.load(open(fdp))
    rows = [dict(kind=q["kind"], head=q["head"], token=q["token"], dim=q["dim"],
                 analytic=round(q["analytic"], 9), finite_diff=round(q["finite_diff"], 9),
                 rel_err=round(q["rel_err"], 4),
                 ratio=round(q["finite_diff"] / q["analytic"], 3) if q["analytic"] else None,
                 loss_delta=q["loss_delta"], fp32_noise_floor=q["fp32_noise_floor"]) for q in fd["probes"]]
    ratios = [r["ratio"] for r in rows if r["ratio"] is not None]
    certification = dict(
        question="is the analytic |dL/dkv| the derivative of the loss it claims to differentiate?",
        method=("central finite difference through the same forward, at the largest-|dL/dkv| entries, with eps "
                "swept from 1e-1 to 1e-3 (stable to 3 significant figures, so the difference is converged and not "
                "truncation or roundoff)"),
        eps=fd.get("eps"), ntok=128, entries=rows,
        ratios=sorted(ratios),
        passed=bool(all(abs(x - 1) < 0.1 for x in ratios)),
        finding=("FAILED: autograd's gradient is 1.18x to 5.33x smaller than the converged finite difference on all "
                 "four probes, i.e. it is a partial gradient, not dL/dkv. Reproduced with sdpa and with a fully "
                 "explicit matmul+softmax attention, so it is not an sdpa backward bug. The detached leaf is bitwise "
                 "identical to the key the forward uses (max |diff| = 0.0), and the ablation path reproduces the loss "
                 "to 3e-8, so the two paths are the same function."),
        consequence=("every |dL/dkv| number in this report, including the ranking behind gate 2 and the rho in "
                     "gate 1, is a ranking of this uncertified quantity"),
        not_explained_by=["sdpa backward (fails identically with explicit attention)",
                          "GQA/repeat_kv (isolated tests pass at 512 tokens)",
                          "a wrong tensor (leaf == forward key, max diff 0.0)",
                          "noise (batch sd 0.0; FD stable over 3 decades of eps)"],
    )

out = dict(
    id="sc2_gradient",
    agent="ds-SC2",
    date="2026-12-13",
    branch="research/ds-latent",
    question="is |dL/dKV| a new KV eviction axis, or a re-derivation of a signal the team already has?",
    gpu_used=0,
    wall_s=r.get("wall_s"),
    setup=dict(model=r["model"], revision=r["revision"], ntok=r["ntok"], abl_layer=r["abl_layer"], keep=r["keep"],
               nlayers=r["nlayers"], n_kv_heads=r["nheads"], n_threads=r["n_threads"],
               items=[it["task"] for it in items], device="cpu",
               gradient="K/V detached to leaves inside the attention function, one backward on the mean "
                        "next-token cross-entropy over the 512 context tokens",
               damage="row (head, token) removed at layer 0 by an additive -1e9 mask column, full 28-layer forward, "
                      "damage = loss - loss(all rows kept)"),
    gate_1_same_signal=gate1,
    cheap_baselines=bl,
    gradient_certification=certification,
    gate_2_damage_coverage=gate2,
    verdict=dict(
        label=verdict_label,
        scope="the pre-registered rule, applied to this implementation",
        why=why,
        rules={"DEAD": "rho(probe->grad) > 0.8, or rho < 0.5 with cov_grad < 0.20",
               "PROMISING": "rho < 0.5 and cov_grad > 0.40"},
        contradictions=[
            ("the gradient is not certified: autograd is 1.18-5.33x below the converged finite difference, so this "
             "DEAD is a statement about a broken quantity, not about the idea"),
            ("the joint-set reading points the other way: removing the gradient's top 3 % at once costs "
             f"{gate2['joint_set_over_random']['grad']:.2f}x a random set ({gate2['joint_set_sigma_over_random']['grad']:.1f} "
             "sigma) while the additive reading puts those same rows below average") if gate2 else "damage phase missing",
        ],
        do_not_do="do not spend the 6 SU on this. Nothing here supports it, and the gradient it would compute is the "
                  "same uncertified one.",
    ),
    what_this_does_not_show=[
        "Nothing here is a claim about Qwen3-8B. The model is Qwen3-0.6B (28 layers, 8 KV heads) because 3060 had "
        "17 GB free and 9.8 GB of swap already in use.",
        "One layer (0) of 28, one measured item of three. Layer 0 is the layer the brief named, and it is also the "
        "least informative layer for a KV cache: its rows are the least contextualised.",
        "cov_grad is an additive-coverage statistic on a single nearly-deterministic context; it is not a contest "
        "score and not a performance P.",
        "The cost of the backward pass at 16k x 36 layers is not measured here. compress() has no compute budget in "
        "the rules, but the 60 s per item limit is real and this says nothing about it.",
        "The KVzap comparison is a form-matched refit, not the shipped nvidia probe, which has no Qwen3-0.6B variant.",
    ],
)
out["next_step"] = dict(
    what="CPU only, no GPU: find why autograd's dL/dkv is a partial gradient, then repeat gate 2 on a high-loss "
         "context (qa_1, loss 3.03) and on layers 0/18/35",
    why="gate 1 says the ranking is not a linear hidden-state read (rho 0.377) and the joint-set damage is 3.58x "
        "random, but the quantity being ranked is not the derivative it claims to be, so neither number can be used",
    est_cost_su=0,
    leads=["a stop-gradient or a fused kernel somewhere in the model graph: the 28 attention calls are all accounted "
            "for, but the kernels package wraps Qwen3Attention.forward (site-packages/kernels/_internals/layer/layer.py:616)",
           "compare dL/dhidden at layer 0 against the same finite difference: if that also disagrees, the cut is "
           "downstream of attention, not in the k path"],
)

os.makedirs(os.path.dirname(DST), exist_ok=True)
json.dump(out, open(DST, "w"), indent=1)
print(f"wrote {DST}: {verdict_label} - {why}")
