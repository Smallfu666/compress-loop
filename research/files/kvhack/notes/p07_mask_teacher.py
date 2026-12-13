"""P07 CPU diagnostic: the P06 evaluator with a same-mask teacher, so quantization error is scored apart from
eviction error.

Everything P06 builds is reused unchanged (model, context, mask, quantizer, real decode, candidates, budget fit,
segments, replay). Two changes:
- The teacher for fit and gate is the same mask with unquantized rows; the full cache is only reported.
- The first prediction of every segment (made from the shared prompt alone) is identical across segments, so it is
  dropped from every KL here.
The old decision (full-cache teacher, same row drop) is computed alongside for comparison.

Run: python kvhack/notes/p07_mask_teacher.py. Tests: pytest kvhack/notes/test_p07_mask_teacher.py.
Tiny random models and synthetic tokens only; not contest scores.
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p06_kl_eval as p  # noqa: E402

SPLITS = ("fit", "gate", "held")


def decide(report, key):
    """Lowest fit KL against `key`'s teacher; kept only if it also beats uniform on the gate segments."""
    pick = min(report, key=lambda c: report[c][key]["fit"])
    accept = report[pick][key]["gate"] < report["uniform"][key]["gate"]
    return pick, accept, pick if accept else "uniform"


@torch.no_grad()
def evaluate(model, ids, *, keep=0.25, tail=16, base=1.0, length=8, count=40, held_seg=None, first=1):
    kv, scores = p.prefill(model, ids)
    L, H, n = scores.shape
    mask = p.keep_mask(scores, keep, tail)
    starts = p.segments(n, length, count)
    seg = torch.stack([ids[0, s:s + length] for s in starts])
    group = torch.arange(count) % 5
    parts = dict(fit=group < 3, gate=group == 3, held=group == 4)
    if held_seg is not None:
        seg = torch.where(parts["held"][:, None], held_seg, seg)
    prompt = p.prompt_ids(model)
    teachers = dict(full=p.replay(model, kv, None, seg, n, prompt)[:, first:],
                    mask=p.replay(model, kv, mask, seg, n, prompt)[:, first:])
    budget = p.payload_bits(p.encode(model, kv, mask, torch.full((L, H, 2), base)))
    report = {}
    for name, rel in p.candidates(L, H).items():
        g, payload, bits = p.fit_budget(model, kv, mask, rel, base, budget)
        student = p.replay(model, p.decode(model, payload), mask, seg, n, prompt)[:, first:]
        report[name] = dict(g=g, bits=bits)
        for key, teacher in teachers.items():
            per = p.kl(teacher, student)
            report[name][key] = {s: float(per[m].mean()) for s, m in parts.items()}
    names = list(report)
    rho = p.spearman(torch.tensor([report[c]["mask"]["fit"] for c in names]),
                     torch.tensor([report[c]["mask"]["held"] for c in names]))
    return dict(report=report, new=decide(report, "mask"), old=decide(report, "full"), budget=budget, rho=rho,
                kv=kv, mask=mask, seg=seg, n=n, first=first)


def checks(model, res):
    """Same teacher gives zero, known damage and coarser steps raise the same-mask KL."""
    kv, mask, seg, n, first = res["kv"], res["mask"], res["seg"], res["n"], res["first"]
    L, H, _ = mask.shape
    prompt = p.prompt_ids(model)
    run = lambda kv_s, m: p.replay(model, kv_s, m, seg, n, prompt)[:, first:]  # noqa: E731
    teacher, full = run(kv, mask), run(kv, None)
    out = {"same_teacher": float(p.kl(teacher, run(kv, mask)).abs().max()),
           "full_uncompressed": float(p.kl(full, run(kv, torch.ones_like(mask))).abs().max())}
    for f in (0.25, 1.0, 4.0):
        out[f"step{f}"] = float(p.kl(teacher, run(p.decode(model, p.encode(model, kv, mask, torch.full(
            (L, H, 2), f))), mask)).mean())
    damaged = p.decode(model, p.encode(model, kv, mask, torch.ones(L, H, 2)))
    damaged[0][1].zero_()
    out["v0_zeroed"] = float(p.kl(teacher, run(damaged, mask)).mean())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--first-seed", type=int, default=1)
    ap.add_argument("--n", type=int, default=384)
    args = ap.parse_args(argv)
    ok = dict(a=True, b=True, c=True, d=True)
    rhos, pooled = [], {k: {"uniform": 0.0, "new": 0.0, "old": 0.0} for k in ("mask", "full")}
    for seed in range(args.first_seed, args.first_seed + args.seeds):
        model = p.build_tiny(seed)
        ids = p.synthetic_context(model.config.vocab_size, args.n, seed)
        res = evaluate(model, ids)
        noise = torch.randint(0, model.config.vocab_size - 4, res["seg"].shape,
                              generator=torch.Generator().manual_seed(1000 + seed))
        moved = evaluate(model, ids, held_seg=noise)
        chk = checks(model, res)
        rep, budget = res["report"], res["budget"]
        spread = max(abs(r["bits"] / budget - 1) for r in rep.values())
        ok["a"] &= chk["same_teacher"] <= 1e-9 and chk["full_uncompressed"] <= 1e-9
        ok["b"] &= chk["step0.25"] < chk["step1.0"] < chk["step4.0"] and chk["v0_zeroed"] > chk["step1.0"]
        ok["c"] &= moved["new"][:2] == res["new"][:2]
        ok["d"] &= spread <= 5e-3
        rhos.append(res["rho"])
        print(f"seed {seed}: budget {budget / 8:.0f} B, bit mismatch {spread:.4%}, rho(fit, held | mask) "
              f"{res['rho']:.3f}")
        print("  checks", {k: f"{v:.3e}" for k, v in chk.items()})
        print(f"  new decision (mask teacher) {res['new']}, held-perturbed {moved['new']}; old decision (full "
              f"teacher) {res['old']}")
        for name, r in rep.items():
            print(f"  {name:8s} g={r['g']:.3f} " + " ".join(f"{key} " + "/".join(f"{r[key][s]:.4e}" for s in SPLITS)
                                                      for key in ("mask", "full")))
        for key in ("mask", "full"):
            row = {"uniform": rep["uniform"][key]["held"], "new": rep[res["new"][2]][key]["held"],
                   "old": rep[res["old"][2]][key]["held"]}
            for k, v in row.items():
                pooled[key][k] += v
            print(f"  held KL vs {key:4s} teacher: uniform {row['uniform']:.4e}, new {row['new']:.4e}, "
                  f"old {row['old']:.4e}")
    median = sorted(rhos)[len(rhos) // 2]
    for key in ("mask", "full"):
        u = pooled[key]["uniform"]
        print(f"pooled held KL vs {key} teacher: uniform {u:.4e}, new {pooled[key]['new']:.4e} "
              f"({pooled[key]['new'] / u - 1:+.2%}), old {pooled[key]['old']:.4e} ({pooled[key]['old'] / u - 1:+.2%})")
    checks_pass = all(ok.values()) and median >= 0.5
    expand = checks_pass and pooled["full"]["new"] < pooled["full"]["uniform"]
    print(f"criteria a-d {ok}, e median rho {median:.3f} -> self-checks {'pass' if checks_pass else 'FAIL'}")
    print("may expand" if expand else "cannot expand: no GPU")


if __name__ == "__main__":
    main()
