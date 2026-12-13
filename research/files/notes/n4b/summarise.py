"""Turn the three raw files into the equal-assets table that decides N4b."""
import json, os
import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
raw = json.load(open(f"{OUT}/n4b_raw.json"))
fair = json.load(open(f"{OUT}/n4b_fair.json"))
pure = json.load(open(f"{OUT}/n4b_pure.json"))
B = ["L0K", "L0V", "L18K", "L18V", "L35K", "L35V"]
mean = lambda xs: float(np.mean(xs))

lin = {}          # (bits, r) -> (bytes, mean val, mean test)
for r in (8, 16, 32, 64, 128, 192, 256, 384, 512, 768, 1024):
    lin[("int8", r)] = (1024 * r,
                        mean([raw[b]["lin"][str(r)]["val"] for b in B]),
                        mean([raw[b]["lin"][str(r)]["test"] for b in B]))
for r in (128, 256, 512):
    q = fair[B[0]]["q4"][str(r)]
    lin[("q4g32", r)] = (q["q4_g32_bytes"],
                         mean([fair[b]["q4"][str(r)]["q4_g32"] for b in B]), None)

arms = {}
# nonlinearity as a correction on top of LIN-256
for h in (204, 512, 1024):
    arms[f"mlp_h{h}@256"] = (fair[B[0]]["mlp"][f"h{h}"]["bytes"],
                             mean([fair[b]["mlp"][f"h{h}"]["val"] for b in B]),
                             mean([fair[b]["mlp"][f"h{h}"]["test"] for b in B]), "nonlinear")
# pure factorised nonlinear decoder, no linear skip
for h in (204, 512, 1024):
    for tag in ("tanh", "relu", "sq"):
        k = f"{tag}_h{h}"
        arms[f"pure_{k}"] = (pure[B[0]]["pure"][k]["bytes"],
                             mean([pure[b]["pure"][k]["val"] for b in B]), None, "nonlinear")
# per-coordinate nonlinearity at exactly the linear parameter count
for tag in ("sq", "cube", "relu", "sgnsqrt", "cat_sq"):
    e = fair[B[0]]["ew"][f"{tag}@256"]
    arms[f"ew_{tag}@256"] = (e["bytes"], mean([fair[b]["ew"][f"{tag}@256"]["val"] for b in B]), None, "nonlinear")
# random features on top of LIN-256, closed form
for K in (64, 256, 1024):
    for tag in ("tanh", "sq"):
        k = f"{tag}K{K}@256"
        arms[f"rf_{k}"] = (raw[B[0]]["rf"][k]["bytes"], mean([raw[b]["rf"][k]["val"] for b in B]), None, "nonlinear")

# rank-equivalent of an arm = the linear rank whose mean val residual it matches (log-interp)
grid = sorted([(v[1], v[0], r) for (bits, r), v in lin.items() if bits == "int8"])


def rank_equiv(v):
    for i in range(len(grid) - 1):
        a, b = grid[i], grid[i + 1]
        if a[0] <= v <= b[0]:
            t = (np.log(v) - np.log(a[0])) / (np.log(b[0]) - np.log(a[0]))
            return a[2] + t * (b[2] - a[2])
    return float("nan")


rows = []
for k, (nb, val, te, cls) in sorted(arms.items(), key=lambda kv: kv[1][1]):
    re_ = rank_equiv(val)
    rows.append({"arm": k, "bytes": nb, "MB": round(nb / 2 ** 20, 3),
                 "val": round(val, 4), "test": None if te is None else round(te, 4),
                 "rank_equiv": None if np.isnan(re_) else round(re_, 0),
                 "linear_bytes_at_that_rank": None if np.isnan(re_) else int(1024 * re_),
                 "assets_multiplier_vs_linear": None if np.isnan(re_) else round(nb / (1024 * re_), 2)})
linrows = [{"bits": b, "rank": r, "bytes": v[0], "MB": round(v[0] / 2 ** 20, 3),
            "val": round(v[1], 4), "test": None if v[2] is None else round(v[2], 4)}
           for (b, r), v in sorted(lin.items(), key=lambda kv: kv[1][0])]

# the two headline tables
anchor = lin[("int8", 256)]
best_nl = rows[0]
best_lin_at_best_nl = min(((v[1], v[0], f"{b}r{r}") for (b, r), v in lin.items() if v[0] <= best_nl["bytes"]))
at_anchor_budget = min(((v[1], v[0], f"{b}r{r}") for (b, r), v in lin.items() if v[0] <= anchor[0]))
fixed_rank_gain_test = {}
for h in (204, 1024):
    fixed_rank_gain_test[f"h{h}"] = mean(
        [(fair[b]["mlp"][f"h{h}"]["test"] - raw[b]["lin"]["256"]["test"]) / raw[b]["lin"]["256"]["test"] for b in B])
fixed_rank_gain_val = {}
for h in (204, 1024):
    fixed_rank_gain_val[f"h{h}"] = mean(
        [(fair[b]["mlp"][f"h{h}"]["val"] - raw[b]["lin"]["256"]["val"]) / raw[b]["lin"]["256"]["val"] for b in B])
summary = {
    "anchor": {"arm": "LIN int8 rank 256", "bytes": anchor[0], "MB": round(anchor[0] / 2 ** 20, 3),
               "val": round(anchor[1], 4), "test": round(anchor[2], 4),
               "brief_anchor": 0.0419, "note": "brief's 0.0419 is L18K only; measured L18K here = 0.0462 "
                                              "(same coordinate, val split; the 10% gap is the split)"},
    "best_nonlinear": best_nl,
    "best_linear_at_or_below_that_budget": {"residual": round(best_lin_at_best_nl[0], 4),
                                            "bytes": best_lin_at_best_nl[1], "arm": best_lin_at_best_nl[2]},
    "nonlinear_over_linear_at_equal_bytes": round(best_nl["val"] / best_lin_at_best_nl[0], 2),
    "best_linear_within_the_anchor_budget": {"residual": round(at_anchor_budget[0], 4),
                                             "bytes": at_anchor_budget[1], "arm": at_anchor_budget[2]},
    "fixed_rank_256_nonlinear_gain_vs_linear": {"val_mean": {k: round(v, 4) for k, v in fixed_rank_gain_val.items()},
                                                "test_mean": {k: round(v, 4) for k, v in fixed_rank_gain_test.items()}},
    "per_block_test_gain_h204": {b: round((fair[b]["mlp"]["h204"]["test"] - raw[b]["lin"]["256"]["test"])
                                          / raw[b]["lin"]["256"]["test"], 4) for b in B},
    "per_block_test_gain_h1024": {b: round((fair[b]["mlp"]["h1024"]["test"] - raw[b]["lin"]["256"]["test"])
                                           / raw[b]["lin"]["256"]["test"], 4) for b in B},
    "shared_trunk": {k: {"mean_val_shared": round(raw[k]["mean_val"], 4),
                         "mean_val_per_layer_r256": round(raw[k]["own_mean_val"], 4),
                         "bytes_all_36_layers": raw[k]["bytes_total_all_layers"]}
                     for k in ("shared_K_256", "shared_V_256", "shared_K_512", "shared_V_512")},
    "four_bit": {f"{b}r{r}": {"int8_val": fair[B[0]]["q4"][str(r)]["int8"],
                              "q4g32_val": fair[B[0]]["q4"][str(r)]["q4_g32"]} for b in ["x"] for r in (256, 512)},
    "rows": rows, "linear": linrows,
}
with open(f"{OUT}/n4b_summary.json", "w") as f:
    json.dump(summary, f, indent=1)
print(json.dumps({k: v for k, v in summary.items() if k not in ("rows", "linear")}, indent=1))
print()
print(f"{'arm':>22} {'KB':>7} {'val':>7} {'test':>7} {'req':>6} {'xassets':>8}")
for r in rows:
    print(f"{r['arm']:>22} {r['bytes']/1e3:7.0f} {r['val']:7.4f} {str(r['test']):>7} {str(r['rank_equiv']):>6} {str(r['assets_multiplier_vs_linear']):>8}")
