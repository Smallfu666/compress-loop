"""Fit predictors, temporal and scale weights, or fixed tables on six WikiText calibration windows."""
import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import dpcm_probe as probe
from solutions import v10


def fit_ctx_tables(segments, var, pred):
    if (pred["order"], pred["previous"], v10.CTX_U_BUCKETS, v10.CTX_SCALE_BUCKETS) != ("VK", False, 8, 1):
        raise ValueError("fixed ctx tables require VK independent weights and the original eight buckets")
    pred = dict(pred, cols={k: t.to(var.device) for k, t in pred["cols"].items()},
                weights={k: w.to(var.device, torch.float64) for k, w in pred["weights"].items()})
    counts = torch.zeros(v10.CTX_GROUPS, v10.CTX_SYMBOLS, dtype=torch.int64, device=var.device)
    for seg in segments:
        state = v10.PredState(seg.length, pred)
        for l, layer in enumerate(seg.layers):
            state.layer(l)
            for j in (1, 0):
                for h, row in enumerate(layer):
                    key = (l, j, h)
                    grid = probe.Grid(row.y[j], row.pos, seg.length, var[key], j, probe.STEPS[j])
                    ctx = state.contexts(key, row.pos, grid.width[:, 0], grid.y.shape[1])
                    group = grid.group // 256 + 25 * j
                    q = grid.q.short()
                    counts += v10._ctx_counts(q[grid.live], (group * v10.CTX_BUCKETS + ctx)[grid.live])
                    state.remember(key, row.pos, q.float() * grid.width)
    return v10._ctx_freq(counts, True).cpu()


def fit_ctx_scale(segments, var, pred):
    states = [v10.PredState(seg.length, pred) for seg in segments]
    scales = {}
    for l in range(var.shape[0]):
        for state in states:
            state.layer(l)
        for j in (1, 0):
            for h in range(var.shape[2]):
                key = (l, j, h)
                cols = pred["cols"][key]
                gram = torch.zeros(2, 2, dtype=torch.float64, device=var.device)
                cross = gram.new_zeros(2, len(cols))
                w = pred["weights"][key].double() if key in pred["weights"] else None
                for seg, state in zip(segments, states):
                    row = seg.layers[l][h]
                    grid = probe.Grid(row.y[j], row.pos, seg.length, var[key], j, probe.STEPS[j])
                    if w is not None:
                        x, present = state.features(key, row.pos, with_presence=True)
                        x = x[present].double()
                        strength = v10._ctx_strength(x)
                        design = torch.cat((torch.ones_like(strength), strength), dim=1)
                        error = (row.y[j][present].index_select(1, cols).double() - x @ w).abs()
                        gram += design.T @ design
                        cross += design.T @ error
                    state.remember(key, row.pos, grid.q.short().float() * grid.width)
                if w is not None:
                    penalty = gram.diagonal().mean().clamp_min(1e-12) * probe.RIDGE
                    gram.diagonal().add_(penalty)
                    scales[key] = torch.linalg.solve(gram, cross).half().cpu().contiguous()
    return scales


def fit_ctx_temporal(segments, var, pred, method):
    pred = dict(pred, cols={k: t.to(var.device) for k, t in pred["cols"].items()},
                weights={k: w.to(var.device, torch.float64) for k, w in pred["weights"].items()})
    states = [v10.PredState(seg.length, pred) for seg in segments]
    layers, _, heads, dim = var.shape
    fitted = torch.empty(layers, 2, heads, 2, 2, dim, device=var.device, dtype=torch.float16)
    for l in range(layers):
        for state in states:
            state.layer(l)
        for j in (1, 0):
            for h in range(heads):
                key = (l, j, h)
                sums = torch.zeros(2, dim, 3, 3, device=var.device, dtype=torch.float64)
                for seg, state in zip(segments, states):
                    row = seg.layers[l][h]
                    grid = probe.Grid(row.y[j], row.pos, seg.length, var[key], j, probe.STEPS[j])
                    same = torch.zeros_like(grid.base, dtype=torch.float64)
                    p, present, _ = state.ctx_prediction(key, row.pos)
                    if p is not None:
                        same.index_copy_(1, pred["cols"][key], p.masked_fill_(~present[:, None], 0))
                    for gap in (1, 2):
                        stride = 2 * gap
                        if len(row.pos) <= stride:
                            continue
                        target = slice(gap, -gap, stride)
                        mean = (grid.base[:-stride:stride].double() + grid.base[stride::stride]) * 0.5
                        # Regress in target step units, and give omitted targets zero weight.
                        xyz = torch.stack((mean, same[target], grid.y[target]), dim=-1)
                        xyz *= (grid.live[target] / grid.width[target]).unsqueeze(-1)
                        xyz = xyz.transpose(0, 1)
                        sums[gap - 1] += xyz.mT @ xyz
                    state.remember(key, row.pos, grid.base)
                gram, cross = sums[..., :2, :2], sums[..., :2, 2]
                ridge = gram.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-12) * probe.RIDGE
                if method == "blend":
                    # y - p = a * (mean - p), with the convex weight anchored at zero.
                    diff2 = gram[..., 0, 0] + gram[..., 1, 1] - 2 * gram[..., 0, 1]
                    rhs = cross[..., 0] - cross[..., 1] - gram[..., 0, 1] + gram[..., 1, 1]
                    a = (rhs / (diff2.clamp_min(0) + ridge)).clamp_(0, 1)
                    weights = torch.stack((a, 1 - a), dim=-1)
                else:
                    gram.diagonal(dim1=-2, dim2=-1).add_(ridge[..., None])
                    weights = torch.linalg.solve(gram, cross.unsqueeze(-1)).squeeze(-1)
                fitted[key] = weights.transpose(-1, -2)
    return fitted.cpu()


@torch.inference_mode()
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--klt", type=Path, required=True)
    parser.add_argument("--kvzap", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--order", choices=("VK", "KV"), default="VK", help="first kind decoded, then second")
    parser.add_argument("--layers", choices=("both", "independent", "previous"), default="both")
    parser.add_argument("--expect-sha256", help="verify a single fit against the frozen probe predictor")
    parser.add_argument("--ctx-from", type=Path, help="reuse this predictor and fit only fixed ctx tables")
    parser.add_argument("--ctx-scale", action="store_true", help="also fit absolute residuals on decoded ctx inputs")
    parser.add_argument("--ctx-temporal", choices=("blend", "linear"), help="fit temporal ctx weights for both gaps")
    parser.add_argument("--temporal-from", type=Path, help="freeze the base predictor from this bundle for --ctx-temporal")
    args = parser.parse_args(argv)
    if args.ctx_scale and (args.ctx_from or args.temporal_from or args.order != "VK"):
        parser.error("--ctx-scale requires a VK weight fit")
    if args.ctx_temporal and (args.ctx_from or args.order != "VK"):
        parser.error("--ctx-temporal requires a VK predictor")
    if args.temporal_from and not args.ctx_temporal:
        parser.error("--temporal-from requires --ctx-temporal")
    if args.expect_sha256 and args.layers == "both" and not args.ctx_from:
        parser.error("--expect-sha256 requires one layer variant")
    bundle = dict(klt_sha256=probe.sha256(args.klt), kvzap_sha256=probe.sha256(args.kvzap), variants={})
    source = args.ctx_from or args.temporal_from
    if source:
        if args.out.resolve() == source.resolve():
            parser.error("choose a separate output file for the new fit")
        original = torch.load(source, map_location="cpu", weights_only=True)
        if any(original[k] != bundle[k] for k in ("klt_sha256", "kvzap_sha256")):
            parser.error("ctx fit requires the predictor's original KLT and KVzap assets")
        if "ctx_freq" in original:
            bundle["ctx_freq"] = original["ctx_freq"]
    modes = ("independent", "previous") if args.layers == "both" else (args.layers,)
    if args.temporal_from and any(mode not in original["variants"] or original["variants"][mode]["order"] != "VK"
                                  or original["variants"][mode]["previous"] != (mode == "previous") for mode in modes):
        parser.error("--temporal-from needs the requested VK layer variant(s)")
    if args.ctx_from:
        if args.layers == "previous" or args.order != "VK":
            parser.error("--ctx-from requires the VK independent predictor")
        pred = original["variants"]["independent"]
        if args.expect_sha256 and probe.pred_digest(pred) != args.expect_sha256:
            parser.error("ctx predictor does not match the expected digest")
    segments, var, _, _ = probe.collect_wikitext(args.klt, args.kvzap, 6, False, time.monotonic())
    if args.ctx_from:
        freq = fit_ctx_tables(segments, var, pred)
        torch.save(dict(original, ctx_freq=freq), args.out)
        print(f"fixed ctx tables: {freq.nbytes} bytes, predictor sha256={probe.pred_digest(pred)}", flush=True)
        return
    for mode in modes:
        if args.temporal_from:
            pred = dict(original["variants"][mode])
            description = "reused base predictor"
        else:
            pred, sizes = probe.fit_joint(segments, var, args.order, mode == "previous")
            description = f"K/V weight bytes={sizes}"
        if args.ctx_scale:
            pred["ctx_scale"] = fit_ctx_scale(segments, var, pred)
            print(f"{mode} residual-scale weights: {sum(t.nbytes for t in pred['ctx_scale'].values())} bytes")
        if args.ctx_temporal:
            pred["ctx_temporal"] = fit_ctx_temporal(segments, var, pred, args.ctx_temporal)
            print(f"{mode} temporal {args.ctx_temporal} weights: {pred['ctx_temporal'].nbytes} bytes")
        for key in ("cols", "weights"):
            pred[key] = {k: t.cpu() for k, t in pred[key].items()}
        digest = probe.pred_digest(pred)
        if args.expect_sha256 and digest != args.expect_sha256:
            raise ValueError(f"refitted {mode} sha256={digest} differs from the scored predictor")
        bundle["variants"][mode] = pred
        print(f"{args.order} {mode}: {description}, sha256={digest}", flush=True)
    torch.save(bundle, args.out)


if __name__ == "__main__":
    main()
