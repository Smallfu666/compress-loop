"""Fit predictor weights, residual-scale heads or fixed tables on six WikiText calibration windows."""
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
    args = parser.parse_args(argv)
    if args.ctx_scale and (args.ctx_from or args.order != "VK"):
        parser.error("--ctx-scale requires a VK weight fit")
    if args.expect_sha256 and args.layers == "both" and not args.ctx_from:
        parser.error("--expect-sha256 requires one layer variant")
    bundle = dict(klt_sha256=probe.sha256(args.klt), kvzap_sha256=probe.sha256(args.kvzap), variants={})
    if args.ctx_from:
        if args.layers == "previous" or args.order != "VK":
            parser.error("--ctx-from requires the VK independent predictor")
        if args.out.resolve() == args.ctx_from.resolve():
            parser.error("choose a separate output file for the fitted tables")
        original = torch.load(args.ctx_from, map_location="cpu", weights_only=True)
        if any(original[k] != bundle[k] for k in ("klt_sha256", "kvzap_sha256")):
            parser.error("ctx fit requires the predictor's original KLT and KVzap assets")
        pred = original["variants"]["independent"]
        if args.expect_sha256 and probe.pred_digest(pred) != args.expect_sha256:
            parser.error("ctx predictor does not match the expected digest")
    segments, var, _, _ = probe.collect_wikitext(args.klt, args.kvzap, 6, False, time.monotonic())
    if args.ctx_from:
        freq = fit_ctx_tables(segments, var, pred)
        torch.save(dict(original, ctx_freq=freq), args.out)
        print(f"fixed ctx tables: {freq.nbytes} bytes, predictor sha256={probe.pred_digest(pred)}", flush=True)
        return
    for mode in (("independent", "previous") if args.layers == "both" else (args.layers,)):
        pred, sizes = probe.fit_joint(segments, var, args.order, mode == "previous")
        if args.ctx_scale:
            pred["ctx_scale"] = fit_ctx_scale(segments, var, pred)
            print(f"{mode} residual-scale weights: {sum(t.nbytes for t in pred['ctx_scale'].values())} bytes")
        for key in ("cols", "weights"):
            pred[key] = {k: t.cpu() for k, t in pred[key].items()}
        digest = probe.pred_digest(pred)
        if args.expect_sha256 and digest != args.expect_sha256:
            raise ValueError(f"refitted {mode} sha256={digest} differs from the scored predictor")
        bundle["variants"][mode] = pred
        print(f"{args.order} {mode}: K/V weight bytes={sizes}, sha256={digest}", flush=True)
    torch.save(bundle, args.out)


if __name__ == "__main__":
    main()
