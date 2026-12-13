"""Fit c24 predictor assets on the six WikiText calibration windows."""
import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import dpcm_probe as probe


@torch.inference_mode()
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--klt", type=Path, required=True)
    parser.add_argument("--kvzap", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--order", choices=("VK", "KV"), default="VK", help="first kind decoded, then second")
    parser.add_argument("--layers", choices=("both", "independent", "previous"), default="both")
    parser.add_argument("--expect-sha256", help="verify a single fit against the frozen probe predictor")
    args = parser.parse_args(argv)
    if args.expect_sha256 and args.layers == "both":
        parser.error("--expect-sha256 requires one layer variant")
    segments, var, _, _ = probe.collect_wikitext(args.klt, args.kvzap, 6, False, time.monotonic())
    bundle = dict(klt_sha256=probe.sha256(args.klt), kvzap_sha256=probe.sha256(args.kvzap), variants={})
    for mode in (("independent", "previous") if args.layers == "both" else (args.layers,)):
        pred, sizes = probe.fit_joint(segments, var, args.order, mode == "previous")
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
