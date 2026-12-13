"""CPU-only generic-KV operating-point probe for the preregistered r1b/574 experiment.

This never loads a model, answers, evaluation items, or network resources. It derives a layer-subset v10 asset,
injects deterministic content-independent scores, and measures genuine serialized v10 round trips.
"""
import argparse
import gc
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "solutions"))
from solutions import v10  # noqa: E402

CAPTURE = Path(os.environ.get("KVH_CAPTURE_ROOT", "captures"))
SEED = 57420261212
EXPECTED = {
    "generic4k.pt": "777f947bdb7cdb3745c79714ca14ec8edb2521e042ebd582bb1787993e6d00d0",
    "generic16k.pt": "c099052b4c2b5603ae3d697e8045414367840466abfd5d3370d09491a05600af",
    "klt_v1.pt": "a3fda41b5e955e1f713ae4e9b129c21053ef40ef4a1dc38467908ef3b292a974",
    "assets_kvzap.pt": "165f42f7f02cd68a6705918f3f7cbced883a78b4a48939eb1401334fabbdd895",
}
ARMS = {
    "parent_k20v20": (2.0, 2.0, "0"),
    "k16v20_krow": (1.6, 2.0, "row"),
    "k18v18_krow": (1.8, 1.8, "row"),
    "k16v18_krow": (1.6, 1.8, "row"),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tensor_bytes(x):
    if isinstance(x, torch.Tensor):
        return x.numel() * x.element_size()
    if isinstance(x, dict):
        return sum(tensor_bytes(v) for v in x.values())
    if isinstance(x, (tuple, list)):
        return sum(tensor_bytes(v) for v in x)
    return 0


@torch.inference_mode()
def make_asset(layer_ids, destination):
    store = torch.load(CAPTURE / "klt_v1.pt", map_location="cpu", weights_only=True)
    basis, var = store["head_all"]
    index = torch.tensor(layer_ids)
    basis = basis[index].float()
    scale = basis.abs().amax(-2, keepdim=True).clamp_min(1e-30) / 127
    q = (basis / scale).round().clamp(-127, 127).to(torch.int8)
    scorer = torch.load(CAPTURE / "assets_kvzap.pt", map_location="cpu", weights_only=True)
    asset = dict(w=scorer["w"][index], b=scorer["b"][index], q=q,
                 scale=scale.squeeze(-2), var=var[index].float(), unit="head")
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(asset, destination)
    return dict(path=str(destination), bytes=destination.stat().st_size, sha256=sha256(destination))


def set_env(asset, arm):
    step_k, step_v, norm = ARMS[arm]
    values = dict(KVH_KEEP="0.2", KVH_STEP_K=str(step_k), KVH_STEP_V=str(step_v), KVH_TAILSTEP="0.5",
                  KVH_RND="0.5", KVH_SHRINK="0", KVH_ROWNORM="0", KVH_NORM_K=norm, KVH_NORM_V="0",
                  KVH_TIERS="", KVH_SCORE="kvzap", KVH_PRED="0", KVH_ASSETS=str(asset), KVH_LOG="")
    for key, value in values.items():
        os.environ[key] = value
    os.environ.pop("KVH_DUMP", None)


def fresh_compressor(asset, arm, packed=None):
    if packed is not None:
        return packed.KVCompressor(None, None)
    set_env(asset, arm)
    return v10.KVCompressor(None, None)


def blank_stats():
    return dict(rows=0, sse=0.0, reference=0.0, cosine_sum=0.0, norm_sse=0.0, norm_reference=0.0)


def add_rows(stats, original, decoded):
    original = original.float()
    decoded = decoded.float()
    stats["rows"] += original.shape[0]
    stats["sse"] += (decoded - original).square().sum(dtype=torch.float64).item()
    stats["reference"] += original.square().sum(dtype=torch.float64).item()
    on = original.norm(dim=-1)
    dn = decoded.norm(dim=-1)
    cosine = (original * decoded).sum(-1) / (on * dn).clamp_min(1e-20)
    stats["cosine_sum"] += (1 - cosine).sum(dtype=torch.float64).item()
    stats["norm_sse"] += (dn - on).square().sum(dtype=torch.float64).item()
    stats["norm_reference"] += on.square().sum(dtype=torch.float64).item()


def finish_stats(stats):
    out = dict(rows=stats["rows"])
    for prefix, numerator in (("relative_mse", "sse"), ("mean_cosine_distance", "cosine_sum"),
                              ("relative_norm_mse", "norm_sse")):
        denominator = stats["reference"] if prefix != "relative_norm_mse" else stats["norm_reference"]
        if prefix == "mean_cosine_distance":
            denominator = stats["rows"]
        out[prefix] = stats[numerator] / max(denominator, 1e-30)
    return out


@torch.inference_mode()
def measure(original, decoded, mask):
    stats = {kind: {part: blank_stats() for part in ("all", "body", "tail", "sink")}
             for kind in ("K", "V")}
    n = original[0][0].shape[2]
    for l, ((k, v), (rk, rv, _)) in enumerate(zip(original, decoded)):
        for h in range(k.shape[1]):
            positions = torch.cat([torch.arange(4), 4 + mask[l, h].nonzero().flatten()])
            compact = torch.arange(positions.numel())  # decompressed rows are compacted, not at original positions
            for j, (before, after) in enumerate(((k[0, h], rk[0, h]), (v[0, h], rv[0, h]))):
                kind = "K" if j == 0 else "V"
                for part, select in (
                    ("sink", positions < 4),
                    ("body", (positions >= 4) & (positions < n - 128)),
                    ("tail", positions >= n - 128),
                ):
                    add_rows(stats[kind][part], before[positions[select]], after[compact[select]])
                    if part != "sink":
                        add_rows(stats[kind]["all"], before[positions[select]], after[compact[select]])
    return {kind: {part: finish_stats(values) for part, values in parts.items()}
            for kind, parts in stats.items()}


@torch.inference_mode()
def run_arm(original, layer_ids, asset, arm, packed=None):
    compressor = fresh_compressor(asset, arm, packed)
    L, H, n = len(original), original[0][0].shape[1], original[0][0].shape[2]
    for local, original_layer in enumerate(layer_ids):
        generator = torch.Generator().manual_seed(SEED + original_layer)
        compressor.seen[local] = torch.rand(H, n, generator=generator)
    obj = compressor.compress(original, None, {})
    mask = v10.unpack_mask(obj["mask"], L * H, n - 4).view(L, H, n - 4).cpu()
    stream = io.BytesIO()
    with torch.inference_mode():
        torch.save(obj, stream)
    archive_bytes = stream.tell()
    archive_sha256 = hashlib.sha256(stream.getbuffer()).hexdigest()
    stream.seek(0)
    serialized = torch.load(stream, map_location="cpu", weights_only=True)
    decoded = fresh_compressor(asset, arm, packed).decompress(serialized)
    metrics = measure(original, decoded, mask)
    raw_bytes = 2 * L * H * n * original[0][0].shape[3] * 2
    result = dict(arm=arm, steps=list(ARMS[arm][:2]), k_norm=ARMS[arm][2], complete_layers=L,
                  complete_rows_per_layer=n, raw_bytes=raw_bytes, actual_artifact_bytes=archive_bytes,
                  recursive_tensor_bytes=tensor_bytes(obj), archive_sha256=archive_sha256,
                  ratio=raw_bytes / archive_bytes, mask_sha256=hashlib.sha256(mask.numpy().tobytes()).hexdigest(),
                  norm_payload_bytes=tensor_bytes(obj.get("norm")), metrics=metrics)
    del compressor, obj, serialized, decoded, mask
    gc.collect()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--length", type=int, choices=(4096, 16384), required=True)
    parser.add_argument("--layers", default="0,11,23,35")
    parser.add_argument("--arms", nargs="+", choices=tuple(ARMS), default=list(ARMS))
    parser.add_argument("--asset", type=Path, required=True)
    parser.add_argument("--capture-root", type=Path, default=CAPTURE,
                        help="generic public calibration directory; required unless supplied by KVH_CAPTURE_ROOT")
    parser.add_argument("--packed", type=Path, help="frozen directory with compress.py and assets.pt")
    args = parser.parse_args()
    CAPTURE = args.capture_root
    if not CAPTURE.is_absolute():
        CAPTURE = ROOT / CAPTURE
    parser.add_argument("--out", type=Path, required=True)
    torch.set_num_threads(min(16, os.cpu_count() or 1))
    torch.set_num_interop_threads(1)
    layer_ids = [int(x) for x in args.layers.split(",")]
    capture_name = f"generic{args.length // 1024}k.pt"
    hashes = {}
    for name in (capture_name, "klt_v1.pt", "assets_kvzap.pt"):
        digest = sha256(CAPTURE / name)
        if digest != EXPECTED[name]:
            raise RuntimeError(f"source hash mismatch: {name}")
        hashes[name] = digest
    capture = torch.load(CAPTURE / capture_name, map_location="cpu", weights_only=True, mmap=True)
    original = capture["layers"]
    if layer_ids != list(range(36)):
        original = [original[i] for i in layer_ids]
    packed = None
    if args.packed:
        if args.arms != ["k16v18_krow"] or layer_ids != list(range(36)):
            raise ValueError("the frozen primary requires exactly k16v18_krow and all 36 layers")
        spec = importlib.util.spec_from_file_location("r1b574_frozen", args.packed / "compress.py")
        packed = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(packed)
        asset_info = dict(path=str(args.asset), bytes=args.asset.stat().st_size, sha256=sha256(args.asset),
                          compress_path=str(args.packed / "compress.py"),
                          compress_sha256=sha256(args.packed / "compress.py"), frozen=True)
    else:
        asset_info = make_asset(layer_ids, args.asset)
    results = []
    for arm in args.arms:
        print(f"START {arm}", flush=True)
        result = run_arm(original, layer_ids, args.asset, arm, packed)
        results.append(result)
        print(json.dumps({k: result[k] for k in ("arm", "actual_artifact_bytes", "ratio")}), flush=True)
    masks = {r["mask_sha256"] for r in results}
    if len(masks) != 1:
        raise RuntimeError("arms did not use identical selection masks")
    report = dict(schema=1, proxy_only=True, independent_held_out=False, seed=SEED, layers=layer_ids,
                  context_length=args.length, model_revision=capture["model_revision"], source=capture["source"],
                  source_hashes=hashes, selection="seeded uniform scores; global keep .20; sink 4; forced tail 128",
                  asset=asset_info, arms=results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"WROTE {args.out}")


if __name__ == "__main__":
    main()
