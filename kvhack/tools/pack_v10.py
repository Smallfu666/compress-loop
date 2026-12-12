"""Pack v10 into the two files a submission may carry: compress.py and assets.pt.

Usage: python tools/pack_v10.py --klt klt_v1.pt --kvzap assets_kvzap.pt --unit layer --fit all \
           --out-dir out/v10 [--sens sens.pt] [--pred weights.pt [--pred-previous-layer]] [KVH_KEEP=0.2 ...]

For fixed ctx tables use a fit_pred.py --ctx-from bundle with --pred, KVH_PRED=ctx and KVH_CTX_TABLES=fixed.
For KVH_CTX_PASSES=2 or 3 use --pred with a fit_pred.py --ctx-temporal bundle.
KVH_VSHRINK prices V body changes in bits per squared coefficient error; zero disables it.

compress.py is solutions/v10.py with the rANS codec inlined and every KVH_* lookup replaced by the value given on
the command line (the source default otherwise); the output may not read the environment, import a second module or
add to sys.path, so the judge can load it by path.  assets.pt holds the KVzap scorer as it is, plus the fitted basis
as int8 with one scale per column: 72 MiB for a 36-layer 1024-wide basis instead of the ~300 MiB fp16 file.
"""
import argparse
import ast
import hashlib
import json
import os
import re
import sys
import tempfile
import zlib

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
LIMIT = 100 << 20  # the judge's assets.pt limit
CTX_LIMIT = LIMIT - (1 << 20)
ALLOWED = {"json", "math", "os", "sys", "zlib", "torch", "torch.nn.functional"}
ENV = re.compile(r'os\.environ\.get\("(KVH_\w+)", "([^"]*)"\)')


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def quantise(basis):
    """fp16 basis [layers, 2, (heads), dim, dim] -> int8 q and one fp32 scale per column."""
    b = basis.float()
    scale = b.abs().amax(-2, keepdim=True).clamp_min(1e-30) / 127
    q = (b / scale).round().clamp(-127, 127).to(torch.int8)
    return q, scale.squeeze(-2)


def bake(text, vals):
    """Replace os.environ.get("KVH_*", "default") with the given value, or the default."""
    used = set()

    def sub(m):
        used.add(m.group(1))
        return repr(vals.get(m.group(1), m.group(2)))

    text = ENV.sub(sub, text)
    unknown = set(vals) - used
    if unknown:
        raise SystemExit(f"not a KVH_* lookup in solutions/v10.py: {sorted(unknown)}")
    if "os.environ" in text:
        raise SystemExit("an environment lookup is left in compress.py")
    return text, used


def codec_body(src):
    """solutions/tcoder.py without its module docstring and imports, encode/decode renamed for the flat namespace."""
    tree = ast.parse(src)
    lines = src.splitlines(keepends=True)
    drop = set()
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)) or \
                (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)):
            drop.update(range(node.lineno - 1, node.end_lineno))
    body = "".join(l for i, l in enumerate(lines) if i not in drop)
    body = body.replace("def encode(", "def rans_encode(").replace("def decode(", "def rans_decode(")
    return body.strip("\n") + "\n\n"


def inline_codec(text, codec_src):
    """Swap the `import tcoder` block for the codec's own source."""
    tree = ast.parse(text)
    cut = None
    for node in tree.body:
        if isinstance(node, ast.Try) and len(node.body) == 1 and isinstance(node.body[0], ast.Import) and \
                node.body[0].names[0].name == "tcoder":
            cut = (node.lineno, node.end_lineno)
    if cut is None:
        raise SystemExit("solutions/v10.py no longer has the `import tcoder` block")
    lines = text.splitlines(keepends=True)
    text = "".join(lines[:cut[0] - 1]) + codec_body(codec_src) + "".join(lines[cut[1]:])
    text = text.replace("tcoder.encode(", "rans_encode(").replace("tcoder.decode(", "rans_decode(")
    if "import tcoder" in text or "tcoder.encode" in text or "tcoder.decode" in text:
        raise SystemExit("a tcoder reference is left in compress.py")
    return text


def check_imports(text, *, replay=False):
    tree = ast.parse(text)
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            mods.add(node.module or "")
    # Reconstruction uses the same Transformers cache class as the judge's Qwen model.
    bad = mods - (ALLOWED | {"transformers"} if replay else ALLOWED)
    if bad:
        raise SystemExit(f"compress.py imports outside the allowed set: {sorted(bad)}")
    return mods


def drop_unused(text):
    """Remove a plain `import x` whose name never appears as `x.` in the rest of the file."""
    lines = text.splitlines(keepends=True)
    for node in reversed(ast.parse(text).body):
        if not isinstance(node, ast.Import):
            continue
        rest = "".join(l for i, l in enumerate(lines) if not node.lineno - 1 <= i < node.end_lineno)
        if all(not re.search(rf"(?<![\w.]){re.escape(a.asname or a.name)}\.", rest) for a in node.names):
            lines[node.lineno - 1:node.end_lineno] = []
    return "".join(lines)


def parse_args(argv, *, sensitivity=False):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--klt", required=True, help="basis file with lay_all/lay_kept/head_all/head_kept")
    p.add_argument("--kvzap", required=True, help="KVzap weights file with w and b")
    p.add_argument("--unit", required=True, choices=("layer", "head"))
    p.add_argument("--fit", required=True, choices=("all", "kept"))
    p.add_argument("--out-dir", required=True)
    if sensitivity:
        p.add_argument("--sens", help="sens.py output with mult [layers, 2] in K, V order")
        p.add_argument("--pred", help="fit_pred.py output to embed and enable")
        p.add_argument("--pred-previous-layer", action="store_true", help="pack the fit that uses the previous layer")
        p.add_argument("--ctx-temporal-from", help="take temporal weights from a matching c29 predictor bundle")
        p.add_argument("--bytes-probe", help="c26 per-item JSONL for choosing the KVH_PACK2=1 layout")
    p.add_argument("--qk", help="fit_qk.py output (u = 1 / w^2 per layer) for KVH_QK")
    p.add_argument("overrides", nargs="*", metavar="KVH_NAME=value")
    return p.parse_args(argv)


def choose_pack2_layout(sizes):
    if sizes["blob_tables"] < min(sizes["mask"], sizes["blob"]):
        return "tables"
    return "blob" if sizes["blob"] < sizes["mask"] else "mask"


def measured_pack2_layout(path, arm):
    with open(path) as stream:
        rows = [r for r in map(json.loads, stream) if r["arm"] == arm]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise SystemExit(f"empty or duplicate {arm} items in the byte probe")
    if not all(r["decoded_bit_identical"] for r in rows):
        raise SystemExit("pack2 changed a decoded probe item")
    return choose_pack2_layout({k: sum(r["archive_variants"][k] for r in rows)
                                for k in ("mask", "blob", "blob_tables")})


def load_pred(args, var, bundle):
    sys.path.insert(0, os.path.join(HERE, ".."))
    from solutions.v10 import pred_sources

    if args.unit != "head" or args.fit != "all":
        raise SystemExit("--pred requires the head_all basis used for calibration")
    for asset in ("klt", "kvzap"):
        if sha256(getattr(args, asset)) != bundle[asset + "_sha256"]:
            raise SystemExit(f"predictor was fitted with a different {asset} asset")
    mode = "previous" if args.pred_previous_layer else "independent"
    pred = bundle["variants"].get(mode)
    if pred is None or pred["previous"] != args.pred_previous_layer or pred["order"] not in ("VK", "KV"):
        raise SystemExit(f"predictor file needs a fitted {mode} variant")
    layers, _, heads, dim = var.shape
    keys = {(l, j, h) for l in range(layers) for j in range(2) for h in range(heads)}
    if set(pred["cols"]) != keys:
        raise SystemExit("predictor column maps do not match the basis")
    for key, cols in pred["cols"].items():
        if (cols.ndim != 1 or cols.dtype != torch.long or (cols < 0).any() or (cols >= dim).any()
                or (cols.diff() <= 0).any()):
            raise SystemExit(f"invalid predictor columns for {key}")
    expected = set()
    for key in keys:
        sources = pred_sources(key, pred["order"], pred["previous"])
        if sources:
            expected.add(key)
            rows = 1 + sum(len(pred["cols"][s]) + 1 for s in sources)
            w = pred["weights"].get(key)
            if (w is None or w.shape != (rows, len(pred["cols"][key])) or w.dtype != torch.float16
                    or not w.isfinite().all()):
                raise SystemExit(f"invalid predictor weights for {key}")
    if set(pred["weights"]) != expected:
        raise SystemExit("unexpected predictor weight blocks")
    return pred


def deflate_weights(pred):
    weights = pred["weights"]
    shapes = {k: tuple(w.shape) for k, w in weights.items()}
    raw = b"".join(w.contiguous().numpy().tobytes() for w in weights.values())
    packed = {k: v for k, v in pred.items() if k != "weights"}
    packed["weight_shapes"] = shapes
    packed["deflated_weights"] = torch.frombuffer(bytearray(zlib.compress(raw)), dtype=torch.uint8)
    return packed


def main(argv=None):
    a = parse_args(sys.argv[1:] if argv is None else argv, sensitivity=True)
    vals = {}
    for pair in a.overrides:
        if "=" not in pair:
            raise SystemExit(f"expected KVH_NAME=value, got {pair!r}")
        k, v = pair.split("=", 1)
        vals[k] = v
    if vals.pop("KVH_LOG", "") != "":
        print("KVH_LOG is fixed to the empty string in the packed file", file=sys.stderr)
    vals.pop("KVH_DUMP", None)
    pred_mode = vals.get("KVH_PRED", "1" if a.pred else "0")
    if pred_mode not in (("1", "int", "ctx") if a.pred else ("0",)):
        raise SystemExit("KVH_PRED must agree with --pred")
    passes = vals.get("KVH_CTX_PASSES", "1")
    if passes not in ("1", "2", "3") or (passes != "1" and pred_mode != "ctx"):
        raise SystemExit("KVH_CTX_PASSES expects 1, or 2/3 with KVH_PRED=ctx")
    passes = int(passes)
    policy = vals.get("KVH_CTX_TABLES", "archive")
    ctx_model = vals.get("KVH_CTX_MODEL", "archive")
    if ctx_model not in ("archive", "param") or (ctx_model == "param" and (pred_mode, policy) != ("ctx", "archive")):
        raise SystemExit("KVH_CTX_MODEL=param requires KVH_PRED=ctx and archive table policy")
    if vals.get("KVH_SIDE", "0") not in ("0", "1"):
        raise SystemExit("KVH_SIDE expects 0 or 1")
    try:
        vshrink = float(vals.get("KVH_VSHRINK", "0"))
    except ValueError:
        raise SystemExit("KVH_VSHRINK expects a number") from None
    if not 0 <= vshrink < float("inf"):
        raise SystemExit("KVH_VSHRINK must be finite and nonnegative")
    if vshrink and ((pred_mode, policy, ctx_model) != ("ctx", "archive", "archive")
                    or vals.get("KVH_SHRINK") == "auto" or float(vals.get("KVH_SHRINK", "0")) != 0):
        raise SystemExit("KVH_VSHRINK requires ctx archive histograms and KVH_SHRINK=0")
    if a.ctx_temporal_from and passes == 1:
        raise SystemExit("--ctx-temporal-from requires 2 or 3 passes")
    if policy not in ("archive", "fixed") or (policy == "fixed" and pred_mode != "ctx"):
        raise SystemExit("fixed tables require KVH_PRED=ctx and KVH_CTX_TABLES=fixed")
    if a.pred_previous_layer and not a.pred:
        raise SystemExit("--pred-previous-layer requires --pred")
    u_bins = vals.get("KVH_CTX_BUCKETS", "8")
    scale_bins = vals.get("KVH_CTX_SCALE_BUCKETS", "1")
    if u_bins not in ("8", "16", "32") or scale_bins not in ("1", "2", "4"):
        raise SystemExit("ctx expects 8/16/32 prediction buckets and 1/2/4 scale buckets")
    richer = (u_bins, scale_bins) != ("8", "1")
    if richer and pred_mode != "ctx":
        raise SystemExit("context buckets require KVH_PRED=ctx")
    new_ctx = pred_mode == "ctx" and (a.pred_previous_layer or richer)
    if new_ctx and policy != "archive":
        raise SystemExit("previous-layer and richer contexts require archive tables")
    layout = None
    if a.bytes_probe:
        if vals.get("KVH_PACK2") != "1" or pred_mode not in ("int", "0", "ctx"):
            raise SystemExit("--bytes-probe requires KVH_PACK2=1 and a plain, int or ctx arm")
        arm = f"ctx_{policy}" if pred_mode == "ctx" else ("int" if pred_mode == "int" else "plain")
        layout = measured_pack2_layout(a.bytes_probe, arm)

    key = f"{'head' if a.unit == 'head' else 'lay'}_{a.fit}"
    store = torch.load(a.klt, map_location="cpu", weights_only=True)
    if key not in store:
        raise SystemExit(f"{a.klt} has no {key!r}; it holds {sorted(store)}")
    basis, var = store[key]
    if basis.shape[-1] != basis.shape[-2]:
        raise SystemExit(f"{a.klt}:{key} is {tuple(basis.shape)}, the transform needs square matrices")
    q, scale = quantise(basis)

    kv = torch.load(a.kvzap, map_location="cpu", weights_only=True)
    if kv["w"].shape[0] != q.shape[0]:
        raise SystemExit(f"{a.kvzap} scores {kv['w'].shape[0]} layers but {a.klt} has {q.shape[0]}")
    assets = dict(w=kv["w"], b=kv["b"], q=q, scale=scale, var=var.float(), unit=a.unit)
    if a.pred:
        bundle = torch.load(a.pred, map_location="cpu", weights_only=True)
        pred = dict(load_pred(a, var, bundle))
        assets["pred"] = pred
        if pred_mode in ("int", "ctx") and pred["order"] != "VK":
            raise SystemExit(f"KVH_PRED={pred_mode} requires VK predictor weights")
        if pred_mode == "int" and pred["previous"]:
            raise SystemExit("KVH_PRED=int requires VK independent predictor weights")
        temporal = pred.pop("ctx_temporal", None)
        if a.ctx_temporal_from:
            other = torch.load(a.ctx_temporal_from, map_location="cpu", weights_only=True)
            frozen = load_pred(a, var, other)
            if frozen["order"] != pred["order"] or any(
                not torch.equal(t, frozen[field][key]) for field in ("weights", "cols") for key, t in pred[field].items()
            ):
                raise SystemExit("c29 temporal bundle has a different base predictor")
            temporal = frozen.get("ctx_temporal")
        if passes > 1:
            expected = (*var.shape[:-1], 2, 2, var.shape[-1])
            if (not isinstance(temporal, torch.Tensor) or temporal.dtype != torch.float16
                    or temporal.shape != expected or not temporal.isfinite().all()):
                raise SystemExit("temporal passes require fp16 weights from fit_pred.py --ctx-temporal")
            pred["ctx_temporal"] = temporal[..., :passes - 1, :, :].contiguous()
        if ctx_model != "param" and scale_bins == "1":
            pred.pop("ctx_scale", None)
        elif ctx_model != "param" or "ctx_scale" in pred:
            scales = pred.get("ctx_scale")
            if not isinstance(scales, dict) or scales.keys() != pred["weights"].keys() or any(
                not isinstance(w, torch.Tensor) or w.shape != (2, len(pred["cols"][k]))
                or w.dtype != torch.float16 or not w.isfinite().all()
                for k, w in scales.items()
            ):
                raise SystemExit("scale buckets require residual-scale weights from fit_pred.py --ctx-scale")
        if policy == "fixed":
            from solutions.v10 import valid_ctx_freq
            freq = bundle.get("ctx_freq")
            if not valid_ctx_freq(freq):
                raise SystemExit("predictor needs fixed tables from fit_pred.py --ctx-from")
            assets["ctx_freq"] = freq
        vals["KVH_PRED"] = pred_mode
    if a.sens:
        mult = torch.load(a.sens, map_location="cpu", weights_only=True).get("mult")
        if not isinstance(mult, torch.Tensor) or mult.shape != (q.shape[0], 2) or mult.is_complex():
            raise SystemExit(f"{a.sens}: expected a real mult tensor of shape ({q.shape[0]}, 2)")
        mult = mult.float().contiguous()
        if not (mult.isfinite() & (mult > 0)).all():
            raise SystemExit(f"{a.sens}: mult must contain only finite positive step multipliers")
        assets["mult"] = mult
    if float(vals.get("KVH_QK", "0")) and not a.qk:
        raise SystemExit("KVH_QK needs --qk")
    if a.qk:
        u = torch.load(a.qk, map_location="cpu", weights_only=True)["u"].float().contiguous()
        if tuple(u.shape) != (q.shape[0], q.shape[-1]) or not (u.isfinite() & (u >= 0)).all() \
                or not (u > 0).any(-1).all():
            raise SystemExit(f"{a.qk}: u must be finite, non-negative and [{q.shape[0]}, {q.shape[-1]}]")
        assets["qk_u"] = u

    os.makedirs(a.out_dir, exist_ok=True)
    dst = os.path.join(a.out_dir, "assets.pt")
    limit = CTX_LIMIT if new_ctx and passes == 1 and ctx_model != "param" else LIMIT
    with tempfile.TemporaryDirectory(dir=a.out_dir) as scratch:
        staged = os.path.join(scratch, "assets.pt")
        torch.save(assets, staged)
        size = os.path.getsize(staged)
        if (new_ctx or passes > 1 or ctx_model == "param") and size > limit:
            assets["pred"] = deflate_weights(assets["pred"])
            torch.save(assets, staged)
            print(f"lossless fp16 weight packing: {size} -> {os.path.getsize(staged)} asset bytes")
            size = os.path.getsize(staged)
        if size > limit:
            raise SystemExit(f"{dst} is {size} bytes, over the {limit}-byte limit")
        os.replace(staged, dst)
    err = float(((q.float() * scale.unsqueeze(-2)).double() - basis.double()).abs().max())
    print(f"wrote {dst} sha256={sha256(dst)} size={size} "
          f"({size / (1 << 20):.1f} MiB, limit {limit / (1 << 20):.0f} MiB) unit={a.unit} fit={a.fit} "
          f"q={tuple(q.shape)} max_abs_error={err:.2e}")

    src = open(os.path.join(HERE, "..", "solutions", "v10.py")).read()
    if layout is not None:
        default = 'PACK2_LAYOUT = "tables"'
        if src.count(default) != 1:
            raise SystemExit("cannot locate the pack2 layout in v10")
        src = src.replace(default, f"PACK2_LAYOUT = {layout!r}")
        print(f"c26 probe selected the {layout} layout")
    before, local = src.split("            # Begin local symbol dump\n")
    _, after = local.split("            # End local symbol dump\n")
    src = before + after
    codec = open(os.path.join(HERE, "..", "solutions", "tcoder.py")).read()
    text, used = bake(src, vals)
    text = inline_codec(text, codec)
    text = drop_unused(text)
    if "sys.path" in text:
        raise SystemExit("a sys.path change is left in compress.py")
    mods = check_imports(text, replay=True)
    out = os.path.join(a.out_dir, "compress.py")
    with open(out, "w") as f:
        f.write(text)
    print(f"wrote {out} sha256={sha256(out)} size={os.path.getsize(out)} "
          f"imports={sorted(mods)} baked={ {k: vals.get(k, 'default') for k in sorted(used)} }")


if __name__ == "__main__":
    main()
