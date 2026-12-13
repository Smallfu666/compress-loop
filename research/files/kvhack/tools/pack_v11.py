"""Build c01's standalone compress.py and per-head assets.pt from v10's fitted parameters."""
from pathlib import Path

import torch

try:
    from . import pack_v10
except ImportError:
    import pack_v10


def main(argv=None):
    args = pack_v10.parse_args(argv)
    if args.unit != "head":
        raise SystemExit("v11 requires --unit head")
    vals = {}
    for pair in args.overrides:
        key, sep, value = pair.partition("=")
        if not sep or key == "KVH_ASSETS":
            raise SystemExit("pass KVH_NAME=value overrides; packed assets are always adjacent to compress.py")
        vals[key] = value

    src = Path(__file__).resolve().parents[1] / "solutions/v11.py"
    code, _ = pack_v10.bake(src.read_text(), vals)
    pack_v10.check_imports(code)
    if len(code.encode("utf-8")) > 1 << 20:
        raise SystemExit("compress.py exceeds 1 MiB")

    basis, var = torch.load(args.klt, map_location="cpu", weights_only=True)["head_" + args.fit]
    q, scale = pack_v10.quantise(basis)
    kv = torch.load(args.kvzap, map_location="cpu", weights_only=True)
    if q.ndim != 5 or q.shape[-1] != q.shape[-2] or q.shape[1] != 2 or var.shape != q.shape[:-1]:
        raise SystemExit("invalid per-head KLT shape")
    if (q.shape[0], q.shape[2]) != kv["w"].shape[:2] or kv["b"].shape != kv["w"].shape[:2]:
        raise SystemExit("KVzap layer or head count differs from the KLT")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    assets = out / "assets.pt"
    torch.save(dict(w=kv["w"], b=kv["b"], q=q, scale=scale, var=var.float(), unit="head"), assets)
    if assets.stat().st_size > pack_v10.LIMIT:
        raise SystemExit("assets.pt exceeds 100 MiB")
    dst = out / "compress.py"
    dst.write_text(code, encoding="utf-8")
    for path in (dst, assets):
        print(f"wrote {path} sha256={pack_v10.sha256(path)} size={path.stat().st_size}")


if __name__ == "__main__":
    main()
