"""Pack v10 assets and its unchanged decoder with the v20 replay encoder."""
import sys
from pathlib import Path

try:
    from . import pack_v10
except ImportError:
    import pack_v10


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    args = pack_v10.parse_args(argv, sensitivity=True)
    if args.unit != "head" or args.fit != "all":
        raise SystemExit("v20 requires --unit head --fit all")
    source = (Path(__file__).resolve().parents[1] / "solutions/v20.py").read_text()
    _, overlay = source.split("# The packer appends this section to the standalone v10 codec.\n")
    base_args, overrides = [], {}
    local = {match[0] for match in pack_v10.ENV.findall(overlay)}
    for arg in argv:
        name, sep, value = arg.partition("=")
        if name in local and sep:
            overrides[name] = value
        if name == "KVH_ASSETS":
            raise SystemExit("packed assets must be adjacent to compress.py")
        if name not in ("KVH_MATCH", "KVH_MATCH_Q", "KVH_SWAP", "KVH_ALLOC"):
            base_args.append(arg)
    if args.pred and not any(v.startswith("KVH_PRED=") for v in args.overrides):
        base_args.append("KVH_PRED=ctx")
    overlay, _ = pack_v10.bake(overlay, overrides)
    pack_v10.main(base_args)
    path = Path(args.out_dir) / "compress.py"
    base = path.read_text()
    if base.count("class KVCompressor:") != 1:
        raise SystemExit("cannot locate v10 base class")
    base = base.replace("class KVCompressor:", "class _V10:")
    overlay = overlay.replace("v10.KVCompressor", "_V10").replace("v10.tcoder.encode(", "rans_encode(")
    text = base + "\n" + overlay.replace("v10.", "")
    pack_v10.check_imports(text, replay=True)
    if len(text.encode()) > 1 << 20:
        raise SystemExit("compress.py exceeds 1 MiB")
    compile(text, "compress.py", "exec")
    path.write_text(text)
    print(f"v20 {path} sha256={pack_v10.sha256(path)} size={path.stat().st_size} baked={overrides}")


if __name__ == "__main__":
    main()
