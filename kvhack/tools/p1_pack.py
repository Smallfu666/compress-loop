"""p1_pack: freeze solutions/p1_pca.py + assets.pt into the two files a submission may carry.

compress.py is solutions/p1_pca.py with the rANS codec inlined and every KVH_* lookup replaced by the value given on
the command line; the result may not read the environment, import a second module or add to sys.path, so the judge can
load it by path. assets.pt is the fit output as it is: the basis is already int8 with one fp32 scale per column.

Usage: python kvhack/tools/p1_pack.py --assets assets.pt --out-dir out/p1_pca145 KVH_PCA_RK=1024 KVH_PCA_RV=512 KVH_PCA_F=0.43
"""
import argparse
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pack_v10  # noqa: E402  bake / inline_codec / drop_unused / check_imports / sha256

SRC = os.path.join(HERE, "..", "solutions", "p1_pca.py")
CODEC = os.path.join(HERE, "..", "solutions", "tcoder.py")
LIMIT = 100 << 20


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--assets", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("pairs", nargs="*", help="KVH_PCA_*=value")
    a = ap.parse_args()
    vals = dict(p.split("=", 1) for p in a.pairs)
    os.makedirs(a.out_dir, exist_ok=True)
    n = os.path.getsize(a.assets)
    if n > LIMIT:
        raise SystemExit(f"assets.pt is {n} B, over the judge's {LIMIT} B limit")
    text, used = pack_v10.bake(open(SRC).read(), vals)
    text = pack_v10.inline_codec(text, open(CODEC).read())
    text = pack_v10.drop_unused(text)
    if "sys.path" in text:
        raise SystemExit("a sys.path change is left in compress.py")
    mods = pack_v10.check_imports(text, replay=True)
    out = os.path.join(a.out_dir, "compress.py")
    with open(out, "w") as f:
        f.write(text)
    shutil.copyfile(a.assets, os.path.join(a.out_dir, "assets.pt"))
    print(f"wrote {out} sha256={pack_v10.sha256(out)} size={os.path.getsize(out)} imports={sorted(mods)} "
          f"baked={ {k: vals.get(k, 'default') for k in sorted(used)} }")
    print(f"assets.pt {n} B ({n / 2**20:.2f} MiB) sha256={pack_v10.sha256(os.path.join(a.out_dir, 'assets.pt'))}")


if __name__ == "__main__":
    main()
