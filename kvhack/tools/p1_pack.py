"""p1_pack: freeze solutions/p1_pca.py + assets.pt into the two files a submission may carry.

compress.py is solutions/p1_pca.py with the rANS codec inlined and every KVH_* lookup replaced by the value given on
the command line; the result may not read the environment, import a second module or add to sys.path, so the judge can
load it by path. assets.pt is the fit output as it is: the basis is already int8 with one fp32 scale per column.

Usage: python kvhack/tools/p1_pack.py --assets assets.pt --out-dir out/p1_pca145 KVH_PCA_RK=1024 KVH_PCA_RV=512 KVH_PCA_F=0.43
"""
import argparse
import os
import re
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
    ap.add_argument("--src", default="", help="solution to pack (default: kvhack/solutions/p1_pca.py)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--target", default="983", help="the B/token point to bake as TARGET (983 / 819 / 700)")
    ap.add_argument("--rk", type=int, default=0, help="bake the coded K rank (default: the source constant)")
    ap.add_argument("--rv", type=int, default=0, help="bake the coded V rank (default: the source constant)")
    ap.add_argument("--f", default="", help="bake a raw step instead of a step-table lookup")
    ap.add_argument("pairs", nargs="*", help="KVH_PCA_*=value")
    a = ap.parse_args()
    vals = dict(p.split("=", 1) for p in a.pairs)
    os.makedirs(a.out_dir, exist_ok=True)
    n = os.path.getsize(a.assets)
    if n > LIMIT:
        raise SystemExit(f"assets.pt is {n} B, over the judge's {LIMIT} B limit")
    src = open(a.src or SRC).read()
    if src.count('TARGET = "983"') != 1:
        raise SystemExit("cannot locate the TARGET constant in solutions/p1_pca.py")
    text = src.replace('TARGET = "983"', f'TARGET = "{a.target}"')
    # The diagnostic log is the one lookup that must not survive: the judge's file never writes a file. The rate
    # point, the ranks and the assets path stay readable from the environment with the header constant as the default,
    # so one frozen compress.py serves 983 / 819 / 700 and rk up to the stored basis.
    log = 'os.environ.get("KVH_PCA_LOG", "") or None'
    if text.count(log) == 1:
        text = text.replace(log, "None")
    for name, val in (("RK", a.rk), ("RV", a.rv)):
        if val:
            text, k = re.subn(rf"(?m)^{name} = \d+$", f"{name} = {val}", text)
            if k != 1:
                raise SystemExit(f"cannot locate the {name} constant")
    if a.f:
        raw = 'fv = os.environ.get("KVH_PCA_F", "")'
        if text.count(raw) != 1:
            raise SystemExit("cannot locate the KVH_PCA_F lookup")
        text = text.replace(raw, f'fv = "{a.f}"')
    used = {"TARGET": a.target}
    # the refcheck diagnostic imports the ref20 codec by path: it never belongs in a submitted file
    if "# -- refcheck diagnostic (stripped when packing) --" in text:
        head, rest = text.split("# -- refcheck diagnostic (stripped when packing) --", 1)
        text = head + rest.split("# -- end refcheck --", 1)[1]
    text = pack_v10.inline_codec(text, open(CODEC).read())
    # S2's guard: inline its body the same way the rANS coder is inlined, so the packed file imports nothing extra
    mask_src = os.path.join(HERE, "..", "solutions", "r4s2_mask.py")
    guard = ("try:  # S2's content guard: needle payloads win the top-level budget\n"
             "    from r4s2_mask import content_mask\n"
             "except ImportError:\n"
             "    content_mask = None\n")
    if guard in text and os.path.exists(mask_src):
        text = text.replace(guard, pack_v10.codec_body(open(mask_src).read()))
        if "re.compile" in text and "import re" not in text:
            text = text.replace("import os\n", "import os\nimport re\n", 1)
    for line in ('sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\n',):
        if line in text:
            text = text.replace(line, "", 1)
    text = pack_v10.drop_unused(text)
    if "sys.path" in text:
        raise SystemExit("a sys.path change is left in compress.py")
    reads = set(re.findall(r'os\.environ\.get\("(KVH_\w+)"', text))
    allowed = {"KVH_PCA_ASSETS", "KVH_PCA_RK", "KVH_PCA_RV", "KVH_PCA_F", "KVH_PCA_TARGET", "KVH_PCA_FK",
               "KVH_PCA_FV", "KVH_H_MODE", "KVH_H_Q", "KVH_H_RK_LO", "KVH_H_RV_LO", "KVH_H_F_LO",
               "KVH_H_MIN_TOP", "KVH_H_TAIL", "KVH_H_UNIFORM_BELOW", "KVH_H_DIAG", "KVH_H_REF",
               "KVH_H_F_SHORT", "KVH_H_PROTECT", "KVH_H_SLIM",
               "KVH_H_MID_BELOW", "KVH_H_RK_LO_MID", "KVH_H_RV_LO_MID", "KVH_H_F_LO_MID", "KVH_H_UUID_ROUTE", "KVH_H_NUM_ROUTE"}
    if reads - allowed:
        raise SystemExit(f"unexpected environment reads in compress.py: {sorted(reads)}")
    if vals:
        raise SystemExit(f"this packer takes no KVH_* pairs (the file reads them at run time): {sorted(vals)}")
    pack_v10.ALLOWED.add("re")  # the inlined content guard uses it; stdlib, always present
    mods = pack_v10.check_imports(text, replay=True)
    out = os.path.join(a.out_dir, "compress.py")
    with open(out, "w") as f:
        f.write(text)
    shutil.copyfile(a.assets, os.path.join(a.out_dir, "assets.pt"))
    print(f"wrote {out} sha256={pack_v10.sha256(out)} size={os.path.getsize(out)} imports={sorted(mods)} "
          f"default TARGET={a.target} rk/rv from the header (1024/512), env may override")
    print(f"assets.pt {n} B ({n / 2**20:.2f} MiB) sha256={pack_v10.sha256(os.path.join(a.out_dir, 'assets.pt'))}")


if __name__ == "__main__":
    main()
