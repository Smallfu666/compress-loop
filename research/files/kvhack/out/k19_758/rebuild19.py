"""Rebuild 758 (c29_pass3) compress.py from commit 43574eba6f36 and verify its sha; then the same build at KVH_KEEP=0.19."""
import hashlib, os, subprocess, sys
SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "c29src")
from pathlib import Path
C29 = "43574eba6f36"
SOURCE = "2b3e83b3553c8ba5e1f1d00f39c885fa5b840e909df4298da06793a14856b5a6"
def original(path):
    return open(os.path.join(SRC, path)).read()
tool = original("tools/pack_v10.py")
ctx = {"__file__": "pack_v10.py", "__name__": "packer"}
exec(compile(tool, "pack_v10.py", "exec"), ctx)
src = original("solutions/v10.py")
before, local = src.split("            # Begin local symbol dump\n")
_, after = local.split("            # End local symbol dump\n")
out = Path(sys.argv[1])
for keep in ("0.2", "0.19"):
    settings = dict(KVH_CTX_BUCKETS="16", KVH_CTX_PASSES="3", KVH_CTX_SCALE_BUCKETS="1", KVH_CTX_TABLES="archive",
                    KVH_KEEP=keep, KVH_PACK2="1", KVH_PRED="ctx", KVH_SCORE="kvzap", KVH_STEP_K="1.6",
                    KVH_STEP_V="1.5", KVH_TAIL="128", KVH_TAILSTEP="0.5")
    baked, _ = ctx["bake"](before + after, settings)
    text = ctx["drop_unused"](ctx["inline_codec"](baked, original("solutions/tcoder.py")))
    sha = hashlib.sha256(text.encode()).hexdigest()
    print(keep, len(text.encode()), sha)
    if keep == "0.2" and sha != SOURCE:
        raise SystemExit("did not reproduce 758")
    (out / f"compress_k{keep[2:]}.py").write_text(text)
