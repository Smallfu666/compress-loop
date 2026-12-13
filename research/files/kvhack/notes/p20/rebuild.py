"""Rebuild only the public c29_pass3 source from commit 43574eba6f36; verify both files."""
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys

from build import ASSETS

C29 = "43574eba6f36"
SOURCE = "2b3e83b3553c8ba5e1f1d00f39c885fa5b840e909df4298da06793a14856b5a6"


def original(path):
    return subprocess.check_output(["git", "show", C29+":kvhack/"+path], text=True)


def rebuild(assets, out):
    if hashlib.sha256(assets.read_bytes()).hexdigest() != ASSETS:
        raise ValueError("wrong c29 assets")
    tool = original("tools/pack_v10.py")
    ctx = {"__file__": "pack_v10.py", "__name__": "packer"}
    exec(compile(tool, "pack_v10.py", "exec"), ctx)
    src = original("solutions/v10.py")
    before, local = src.split("            # Begin local symbol dump\n")
    _, after = local.split("            # End local symbol dump\n")
    settings = dict(KVH_CTX_BUCKETS="16", KVH_CTX_PASSES="3", KVH_CTX_SCALE_BUCKETS="1",
                    KVH_CTX_TABLES="archive", KVH_KEEP="0.2", KVH_PACK2="1", KVH_PRED="ctx",
                    KVH_SCORE="kvzap", KVH_STEP_K="1.6", KVH_STEP_V="1.5", KVH_TAIL="128", KVH_TAILSTEP="0.5")
    baked, _ = ctx["bake"](before+after, settings)
    text = ctx["drop_unused"](ctx["inline_codec"](baked, original("solutions/tcoder.py")))
    sha = hashlib.sha256(text.encode()).hexdigest()
    print("source", len(text.encode()), sha, "assets", ASSETS)
    if sha != SOURCE:
        raise ValueError("source did not reproduce c29_pass3")
    out.mkdir()
    (out/"compress.py").write_text(text)
    shutil.copyfile(assets, out/"assets.pt")


if __name__ == "__main__":
    rebuild(Path(sys.argv[1]), Path(sys.argv[2]))
