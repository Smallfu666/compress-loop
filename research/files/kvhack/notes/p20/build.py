"""P20. Build from the exact, frozen P08 control, never overwrite a pack."""
import hashlib
from pathlib import Path
import shutil
import sys

CONTROL = "ff5c012e66c34e48c564992327f8a2c4320e790848234c2ca7f33757b8db69b3"
ASSETS = "190b6691ecfc2d148e86839a6c20dea3e2828d3f422a9ff3a0264593b448c0a8"


def build(src, dst):
    code = (src / "compress.py").read_bytes()
    asset = src / "assets.pt"
    if hashlib.sha256(code).hexdigest() != CONTROL or hashlib.sha256(asset.read_bytes()).hexdigest() != ASSETS:
        raise ValueError("expected P08 no-reuse control")
    old = b"max(1 if SIDE else 32, (n + 1023) // 1024)"
    if code.count(old) != 1:
        raise ValueError("unexpected lane expression")
    code = code.replace(old, b"max(1 if SIDE else 32, (n + 3071) // 3072)")
    compile(code, "compress.py", "exec")
    dst.mkdir()
    (dst / "compress.py").write_bytes(code)
    shutil.copyfile(asset, dst / asset.name)
    for name in ("compress.py", "assets.pt"):
        raw = (dst / name).read_bytes()
        print(name, len(raw), hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
