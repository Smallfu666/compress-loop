"""Reproduce the P08 no-reuse control by digest and isolate allocation from scoring."""
import hashlib
from pathlib import Path
import shutil
import sys

from build import build

CONTROL = "ff5c012e66c34e48c564992327f8a2c4320e790848234c2ca7f33757b8db69b3"
ASSETS = "190b6691ecfc2d148e86839a6c20dea3e2828d3f422a9ff3a0264593b448c0a8"


def derive(src, dst):
    """Create two new packs in dst from a per-head control. Never overwrite existing files."""
    build(src, dst / "replay_equal")
    text = (src / "compress.py").read_text(encoding="utf8")
    source = Path(__file__).with_name("encoder.py.in").read_text(encoding="utf8")
    _, marker, function = source.partition("    def _select(")
    if not marker or not function:
        raise ValueError("missing allocation policy")
    balanced = text.replace("class KVCompressor:", "class _Codec:")
    balanced += "\n\nclass KVCompressor(_Codec):\n" + marker + function
    compile(balanced, "compress.py", "exec")
    output = dst / "kvzap_equal"
    output.mkdir()
    (output / "compress.py").write_text(balanced, encoding="utf8")
    shutil.copyfile(src / "assets.pt", output / "assets.pt")


def prepare(source, output):
    code = (source / "compress.py").read_bytes()
    if hashlib.sha256((source / "assets.pt").read_bytes()).hexdigest() != ASSETS:
        raise ValueError("expected the P08 assets")
    control = code.replace(b"self.reuse = float('1.35')", b"self.reuse = float('0')")
    if hashlib.sha256(control).hexdigest() != CONTROL:
        raise ValueError("source does not reproduce the P08 control")
    output.mkdir()
    base = output / "kvzap_global"
    base.mkdir()
    (base / "compress.py").write_bytes(control)
    shutil.copyfile(source / "assets.pt", base / "assets.pt")
    derive(base, output)
    for folder in sorted(output.iterdir()):
        for name in ("compress.py", "assets.pt"):
            data = (folder/name).read_bytes()
            print(folder.name, name, len(data), hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    prepare(*map(Path, sys.argv[1:]))
