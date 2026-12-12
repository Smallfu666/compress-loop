"""Derive a separate research pack. Never write into an existing directory."""
from pathlib import Path
import hashlib
import shutil
import sys


def build(src, dst):
    text = (src / "compress.py").read_text(encoding="utf8")
    if text.count("class KVCompressor:") != 1 or "def _recon_scores(" not in text:
        raise ValueError("expected a packed v10 compressor")
    derived = text.replace("class KVCompressor:", "class _Codec:")
    derived += Path(__file__).with_name("encoder.py.in").read_text(encoding="utf8")
    compile(derived, "compress.py", "exec")
    if len(derived.encode()) > 1 << 20 or (src / "assets.pt").stat().st_size > 100 << 20:
        raise ValueError("oversize pack")
    dst.mkdir()
    (dst / "compress.py").write_text(derived, encoding="utf8")
    shutil.copyfile(src / "assets.pt", dst / "assets.pt")


if __name__ == "__main__":
    source, output = map(Path, sys.argv[1:])
    build(source, output)
    for name in ("compress.py", "assets.pt"):
        data = (output / name).read_bytes()
        print(name, len(data), hashlib.sha256(data).hexdigest())
