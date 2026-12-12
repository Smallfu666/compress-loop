"""Derive a P30 research pack from a packed v10 control. Never write into an existing directory.

    python notes/p30/build.py CONTROL CANDIDATE KEEP [--plain]

KEEP is the kept fraction (for example 0.11 or 0.17). --plain only changes the fraction and skips the value repair,
for the paired control.
"""
from pathlib import Path
import argparse
import hashlib
import shutil


def build(src, dst, keep, repair):
    if not 0 < keep <= 1:
        raise ValueError("keep must be in (0, 1]")
    text = (src / "compress.py").read_text(encoding="utf8")
    if text.count("class KVCompressor:") != 1 or "def _recon_scores(" not in text or "def observe_prefill(" not in text:
        raise ValueError("expected a packed v10 compressor")
    tail = Path(__file__).with_name("encoder.py.in").read_text(encoding="utf8")
    if tail.count("@KEEP@") != 1 or tail.count("@REPAIR@") != 1:
        raise ValueError("encoder.py.in must hold @KEEP@ and @REPAIR@ once each")
    tail = tail.replace("@KEEP@", repr(float(keep))).replace("@REPAIR@", repr(bool(repair)))
    derived = text.replace("class KVCompressor:", "class _Codec:") + tail
    compile(derived, "compress.py", "exec")
    if len(derived.encode()) > 1 << 20 or (src / "assets.pt").stat().st_size > 100 << 20:
        raise ValueError("oversize pack")
    dst.mkdir()
    (dst / "compress.py").write_text(derived, encoding="utf8")
    shutil.copyfile(src / "assets.pt", dst / "assets.pt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("control", type=Path)
    ap.add_argument("candidate", type=Path)
    ap.add_argument("keep", type=float)
    ap.add_argument("--plain", action="store_true", help="change only the kept fraction, no value repair")
    a = ap.parse_args()
    build(a.control, a.candidate, a.keep, not a.plain)
    print("keep", a.keep, "repair", not a.plain)
    for name in ("compress.py", "assets.pt"):
        data = (a.candidate / name).read_bytes()
        print(name, len(data), hashlib.sha256(data).hexdigest())
