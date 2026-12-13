"""Derive a P32 research pack from a packed v10 control. Never write into an existing directory.

    python notes/p32/build.py CONTROL CANDIDATE KEEP

KEEP is the codec's kept fraction of the shortened cache (for example 0.17). retained() from phrases.py is copied into
the pack, so the candidate runs on its own.
"""
from pathlib import Path
import argparse
import hashlib
import shutil

HERE = Path(__file__).resolve().parent


def build(src, dst, keep):
    if not 0 < keep <= 1:
        raise ValueError("keep must be in (0, 1]")
    text = (src / "compress.py").read_text(encoding="utf8")
    if (text.count("class KVCompressor:") != 1 or "def observe_prefill(" not in text or "def decompress(" not in text
            or "def rope_cos_sin(" not in text or "def rope(" not in text or "def retained(" in text):
        raise ValueError("expected a packed v10 compressor")
    phrases = (HERE / "phrases.py").read_text(encoding="utf8")
    if phrases.count("def retained(") != 1:
        raise ValueError("phrases.py must define retained() once")
    tail = (HERE / "encoder.py.in").read_text(encoding="utf8")
    if tail.count("@KEEP@") != 1:
        raise ValueError("encoder.py.in must hold @KEEP@ once")
    derived = (text.replace("class KVCompressor:", "class _Codec:") + "\n\n" + phrases
               + tail.replace("@KEEP@", repr(float(keep))))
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
    a = ap.parse_args()
    build(a.control, a.candidate, a.keep)
    print("keep", a.keep)
    for name in ("compress.py", "assets.pt"):
        data = (a.candidate / name).read_bytes()
        print(name, len(data), hashlib.sha256(data).hexdigest())
