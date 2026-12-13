"""Build both experimental arms on NCHC from one pinned, immutable control."""
import hashlib
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from notes.p29.screen import BASE, ASSET


def derive(src):
    assert hashlib.sha256((src / "assets.pt").read_bytes()).hexdigest() == ASSET
    raw = (src / "compress.py").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == BASE
    code = raw.decode()
    for old, new in (("TAIL = int('128')", "TAIL = 32"),
                     ("self.keep = float('0.2')", "self.keep = .04")):
        assert code.count(old) == 1
        code = code.replace(old, new)
    yield "core", code
    assert code.count("class KVCompressor:") == 1
    code = code.replace("class KVCompressor:", "class _Core:")
    # Reuse the bit mask already recovered inside the decoder. No second wire copy.
    ending = "        return out"
    assert code.rstrip().endswith(ending)
    code = code.rstrip().removesuffix(ending) + "        return out, mask\n"
    yield "refs", code + Path(__file__).with_name("references.py.in").read_text()


def build(src):
    for name, code in derive(src):
        compile(code, "compress.py", "exec")
        assert len(code.encode()) <= 1 << 20
        path = Path(name)
        path.mkdir()
        (path / "compress.py").write_text(code)
        shutil.copyfile(src / "assets.pt", path / "assets.pt")
        print(name, len(code.encode()), hashlib.sha256(code.encode()).hexdigest())


if __name__ == "__main__":
    build(Path("control"))
