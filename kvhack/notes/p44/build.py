"""Compare sampled one-hop and propagated attention with the same transform coder. NCHC only."""
import hashlib
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from notes.p29.screen import BASE, ASSET

src = Path("control")
data = (src / "compress.py").read_bytes()
assert hashlib.sha256(data).hexdigest() == BASE
assert hashlib.sha256((src / "assets.pt").read_bytes()).hexdigest() == ASSET
text = data.decode()
for a, b in [("class KVCompressor:", "class _Archive:"), ("TAIL = int('128')", "TAIL = 16")]:
    assert text.count(a) == 1
    text = text.replace(a, b)
wrapper = Path(__file__).with_name("selector.py.in").read_text()
wrapper = "\n" + Path(__file__).with_name("graph.py").read_text() + "\n" + wrapper
for mode, steps in (("direct", 0), ("graph", 4)):
    code = text + wrapper.replace("@STEPS@", str(steps))
    compile(code, "compress.py", "exec")
    assert len(code.encode()) < 1 << 20
    dst = Path(mode)
    dst.mkdir()
    (dst / "compress.py").write_text(code)
    shutil.copyfile(src / "assets.pt", dst / "assets.pt")
    print(mode, len(code.encode()), hashlib.sha256(code.encode()).hexdigest())
