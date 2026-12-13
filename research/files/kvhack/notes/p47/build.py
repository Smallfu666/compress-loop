"""Assemble an offline single-file candidate using the previously checked archive."""
import hashlib
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from notes.p29.screen import BASE, ASSET


def build():
    source = Path("control")
    raw = (source / "compress.py").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == BASE
    assert hashlib.sha256((source / "assets.pt").read_bytes()).hexdigest() == ASSET
    code = raw.decode()
    for old, new in [
        ("class KVCompressor:", "class _Archive:"),
        ("ntail = min(TAIL, nbody)", 'ntail = min(TAIL if self.score == "kvzap" else 16, nbody)'),
        ("return best.amax(2).clamp_min_(", "return (torch.logsumexp(best.float(), 2) - math.log(best.shape[2])).clamp_min_("),
        ('if self.score == "kvzap" else self._recon_scores(kv, info)', 'if self.score == "kvzap" else self._temporary'),
    ]:
        assert code.count(old) == 1, old
        code = code.replace(old, new)
    code += Path(__file__).with_name("router.py.in").read_text()
    compile(code, "compress.py", "exec")
    assert len(code.encode()) < 1 << 20
    dest = Path("route")
    dest.mkdir()
    (dest / "compress.py").write_text(code)
    shutil.copyfile(source / "assets.pt", dest / "assets.pt")
    print(len(code.encode()), hashlib.sha256(code.encode()).hexdigest())


if __name__ == "__main__":
    build()
