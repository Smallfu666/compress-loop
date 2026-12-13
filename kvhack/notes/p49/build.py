"""Construct a fixed carrier and a postfilter that read the same archive."""
from pathlib import Path
import hashlib
import sys
import shutil

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from notes.p29.screen import BASE, ASSET


def write(folder, text):
    dest = Path(folder)
    dest.mkdir()
    compile(text, "compress.py", "exec")
    assert len(text.encode()) < 1 << 20
    (dest / "compress.py").write_text(text)
    print(dest.name, hashlib.sha256(text.encode()).hexdigest(), len(text.encode()), flush=True)


def build():
    raw = Path("control/compress.py").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == BASE
    assert hashlib.sha256(Path("control/assets.pt").read_bytes()).hexdigest() == ASSET
    carrier = raw.decode()
    for old, new in [
        ("TAIL = int('128')", "TAIL = 16"),
        ("self.score = 'kvzap'", 'self.score = "kvzip+"'),
        ("self.keep = float('0.2')", 'self.keep = .066'),
        ("return best.amax(2).clamp_min_(", "return (torch.logsumexp(best.float(), 2) - math.log(best.shape[2])).clamp_min_("),
    ]:
        assert carrier.count(old) == 1, old
        carrier = carrier.replace(old, new)
    write("carrier", carrier)
    shutil.copyfile("control/assets.pt", "carrier/assets.pt")
    code = carrier.replace("class KVCompressor:", "class _Archive:")
    code = code.replace('return dict(w=w, b=b, q=q, scale=', 'return dict(filter=a["filter"], w=w, b=b, q=q, scale=')
    code = code.replace("a = load_assets(path)", 'a = load_assets(path)\n        self.filter = {k: v.to("cuda") for k, v in a["filter"].items()}')
    assert code.count("self.filter =") == 1 and code.count('filter=a["filter"]') == 1
    code += "\n\n" + Path(__file__).with_name("filter.py").read_text()
    code += """

class KVCompressor(_Archive):
    @torch.no_grad()
    def decompress(self, archive):
        return corrected(super().decompress(archive), self.filter)
"""
    write("healed", code)


if __name__ == "__main__":
    build()
