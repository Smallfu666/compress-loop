"""Create a standalone factorized codec using P24's byte and rotation primitives."""
from pathlib import Path
import hashlib

root = Path(__file__).resolve().parents[2]
src = (root/"solutions/v24.py").read_text()
helpers = src[src.index("import torch"):src.index("def geometry")] + src[src.index("def fit("):src.index("class KVCompressor:")]
text = '"""Full-position dictionaries, two independent K subspaces and one V code."""\n' + helpers
text += Path(__file__).with_name("factor.py.in").read_text()
compile(text, "compress.py", "exec")
if __name__ == "__main__":
    dest = Path(".runs/factorized")
    dest.mkdir()
    (dest/"compress.py").write_text(text)
    print(len(text.encode()), hashlib.sha256(text.encode()).hexdigest())
