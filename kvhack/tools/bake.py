"""Turn a tunable solution into a submission: replace os.environ.get("KVH_*", default) with fixed literals.

Usage: python tools/bake.py solutions/v2.py out/compress.py KVH_TIERS=1.0:2 KVH_POOL=7
"""
import ast
import re
import sys

src, dst, *pairs = sys.argv[1:]
vals = dict(p.split("=", 1) for p in pairs)
text = open(src).read()
used = set()


def sub(m):
    used.add(m.group(1))
    return repr(vals.get(m.group(1), m.group(2)))


text = re.sub(r'os\.environ\.get\("(KVH_\w+)", "([^"]*)"\)', sub, text)
unknown = set(vals) - used
assert not unknown, f"not in the source: {unknown}"
assert "os.environ" not in text, "an environment lookup is left"
if not re.search(r"\bos\.", text):
    text = text.replace("import os\n", "")
ast.parse(text)
open(dst, "w").write(text)
print("baked", dst, {k: vals.get(k, "default") for k in sorted(used)})
