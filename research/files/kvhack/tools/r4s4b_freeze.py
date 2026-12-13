#!/usr/bin/env python3
"""Freeze r4s4b.py into a file that needs no environment variables.

    python kvhack/tools/r4s4b_freeze.py --keep 0.20 --step-k 4.8 --step-v 4.4 --out kvhack/solutions/r4s4b_frozen.py

The winner's keep fraction and steps become literals, the rank is fixed at 0 (no truncation), and the assets path
falls back to `assets.pt` next to the file, so `r4s4b_frozen.py` + `assets.pt` is the whole deliverable. Prints the
sha256 of both, and refuses to write a file that still reads any of those knobs from the environment.
"""
import argparse
import hashlib
import os

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "solutions", "r4s4b.py")
KNOBS = ("KVH_KEEP", "KVH_KEEP_SPEC", "KVH_STEP_K", "KVH_STEP_V", "KVH_TAILSTEP", "KVH_S4B_R")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", type=float, required=True)
    ap.add_argument("--step-k", type=float, required=True)
    ap.add_argument("--step-v", type=float, required=True)
    ap.add_argument("--tailstep", type=float, default=0.5)
    ap.add_argument("--assets", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    s = open(SRC).read()
    subs = [
        ('        self.keep = float(os.environ.get("KVH_KEEP", "0.2"))\n',
         '        self.keep = %r\n' % float(a.keep)),
        ('        self.rank = int(os.environ.get("KVH_S4B_R", "0") or 0)  # 0 = every coordinate (the reference codec)\n',
         '        self.rank = 0  # no truncation: the rank sweep lost 4 items at 124x (see reports/r4_s4.json)\n'),
        ('        self.spec = parse_spec(os.environ.get("KVH_KEEP_SPEC", ""))\n',
         '        self.spec = []\n'),
        ('        self.step = (float(os.environ.get("KVH_STEP_K", "0.5")), float(os.environ.get("KVH_STEP_V", "0.7")))\n',
         '        self.step = (%r, %r)\n' % (float(a.step_k), float(a.step_v))),
        ('        self.tailstep = float(os.environ.get("KVH_TAILSTEP", "0.5"))\n',
         '        self.tailstep = %r\n' % float(a.tailstep)),
    ]
    for old, new in subs:
        assert old in s, "source line changed: " + old[:60]
        s = s.replace(old, new, 1)
    for k in KNOBS:
        assert 'os.environ.get("%s"' % k not in s, "an env read survived: " + k
    with open(a.out, "w") as f:
        f.write(s)
    for p in ([a.out, a.assets] if a.assets else [a.out]):
        n = os.path.getsize(p)
        print(p, n, "B", "%.1f MiB" % (n / 2**20), "sha256", hashlib.sha256(open(p, "rb").read()).hexdigest())


if __name__ == "__main__":
    main()
