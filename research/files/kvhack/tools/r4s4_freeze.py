#!/usr/bin/env python3
"""Freeze r4s4.py into a file that needs no environment variables.

    python kvhack/tools/r4s4_freeze.py --q 0.40 --f 2.2204 --out kvhack/solutions/r4s4_frozen.py

The winner's keep fraction and step become literals; the assets path falls back to the codec's own directory, so
`r4s4_frozen.py` + `assets.pt` beside it is the whole deliverable. Prints the sha256 of both.
"""
import argparse
import hashlib
import os
import re

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "solutions", "r4s4.py")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", type=float, required=True)
    ap.add_argument("--f", type=float, required=True)
    ap.add_argument("--assets", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    s = open(SRC).read()
    s = s.replace('Q = 0.40', 'Q = %.4f' % a.q)
    # the two knobs the arm set used become literals; nothing reads them from the environment any more
    s = s.replace('        self.q = float(os.environ.get("KVH_S4_Q", "") or Q)\n',
                  '        self.q = Q\n')
    s = s.replace('        self.full = int(os.environ.get("KVH_S4_FULL", "") or FULL)\n',
                  '        self.full = 0\n')
    s = s.replace('        fv = os.environ.get("KVH_PCA_F", "")\n',
                  '        fv = "%r"\n' % float(a.f))
    s = s.replace('        self.unit = (os.environ.get("KVH_S4_UNIT", "") or UNIT).lower()\n',
                  '        self.unit = UNIT\n')
    s = s.replace('        fk = os.environ.get("KVH_PCA_FK", "")\n        fvv = os.environ.get("KVH_PCA_FV", "")\n'
                  '        self.fk = float(fk) if fk else f\n        self.fv = float(fvv) if fvv else f\n',
                  '        self.fk = self.fv = f\n')
    for k in ("KVH_S4_Q", "KVH_S4_FULL", "KVH_S4_UNIT", "KVH_PCA_F", "KVH_PCA_FK", "KVH_PCA_FV"):
        assert 'os.environ.get("%s"' % k not in s, "an env read survived: " + k
    with open(a.out, "w") as f:
        f.write(s)
    for p in (a.out, a.assets) if a.assets else (a.out,):
        n = os.path.getsize(p)
        print(p, n, "B", "%.1f MiB" % (n / 2**20), "sha256", hashlib.sha256(open(p, "rb").read()).hexdigest())


if __name__ == "__main__":
    main()
