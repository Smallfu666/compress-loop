"""P19: P08's driver with RULER 4k dev2 added. Run from kvhack/: python -u notes/p19/run.py SOLUTION OUT --sets ..."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "p08"))
import run as p08  # noqa: E402

# RULER 4k dev2 (`--skip 2 --per-task 2`), [3::4]: not used by c36 (#93), cached as c30_side.
p08.SETS["r4"] = (4096, None, slice(3, None, 4))

if __name__ == "__main__":
    p08.main()
