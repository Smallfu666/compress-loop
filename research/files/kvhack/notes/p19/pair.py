"""P19 pairing: P08's pair.py with RULER 4k. python pair.py ARM CONTROL C30_DIR BASE_DIR"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "p08"))
import pair  # noqa: E402

pair.FILES["r4"] = ("r4_c30_side.jsonl", "r4.jsonl")

if __name__ == "__main__":
    pair.main(*sys.argv[1:])
