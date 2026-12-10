#!/usr/bin/env python3
"""Interleaved A/B of two commands: ABBA order, noise from A against itself, pass only when the gain is 3x the noise.

    tools/ab.py --arm A='<cmd>' --arm B='<cmd>' [--order abba] [--repeat 2] [--value time|stdout] [--higher-is-better]

Each sample runs one arm in a shell. The value is its wall time, or with --value stdout the last number it prints
(a score, bytes, seconds it measured itself). Every sample is printed and kept: an arm is never dropped once run.
Noise N = mean over rounds of |first A - last A| / mean(A); gain G = relative improvement of B over A.
Exit 0 when G >= 3N, 1 when not, 2 when an arm failed or the arguments are wrong.
"""
import argparse
import re
import statistics
import subprocess
import sys
import time


def fail(msg):
    print(f"ab: {msg}", file=sys.stderr)
    sys.exit(2)


def sample(cmd, how):
    t0 = time.perf_counter()
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if p.returncode:
        fail(f"`{cmd}` exited {p.returncode}: {(p.stderr.strip().splitlines() or [''])[-1][:200]}")
    if how == "time":
        return dt
    nums = re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", p.stdout)
    if not nums:
        fail(f"`{cmd}` printed no number")
    return float(nums[-1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="append", required=True, metavar="NAME=CMD")
    ap.add_argument("--order", default="abba", choices=["abba"])
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--value", default="time", choices=["time", "stdout"])
    ap.add_argument("--higher-is-better", action="store_true")
    a = ap.parse_args()
    arms = dict(x.split("=", 1) for x in a.arm if "=" in x)
    if len(arms) != 2 or len(a.arm) != 2 or a.repeat < 1:
        ap.error("give exactly two --arm NAME=CMD and --repeat >= 1")
    (na, ca), (nb, cb) = arms.items()
    got = {na: [], nb: []}
    pairs = []
    i = 0
    for r in range(a.repeat):
        first = None
        for name, cmd in ((na, ca), (nb, cb), (nb, cb), (na, ca)):
            v = sample(cmd, a.value)
            got[name].append(v)
            print(f"{i:>3}  round {r}  {name:<8} {v:.6g}", flush=True)
            i += 1
            if name == na:
                if first is None:
                    first = v
                else:
                    pairs.append(abs(first - v))
    ma, mb = statistics.mean(got[na]), statistics.mean(got[nb])
    noise = statistics.mean(pairs) / abs(ma) if ma else float("inf")
    gain = ((mb - ma) if a.higher_is_better else (ma - mb)) / abs(ma) if ma else float("-inf")
    ok = gain >= 3 * noise and gain > 0
    print(f"mean {na} {ma:.6g}  mean {nb} {mb:.6g}  gain G {gain:+.4f}  noise N {noise:.4f}  "
          f"{'PASS' if ok else 'FAIL'}: needs G >= 3N = {3 * noise:.4f}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
