"""Measure empirical v10 symbol entropy on CPU, using a separate rANS model per dump."""
import argparse
import math
from collections import Counter

import numpy as np
import torch


def block_counts(block, ntail):
    q = block["q"].numpy()
    group = block["group"].numpy()
    head, row, col = (block[k].numpy() for k in ("head", "row", "col"))
    counts = np.asarray(block["kept_rows"])
    starts = np.cumsum(np.r_[0, counts[:-1]])
    flat = starts[head] + row
    # Uncoded coordinates reconstruct to zero. The padded column supplies the left boundary.
    buckets = np.zeros((counts.sum() + 1, block["width"] + 1), dtype=np.uint8)
    buckets[flat + 1, col + 1] = np.minimum(np.abs(q.astype(np.int32)), 2)
    prev = np.where(row > 0, buckets[flat, col + 1], 0)
    left = buckets[flat + 1, col]
    tail = row >= counts[head] - ntail
    # Count only observed combinations, even if one symbol spans the full int16 range.
    ctx = ((group.astype(np.int64) * 3 + prev) * 3 + left) * 2 + tail
    keys, freq = np.unique((ctx << 16) + q.view(np.uint16), return_counts=True)
    histogram = Counter()
    for key, n in zip(keys.tolist(), freq.tolist()):
        ctx, symbol = divmod(key, 65536)
        ctx, is_tail = divmod(ctx, 2)
        ctx, left_bin = divmod(ctx, 3)
        g, prev_bin = divmod(ctx, 3)
        histogram[g, prev_bin, left_bin, is_tail, symbol] = n
    body_coeffs = int(np.maximum(counts - ntail, 0).sum()) * block["width"]
    return histogram, body_coeffs


def entropy_bits(histogram):
    """Return bit totals for four models and the body's bit cost under the group-only model."""
    bits = []
    body_bits = 0.
    for use_prev, use_left in ((False, False), (True, False), (False, True), (True, True)):
        joint, totals = Counter(), Counter()
        for (g, prev, left, tail, q), n in histogram.items():
            ctx = (g, prev if use_prev else 0, left if use_left else 0)
            joint[ctx, q] += n
            totals[ctx] += n
        price = {k: math.log2(totals[k[0]] / n) for k, n in joint.items()}
        bits.append(sum(n * price[k] for k, n in joint.items()))
        if not use_prev and not use_left:
            body_bits = sum(n * price[(g, 0, 0), q] for (g, _, _, tail, q), n in histogram.items() if not tail)
    return np.array(bits), body_bits


def report(paths):
    names = ("group", "group+prev_row", "group+prev_col", "group+both")
    bit_sums = {k: np.zeros(4) for k in ("K", "V")}
    symbols, shares = Counter(), Counter()
    archive_bytes = logged_bytes = body_coeffs = 0
    body_bits = 0.
    for path in paths:
        dump = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        archive_bytes += dump["archive_bytes"]
        hist = {"K": Counter(), "V": Counter()}
        for (_, kind), block in dump["blocks"].items():
            counts, coeffs = block_counts(block, dump["ntail"])
            hist[kind].update(counts)
            body_coeffs += coeffs
        item_bits = item_body = 0.
        for kind, counts in hist.items():
            bits, body = entropy_bits(counts)
            symbols[kind] += sum(counts.values())
            bit_sums[kind] += bits
            item_bits += bits[0]
            item_body += body
        body_bits += item_body
        log = dump["log"]
        if log is not None:
            logged_bytes += dump["archive_bytes"]
            for stream in ("rans", "mask", "sink", "ms", "rn", "other", "norm_bytes"):
                shares[stream] += log.get(stream, 0)
            if item_bits:
                body_bytes = log["rans"] * item_body / item_bits
                shares["rans body (estimated)"] += body_bytes
                shares["tail (estimated)"] += log["rans"] - body_bytes
            else:
                shares["rans unattributed"] += log["rans"]

    print("Empirical bits/symbol, weighted by coded symbol count within each kind")
    for kind, bits in bit_sums.items():
        rates = bits / symbols[kind] if symbols[kind] else np.full(4, np.nan)
        print(f"{kind} n={symbols[kind]} " + " ".join(f"{name}={r:.6f}" for name, r in zip(names, rates)))
    print(f"Total serialized archive bytes={archive_bytes}")
    total = bit_sums["K"] + bit_sums["V"]
    for name, bits in zip(names[1:], total[1:]):
        saving = (total[0] - bits) / (8 * archive_bytes)
        print(f"{name} potential saving={saving:.4%} of total archive (before extra tables)")
    if body_coeffs:
        print(f"body_bits_per_coefficient={body_bits / body_coeffs:.9f}")
    if logged_bytes:
        streams = ("rans", "mask", "sink", "ms", "rn", "other", "norm_bytes")
        shares["archive overhead"] = logged_bytes - sum(shares[s] for s in streams)
        print(f"KVH_LOG stream shares of {logged_bytes} logged archive bytes")
        for name, size in shares.items():
            print(f"  {name}: {size / logged_bytes:.4%}")
        print("Body and tail share one rANS stream, split in proportion to group-model symbol bits.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dumps", nargs="+", help="one torch symbol dump per item")
    report(parser.parse_args().dumps)
