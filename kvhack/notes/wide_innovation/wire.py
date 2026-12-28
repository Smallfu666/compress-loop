"""Little-endian Elias–Fano addresses and three-bit signed levels, one pad per unit."""
import struct

import numpy as np

WIDTHS = (512, 768) * 36
HEADER = struct.Struct("<4sII72I")
MAGIC = b"WI01"
MAX_N = 32768


def size(u, k):
    if not 0 <= k <= u:
        raise ValueError("invalid correction count")
    if not k:
        return 0, 0, 0
    b = (u // k).bit_length() - 1
    high = ((u - 1) >> b) + k
    return b, high, (k * (b + 3) + high + 7) // 8


def capacity(u, budget):
    if not u:
        return 0
    return min(u, max(0, max((8 * budget - ((u - 1) >> b)) // (b + 4)
                             for b in range(u.bit_length()))))


def pack(u, indices, codes):
    k = len(indices)
    b, high, length = size(u, k)
    if len(codes) != k:
        raise ValueError("missing codes")
    if not k:
        return b""
    if (indices[0] < 0 or indices[-1] >= u or
            np.any(indices[1:] <= indices[:-1]) or np.any((codes < 0) | (codes > 7))):
        raise ValueError("invalid sparse support or codes")
    bits = np.zeros(8 * length, dtype=np.uint8)
    bits[:k*b].reshape(k, b)[:] = (indices[:, None] >> np.arange(b)) & 1
    bits[k*b + (indices >> b) + np.arange(k)] = 1
    start = k*b + high
    bits[start:start + 3*k].reshape(k, 3)[:] = (codes[:, None] >> np.arange(3)) & 1
    return np.packbits(bits, bitorder="little").tobytes()


def unpack(u, k, data):
    b, high, length = size(u, k)
    if len(data) != length:
        raise ValueError("wrong body size")
    if not k:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    bits = np.unpackbits(np.frombuffer(data, np.uint8), bitorder="little")
    start = k*b + high
    ones = np.flatnonzero(bits[k*b:start])
    if len(ones) != k or bits[start + 3*k:].any():
        raise ValueError("bad high vector or padding")
    low = bits[:k*b].reshape(k, b) @ (1 << np.arange(b))
    indices = ((ones - np.arange(k)) << b) | low
    if indices[-1] >= u or np.any(indices[1:] <= indices[:-1]):
        raise ValueError("noncanonical support")
    codes = bits[start:start + 3*k].reshape(k, 3) @ np.array([1, 2, 4])
    return indices, codes


def parse(data):
    if len(data) < HEADER.size:
        raise ValueError("missing header")
    magic, n, sink, *counts = HEADER.unpack_from(data)
    if magic != MAGIC or not 1 <= n <= MAX_N or not 0 < sink <= 147456:
        raise ValueError("invalid header")
    sizes = [size((n - 1) * d, k)[2] for d, k in zip(WIDTHS, counts, strict=True)]
    if HEADER.size + sink + sum(sizes) != len(data) or len(data) > 244 * n:
        raise ValueError("invalid packet length")
    offset = HEADER.size + sink
    bodies = []
    for d, k, length in zip(WIDTHS, counts, sizes, strict=True):
        bodies.append(unpack((n - 1) * d, k, data[offset:offset + length]))
        offset += length
    return n, data[HEADER.size:HEADER.size + sink], bodies
