"""Baseline: symmetric int8 with one scale per (layer, key/value, head, channel), then zlib."""
import struct
import zlib

import numpy as np


def encode(kv):
    scale = np.maximum(np.abs(kv).max(axis=3, keepdims=True) / 127, 1e-8).astype(np.float16)
    scale = np.maximum(scale, np.finfo(np.float16).smallest_subnormal)
    q = np.clip(np.rint(kv / scale.astype(np.float32)), -127, 127).astype(np.int8)
    body = zlib.compress(scale.tobytes() + np.moveaxis(q, 3, 4).tobytes(), 6)
    return struct.pack("<5I", *kv.shape) + body


def decode(blob):
    l, two, h, t, d = struct.unpack_from("<5I", blob)
    raw = zlib.decompress(blob[20:])
    n = l * two * h * d
    scale = np.frombuffer(raw, np.float16, n).reshape(l, two, h, 1, d).astype(np.float32)
    q = np.frombuffer(raw, np.int8, offset=2 * n).reshape(l, two, h, d, t)
    return np.moveaxis(q, 4, 3) * scale
