"""Static Laplace rANS. Each interleaved lane emits at most one 24-bit word per symbol."""
from functools import lru_cache
import struct
import zlib

import numpy as np
import torch

MAGIC = b"LI01"
REPACKED = b"LI02"
HEADER = struct.Struct("<4sIIII")
HEAD = 72 * 8 * 130
LANES = 8192
M = 1 << 20
LOW = 1 << 31
BASE = 1 << 24


@lru_cache(maxsize=1)
def tables():
    ratio = 2. ** (np.arange(-200, 201)[:, None] / 16)
    k = np.abs(np.arange(-127, 128))
    p = .5 * (np.exp(-ratio * np.maximum(0, k - .5)) - np.exp(-ratio * (k + .5)))
    p[:, 127] *= 2
    p = np.concatenate((p, np.exp(-127.5 * ratio)), axis=1)
    f = 1 + np.floor((M - 256) * p).astype(np.int64)
    f[np.arange(len(f)), p.argmax(1)] += M - f.sum(1)
    assert (f > 0).all() and (f.sum(1) == M).all()
    start = np.cumsum(f, 1) - f
    index = np.repeat(np.tile(np.arange(256, dtype=np.uint8), len(f)), f.ravel())
    return tuple(torch.from_numpy(x).cuda() for x in (f.ravel(), start.ravel(), index))


def symbols(q):
    return torch.where(q.abs() > 127, 255, q.int() + 127)


def estimate(q, groups):
    freq = tables()[0]
    s = symbols(q)
    bits = 20 - freq[groups.int() * 256 + s].float().log2()
    return (bits + 16 * (s == 255)).sum(dtype=torch.float64) / 8


def compact(x, width):
    return x.cpu().numpy().astype("<i8", copy=False).view(np.uint8).reshape(-1, 8)[:, :width].tobytes()


def expand(data, width):
    arr = np.zeros((len(data) // width, 8), np.uint8)
    arr[:, :width] = np.frombuffer(data, np.uint8).reshape(-1, width)
    return torch.from_numpy(arr.view("<i8").ravel()).cuda()


def encode(q, groups):
    freq, start, _ = tables()
    if q.numel() != groups.numel():
        raise ValueError("wrong class count")
    state = torch.full((LANES,), LOW, device="cuda", dtype=torch.int64)
    words = torch.empty_like(q, dtype=torch.int32)
    emit = torch.empty_like(q, dtype=torch.bool)
    sym = symbols(q)
    for i in reversed(range(0, q.numel(), LANES)):
        block = slice(i, i + LANES)
        idx = groups[block].int() * 256 + sym[block]
        x = state[:idx.numel()]
        f = freq[idx]
        send = x >= f * (BASE * (LOW // M))
        emit[block] = send
        words[block] = x & (BASE - 1)
        y = torch.where(send, x >> 24, x)
        x.copy_((y // f) * M + y % f + start[idx])
    escapes = q[sym == 255].cpu().numpy().astype("<i2", copy=False).tobytes()
    return compact(state, 7), compact(words[emit].long(), 3), escapes


def decode(states, payload, escapes, groups):
    if len(states) != LANES * 7 or len(payload) % 3 or len(escapes) % 2:
        raise ValueError("invalid stream length")
    freq, start, lookup = tables()
    state, words = expand(states, 7), expand(payload, 3)
    if not ((state >= LOW) & (state < LOW * BASE)).all():
        raise ValueError("invalid state")
    ptr = torch.zeros((), device="cuda", dtype=torch.int64)
    q = torch.empty_like(groups, dtype=torch.int16)
    for i in range(0, q.numel(), LANES):
        g = groups[i:i + LANES].int()
        x = state[:g.numel()]
        slot = x & (M - 1)
        s = lookup[g * M + slot.int()].int()
        q[i:i + LANES] = s - 127
        idx = g * 256 + s
        y = freq[idx] * (x >> 20) + slot - start[idx]
        needs = y < LOW
        offsets = torch.cumsum(needs, 0)
        if words.numel():
            take = (ptr + offsets - 1).clamp(0, words.numel() - 1)
            y = torch.where(needs, (y << 24) | words[take], y)
        ptr = ptr + offsets[-1]
        x.copy_(y)
    if int(ptr) != words.numel() or not (state == LOW).all():
        raise ValueError("corrupt rANS stream")
    tails = torch.from_numpy(np.frombuffer(escapes, "<i2").copy()).cuda()
    mask = q == 128
    if int(mask.sum()) != tails.numel() or (tails.int().abs() <= 127).any() or (tails == -32768).any():
        raise ValueError("invalid escapes")
    q[mask] = tails
    return q


def xor(data, reference):
    if len(data) != HEAD or len(reference) != HEAD:
        raise ValueError("wrong first-row length")
    return (int.from_bytes(data, "little") ^ int.from_bytes(reference, "little")).to_bytes(HEAD, "little")


def shrink(head, reference):
    delta = zlib.compress(xor(head, reference), 6)
    return delta if len(delta) < HEAD else head


def restore(data, reference):
    if len(data) == HEAD:
        return data
    if not 0 < len(data) < HEAD:
        raise ValueError("invalid first-row length")
    stream = zlib.decompressobj()
    try:
        delta = stream.decompress(data, HEAD + 1)
    except zlib.error as exc:
        raise ValueError("bad first-row stream") from exc
    if not stream.eof or stream.unused_data or stream.unconsumed_tail:
        raise ValueError("invalid first-row stream boundary")
    return xor(delta, reference)


def pack(n, rate_id, head, streams, magic=MAGIC):
    states, words, escapes = streams
    data = HEADER.pack(magic, n, rate_id, len(words), len(escapes)) + head + states + words + escapes
    return torch.frombuffer(bytearray(data + struct.pack("<I", zlib.crc32(data))), dtype=torch.uint8)


def parse(packet, rates, version=MAGIC):
    if (not isinstance(packet, torch.Tensor) or packet.ndim != 1 or packet.dtype != torch.uint8
            or packet.device.type != "cpu" or not packet.is_contiguous()
            or not HEADER.size + 1 + 7 * LANES + 4 <= packet.numel() <= 64 * 2**20):
        raise ValueError("invalid learned packet")
    buf = packet.numpy().tobytes()
    magic, n, rate, nw, ne = HEADER.unpack_from(buf)
    a = HEADER.size
    c = len(buf) - nw - ne - 4
    b = c - 7 * LANES
    if (magic != version or not 1 <= n <= 32768 or rate >= len(rates)
            or not 0 < b - a <= HEAD or (version == MAGIC and b - a != HEAD)
            or nw % 3 or ne % 2
            or zlib.crc32(buf[:-4]) != int.from_bytes(buf[-4:], "little")):
        raise ValueError("corrupt learned packet")
    return n, rate, buf[a:b], (buf[b:c], buf[c:c + nw], buf[c + nw:-4])
