"""Interleaved rANS in numpy, vectorised over units and lanes (no external codec).

A unit codes P symbol positions x NL lanes (symbols[u, p, lane], uint8 alphabet of 256). State is 32 bit in
[L_LOW, 256 * L_LOW), probabilities have M_BITS bits, renormalisation is bytewise. Decoding step p of lane l first
decodes a symbol from the state, then reads bytes while the state is below L_LOW (at most two bytes occur in a valid
stream; the decoder allows MAX_ROUNDS so a corrupted state still terminates).

Two byte layouts share the same coder:
  shared  one byte stream per unit, bytes in decoder read order (step, round, lane). One flipped bit changes how many
          bytes a lane consumes, so every later read of every lane is misaligned: errors run to the end of the unit.
  lane    one byte stream per lane (lengths kept in the unit header): a flip only disturbs its own lane.

Decoders report instead of raising: `oob` (a read past the stream end, which a bounds-checked decoder rejects) and
`final_ok` (every lane ends at the encoder's start state and the stream is fully consumed; a free sanity check that
production decoders usually do not run).
"""
import numpy as np

M_BITS = 12
M = 1 << M_BITS
L_LOW = 1 << 23
NSYM = 256
MAX_ROUNDS = 4


def normalize_freqs(counts):
    """counts [B, 256] int -> freq [B, 256] int64 summing to M, >= 1 wherever counts > 0."""
    counts = np.asarray(counts, np.int64)
    total = counts.sum(-1, keepdims=True)
    if (total == 0).any():
        raise ValueError("empty histogram")
    f = (counts * M) // total
    f = np.where(counts > 0, np.maximum(f, 1), 0)
    diff = M - f.sum(-1)
    for b in np.flatnonzero(diff != 0):
        d = int(diff[b])
        row = f[b]
        if d > 0:
            row[int(np.argmax(row))] += d
        else:
            while d < 0:
                i = int(np.argmax(row))
                take = min(-d, int(row[i]) - 1)
                row[i] -= take
                d += take
    return f


def cum_of(freq):
    return np.cumsum(freq, axis=-1) - freq


def slot_table(freq):
    """freq [..., 256] (each row sums to M) -> slot2sym [..., M] uint8."""
    flat = freq.reshape(-1, NSYM)
    out = np.empty((flat.shape[0], M), np.uint8)
    ar = np.arange(NSYM, dtype=np.uint8)
    for i in range(flat.shape[0]):
        out[i] = np.repeat(ar, flat[i])
    return out.reshape(*freq.shape[:-1], M)


def histogram_tables(syms, tid, n_tables):
    """Per-unit histograms [U, n_tables, 256] of syms [U, P, NL] using table id tid[p] for position p."""
    U = syms.shape[0]
    counts = np.zeros((U, n_tables, NSYM), np.int64)
    for t in range(n_tables):
        sel = syms[:, np.flatnonzero(tid == t), :].reshape(U, -1)
        for u in range(U):
            counts[u, t] = np.bincount(sel[u], minlength=NSYM)
    return counts


def encode(syms, tid, freq, cum):
    """syms [U, P, NL] uint8; tid [P] table index per position; freq / cum [U, T, 256].
    Returns (final states [U, NL] int64, out_bytes [U, P, 2, NL] uint8, valid [U, P, 2, NL] bool). Within a unit the
    bytes `out_bytes[u][valid[u]]` in C order are the shared stream in decoder read order; the per-lane stream of lane l
    is `out_bytes[u, :, :, l][valid[u, :, :, l]]`."""
    U, P, NL = syms.shape
    x = np.full((U, NL), L_LOW, np.int64)
    out = np.zeros((U, P, 2, NL), np.uint8)
    valid = np.zeros((U, P, 2, NL), bool)
    ar = np.arange(U)[:, None]
    shift = (L_LOW >> M_BITS) << 8
    for p in range(P - 1, -1, -1):
        t = int(tid[p])
        s = syms[:, p, :].astype(np.int64)
        f = freq[ar, t, s]
        c = cum[ar, t, s]
        xmax = shift * f
        e0 = x >= xmax
        b0 = (x & 255).astype(np.uint8)
        x = np.where(e0, x >> 8, x)
        e1 = x >= xmax
        b1 = (x & 255).astype(np.uint8)
        x = np.where(e1, x >> 8, x)
        two = e0 & e1
        out[:, p, 0, :] = np.where(two, b1, b0)
        valid[:, p, 0, :] = e0
        out[:, p, 1, :] = b0
        valid[:, p, 1, :] = two
        x = ((x // f) << M_BITS) + (x % f) + c
    return x, out, valid


def shared_stream(out, valid, u):
    return out[u][valid[u]]


def lane_streams(out, valid, u):
    return [out[u, :, :, l][valid[u, :, :, l]] for l in range(out.shape[3])]


def pad_stack(arrays, fill=0):
    n = max((len(a) for a in arrays), default=0)
    buf = np.full((len(arrays), max(n, 1)), fill, np.uint8)
    lens = np.zeros(len(arrays), np.int64)
    for i, a in enumerate(arrays):
        buf[i, :len(a)] = a
        lens[i] = len(a)
    return buf, lens


def decode_shared(bufs, blen, x0, tid, freq, cum, s2s):
    """bufs [U, B] uint8 (zero padded), blen [U], x0 [U, NL] start states, tid [P], tables [U, T, ...].
    Returns (syms [U, P, NL] uint8, oob [U] bool, final_ok [U] bool)."""
    U, NL = x0.shape
    P = len(tid)
    x = np.asarray(x0, np.int64).copy()
    ptr = np.zeros(U, np.int64)
    oob = np.zeros(U, bool)
    out = np.empty((U, P, NL), np.uint8)
    ar = np.arange(U)[:, None]
    bmax = bufs.shape[1]
    for p in range(P):
        t = int(tid[p])
        slot = x & (M - 1)
        s = s2s[ar, t, slot].astype(np.int64)
        out[:, p, :] = s
        x = freq[ar, t, s] * (x >> M_BITS) + slot - cum[ar, t, s]
        for _ in range(MAX_ROUNDS):
            need = x < L_LOW
            if not need.any():
                break
            cs = np.cumsum(need, axis=1)
            idx = ptr[:, None] + cs - 1
            oob |= (need & (idx >= blen[:, None])).any(1)
            byte = bufs[ar, np.minimum(idx, bmax - 1)].astype(np.int64)
            x = np.where(need, (x << 8) | byte, x)
            ptr += cs[:, -1]
    final_ok = ((x == L_LOW).all(1)) & (ptr == blen) & ~oob
    return out, oob, final_ok


def decode_lane(bufs, lstart, llen, x0, tid, freq, cum, s2s):
    """Per-lane streams: lane l of unit u reads bufs[u, lstart[u, l] : lstart[u, l] + llen[u, l]]."""
    U, NL = x0.shape
    P = len(tid)
    x = np.asarray(x0, np.int64).copy()
    ptr = np.zeros((U, NL), np.int64)
    oob = np.zeros(U, bool)
    out = np.empty((U, P, NL), np.uint8)
    ar = np.arange(U)[:, None]
    bmax = bufs.shape[1]
    for p in range(P):
        t = int(tid[p])
        slot = x & (M - 1)
        s = s2s[ar, t, slot].astype(np.int64)
        out[:, p, :] = s
        x = freq[ar, t, s] * (x >> M_BITS) + slot - cum[ar, t, s]
        for _ in range(MAX_ROUNDS):
            need = x < L_LOW
            if not need.any():
                break
            oob |= (need & (ptr >= llen)).any(1)
            idx = np.minimum(lstart + ptr, bmax - 1)
            byte = bufs[ar, idx].astype(np.int64)
            x = np.where(need, (x << 8) | byte, x)
            ptr += need
    final_ok = ((x == L_LOW).all(1)) & ((ptr == llen).all(1)) & ~oob
    return out, oob, final_ok
