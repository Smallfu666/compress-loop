"""v10: global slot selection, one fixed orthogonal transform per unit, one step per row class, rANS.

Slots are scored by KVzap-Linear during prefill or by KVzip/KVzip+ during compression.
A kept row loses RoPE, is centered and scaled per head, projected onto the fitted basis, rounded at a uniform step
(a smaller one for the tail) and entropy-coded by an interleaved rANS coder; a coordinate whose fixed spread sits far
below the step is not coded at all, since rounding it to zero is already its cheapest code.

Everything fixed lives in one assets.pt (built by tools/pack_v10.py): the KVzap scorer and the fitted basis as int8
with one scale per column, which is re-orthonormalised after loading, and optional layer-by-kind step multipliers.
Env, frozen to literals in the packed file:
KVH_KEEP, KVH_STEP_K, KVH_STEP_V, KVH_TAILSTEP, KVH_RND, KVH_SHRINK, KVH_ROWNORM, KVH_NORM_K, KVH_NORM_V,
KVH_TIERS, KVH_SCORE, KVH_PRED, KVH_CTX_TABLES, KVH_CTX_BUCKETS, KVH_CTX_SCALE_BUCKETS, KVH_CTX_PASSES,
KVH_CTX_MODEL, KVH_SIDE, KVH_PACK2, KVH_ASSETS, KVH_LOG.
"""
import json
import math
import os
import sys
import zlib

import torch
import torch.nn.functional as F

try:
    import tcoder
except ImportError:  # the judge loads this file by path, so its directory is not on sys.path
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import tcoder

THETA = 1_000_000.0
SINK = 4  # first tokens: v8's 4-bit row quantiser, outside the transform
# KVH_SINK_EXACT=1: store the sink tokens' K/V as the original bf16 instead (KVTC App. B.3: compressing
# attention sinks is what collapses accuracy at high ratio). The default "0" leaves every archive unchanged.
SINK_EXACT = os.environ.get("KVH_SINK_EXACT", "0") == "1"
# KVH_SCORE=ea: Expected Attention (arXiv 2510.00636): the closed-form expected attention of future queries, from the
# mean / covariance of the last EA_WINDOW context queries with RoPE averaged over EA_FUTURE positions, times |v|.
EA_WINDOW, EA_FUTURE = 1024, 512
# KVH_MERGE=1: fold each evicted body V row into the nearest kept row, weighted by exp(score) (WeightedKV, KeepKV).
MERGE = os.environ.get("KVH_MERGE", "0") == "1"
# KVH_CONTRAST=1 (ContrastKV, ACL 2026, adapted to KVzap; spec frozen in the issue): one fixed random-token probe replayed
# after the full cache; its max log-attention per (layer, kv head, position) may swap rows inside a boundary band of each
# head's z mask: protect the top 90 % of freely kept rows, refill the rest from the band by rank(Z) + W * rank(N).
CONTRAST = os.environ.get("KVH_CONTRAST", "0") == "1"
CONTRAST_LEN, CONTRAST_SEED, CONTRAST_W = 128, 20261213, float(os.environ.get("KVH_CONTRAST_W", "0.25"))
TAIL = int(os.environ.get("KVH_TAIL", "128"))  # last tokens: always kept, coded with a smaller step
NGRP = 50  # 25 groups per vector kind: clamp(bin, -4, 20) + 4, plus 25 for V
CTX_U_BUCKETS = int(os.environ.get("KVH_CTX_BUCKETS", "8"))
CTX_SCALE_BUCKETS = int(os.environ.get("KVH_CTX_SCALE_BUCKETS", "1"))
CTX_BUCKETS = CTX_U_BUCKETS * CTX_SCALE_BUCKETS
CTX_GROUPS = NGRP * CTX_BUCKETS
CTX_726 = (False, 8, 1)  # previous layer, prediction buckets, scale buckets
CTX_ALPHA = 31  # 63 signed symbols and one int16 escape
CTX_SYMBOLS = 2 * CTX_ALPHA + 2
CTX_MODEL = os.environ.get("KVH_CTX_MODEL", "archive")
SIDE = os.environ.get("KVH_SIDE", "0") == "1"
PARAM_SCALES = 32
PARAM_PHASES = 16
PARAM_ZERO = CTX_ALPHA * PARAM_PHASES
PARAM_LOCATIONS = 2 * PARAM_ZERO + 1
# A feature ID holds the spread group, six uncertainty bits and ten location bits.
PARAM_GROUP_STRIDE = 64 * 1024
PACK2_LAYOUT = "tables"  # the packer can freeze the layout selected by the real-item byte probe
BIN_LO, BIN_HI = -4, 20
REPLAY_CHUNK = 2048
REPLAY_QSUB = 1024
REPEAT_PROMPT = "\n\nRepeat the previous context exactly.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
LM4 = (0.1284, 0.3881, 0.6568, 0.9424, 1.2562, 1.6181, 2.0690, 2.7326)


def hadamard(n):
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / math.sqrt(n)


def rope_cos_sin(n, dim, device):
    # [n, 1, dim/2], to broadcast against a [n, heads, dim/2] half whose first axis is the position
    inv = THETA ** (-torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim)
    ang = torch.arange(n, dtype=torch.float32, device=device)[:, None] * inv[None, :]
    return ang.cos()[:, None], ang.sin()[:, None]


def rope(x, cos, sin, inverse=False):
    # Halves, not interleaved pairs: Qwen3 uses rotate_half with duplicated frequencies.
    half = x.shape[-1] // 2
    a, b = x[..., :half], x[..., half:]
    if inverse:  # undo x -> x*cos + rotate_half(x)*sin
        return torch.cat([a * cos + b * sin, b * cos - a * sin], -1)
    return torch.cat([a * cos - b * sin, b * cos + a * sin], -1)


def _zip(q):
    # Kept as a uint8 tensor: torch.save (pickle protocol 2) stores bytes as latin-1, which UTF-8 doubles.
    c = zlib.compressobj(9, zlib.DEFLATED, -15, 9, zlib.Z_HUFFMAN_ONLY)
    return torch.frombuffer(bytearray(c.compress(q.cpu().numpy().tobytes()) + c.flush()), dtype=torch.uint8)


def _unzip(t, device):
    raw = zlib.decompress(t.cpu().numpy().tobytes(), -15)
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(device)


def _pack4(q):
    q = q.reshape(-1)
    q = torch.cat([q, q.new_zeros(-q.numel() % 2)]).view(-1, 2).to(torch.int32)
    return (q[:, 0] | (q[:, 1] << 4)).to(torch.uint8)


def _unpack4(p, numel, device):
    x = p.to(device).to(torch.int32)
    return torch.stack([x & 15, x >> 4], 1).reshape(-1)[:numel].to(torch.uint8)


def sink_quant(x, raw=False):
    """Pack row-RMS Lloyd-Max codes in nibbles for the side stream or legacy Huffman-only zlib."""
    rms = x.pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-6).half()
    pos = torch.tensor(LM4, device=x.device)
    levels = torch.cat([-pos.flip(0), pos])
    q = torch.bucketize(x / rms.float(), (levels[1:] + levels[:-1]) / 2).to(torch.uint8)
    packed = _pack4(q)
    return dict(q=packed if raw else _zip(packed), rms=rms, m=int(x.shape[0]))


def sink_dequant(d, dim, device):
    m = d["m"]
    if m == 0:
        return torch.zeros(0, dim, device=device)
    pos = torch.tensor(LM4, device=device)
    levels = torch.cat([-pos.flip(0), pos])
    packed = d["raw"] if "raw" in d else _unzip(d["q"], device)
    q = _unpack4(packed, m * dim, device).view(m, dim)
    return levels[q.long()] * d["rms"].to(device).float()


def pack_mask(m):
    rows, n = m.shape
    if n == 0:
        return torch.zeros(rows, 0, dtype=torch.uint8, device=m.device)
    pad = (-n) % 8
    if pad:
        m = torch.cat([m, m.new_zeros(rows, pad)], 1)
    w = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.int16, device=m.device)
    return (m.to(torch.int16).view(rows, -1, 8) * w).sum(-1).to(torch.uint8)


def unpack_mask(p, rows, n):
    if n == 0:
        return torch.zeros(rows, 0, dtype=torch.bool, device=p.device)
    w = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.int16, device=p.device)
    return ((p.to(torch.int16)[:, :, None] & w) > 0).reshape(rows, -1)[:, :n]


def _fold_sink(pairs):
    # Fold each negative Lloyd-Max nibble around its central magnitude. The fold is its own inverse.
    low = ((pairs & 8) == 0).byte() * 7
    high = ((pairs & 128) == 0).byte() * 112
    return pairs ^ low ^ high


def _side_pack(values, *, sink=False):
    x = values.reshape(-1).cpu()
    x = (_fold_sink(x) if sink else x).int()
    planes = torch.stack([(x >> k) & 1 for k in range(values.element_size() * 8)])
    data = zlib.compress(pack_mask(planes).numpy().tobytes(), 1)
    raw = values.reshape(-1).contiguous().view(torch.uint8)
    if len(data) >= raw.numel():
        return raw, False
    return torch.frombuffer(bytearray(data), dtype=torch.uint8).to(values.device), True


def _side_read(data, coded, count, dtype):
    if not coded:
        return data.view(dtype)
    width = dtype.itemsize * 8
    raw = bytearray(zlib.decompress(data.cpu().numpy().tobytes()))
    packed = torch.frombuffer(raw, dtype=torch.uint8).view(width, (count + 7) // 8)
    bits = unpack_mask(packed, width, count)
    x = torch.zeros(count, dtype=torch.int32, device="cpu")
    for k, plane in enumerate(bits):
        x |= plane.int() << k
    return x.to(dtype).to(data.device)


def _pack_norm(codes):
    if codes is None or codes.dtype != torch.int8:
        return codes
    # Raw row codes are signed. A uint8 tensor marks a compressed stream.
    packed = _zip(codes)
    return packed.to(codes.device) if packed.numel() < codes.numel() else codes


def _pack_side(obj):
    stats = [obj["mu"].flatten(), obj.pop("s").flatten()]
    sinks = [block for kind in ("k", "v") for block in obj["sink"][kind]]
    if sinks:
        stats.append(torch.cat([block["rms"] for block in sinks]).flatten())
    obj["mu"], floats = _side_pack(torch.cat(stats).view(torch.int16))
    sink_coded = False
    if sinks:
        raw = torch.cat([block["q"] for block in sinks])
        obj["sink"], sink_coded = _side_pack(raw, sink=True)
    else:
        obj["sink"] = None
    obj["side"] = (floats, sink_coded)
    if "norm" in obj:
        obj["norm"] = tuple(_pack_norm(t) for t in obj["norm"])
    rans = obj["rans"]
    if rans is not None:
        states = rans["states"]
        packed, coded = _side_pack(states)
        if coded:
            rans.update(states=packed, lanes=states.numel())
    return obj


def _unpack_side(wire):
    obj = dict(wire)
    l, h, d, n = obj["layers"], obj["heads"], obj["dim"], obj["nsink"]
    floats, sink_coded = obj["side"]
    count = 2 * l * h
    stats = _side_read(obj["mu"], floats, count * (d + 1 + n), torch.int16).view(torch.float16)
    mu, s, rms = stats.split([count * d, count, count * n])
    obj["mu"], obj["s"] = mu.view(l, 2, h, d), s.view(l, 2, h)
    sinks = dict(k=[], v=[])
    if n:
        stride = (n * h * d + 1) // 2
        raw = _side_read(obj["sink"], sink_coded, 2 * l * stride, torch.uint8)
        if sink_coded:
            raw = _fold_sink(raw)
        for i, (q, scale) in enumerate(zip(raw.split(stride), rms.split(n * h))):
            sinks["kv"[i // l]].append(dict(raw=q, rms=scale.view(-1, 1), m=n * h))
    obj["sink"] = sinks
    if "norm" in obj:
        obj["norm"] = tuple(_unzip(t, t.device).view(torch.int8) if t is not None and t.dtype == torch.uint8 else t
                            for t in obj["norm"])
    rans = obj["rans"]
    if rans is not None and "lanes" in rans:
        obj["rans"] = dict(rans, states=_side_read(rans["states"], True, rans["lanes"], torch.int32))
    return obj


def _mask_model(bits):
    # Each lane starts at a tile boundary with a zero left neighbor.
    left = torch.zeros_like(bits)
    left[:, :, 1:] = bits[:, :, :-1]
    after_one = left.sum((1, 2))
    ones = bits.sum((1, 2))
    both = (bits & left).sum((1, 2))
    total = torch.stack((bits[0].numel() - after_one, after_one), 1)
    count = torch.stack((ones - both, both), 1)
    # p[row, left_bit] is the frequency of a one out of 4096.
    p = ((4096 * count + total // 2) // total.clamp_min(1)).clamp(1, 4095)
    rate = -(count * (p / 4096).log2() + (total - count) * (1 - p / 4096).log2()).sum(1)
    return p, rate


def _encode_mask2(packed, n, ntail=0):
    rows = packed.shape[0]
    if rows == 0:
        return packed
    main = n - ntail
    mask = unpack_mask(packed.cpu(), rows, n)
    if ntail and not mask[:, main:].all():
        return packed
    if main == 0:
        return packed.new_empty(0)
    width = min(main, 512)
    bits = F.pad(mask[:, :main], (0, -main % width)).reshape(rows, -1, width)
    delta = bits.clone()
    delta[1:] ^= bits[:-1]
    p, rate = _mask_model(bits)
    pd, rd = _mask_model(delta)
    use_delta = rd < rate
    bits = torch.where(use_delta[:, None, None], delta, bits)
    p = torch.where(use_delta[:, None], pd, p)
    tiles = bits.shape[1]
    bits = bits.reshape(-1, width).T.contiguous()
    p0, p1 = p.repeat_interleave(tiles, dim=0).unbind(1)
    # Binary rANS uses 12 probability bits and emits one 16-bit word on renormalization.
    state = torch.full_like(p0, 1 << 15)
    words = []
    for t in reversed(range(width)):
        one = torch.where(bits[t - 1], p1, p0) if t else p0
        freq = torch.where(bits[t], one, 4096 - one)
        start = torch.where(bits[t], 4096 - one, 0)
        emit = state >= (freq << 19)
        words.append(state[emit].to(torch.int16))
        state = torch.where(emit, state >> 16, state)
        state = ((state // freq) << 12) + (state % freq) + start
    p[:, 0] |= use_delta.long() << 12
    coded = torch.cat((state.int().view(torch.uint8), p.short().flatten().view(torch.uint8),
                       torch.cat(words[::-1]).view(torch.uint8)))
    return coded.to(packed.device) if coded.numel() < packed.numel() else packed


def _decode_mask2(packed, rows, n, ntail):
    if packed.ndim == 2:
        return unpack_mask(packed, rows, n)
    main = n - ntail
    if not main:
        return torch.ones(rows, n, dtype=torch.bool, device=packed.device)
    width = min(main, 512)
    tiles = (main + width - 1) // width
    lanes = rows * tiles
    data = packed.cpu()
    state = data[:4 * lanes].view(torch.int32).long()
    end = 4 * (lanes + rows)
    p = data[4 * lanes:end].view(torch.int16).long().view(rows, 2)
    use_delta = (p[:, 0] >> 12).tolist()
    p[:, 0] &= 4095
    p0, p1 = p.repeat_interleave(tiles, dim=0).unbind(1)
    words = data[end:].view(torch.int16)
    bits = torch.empty(width, lanes, dtype=torch.bool)
    cursor = 0
    one = p0
    for t in range(width):
        slot = state & 4095
        bit = slot >= 4096 - one
        bits[t] = bit
        freq = torch.where(bit, one, 4096 - one)
        state = freq * (state >> 12) + slot - torch.where(bit, 4096 - one, 0)
        pull = state < (1 << 15)
        size = int(pull.sum())
        state[pull] = (state[pull] << 16) | (words[cursor:cursor + size].long() & 65535)
        cursor += size
        one = torch.where(bit, p1, p0)
    if cursor != words.numel() or not (state == (1 << 15)).all():
        raise ValueError("corrupt pack2 mask")
    mask = bits.T.contiguous().view(rows, -1)[:, :main]
    for row, used in enumerate(use_delta):
        if used:
            mask[row] ^= mask[row - 1]
    return F.pad(mask, (0, ntail), value=True).to(packed.device)


def _pack2_fields(obj):
    mask = _encode_mask2(obj["mask"], obj["n"] - obj["nsink"], obj["ntail"])
    return dict(obj, mask=mask)


def _blob_parts(obj):
    # The directory records tensor shapes and dtypes. Align slices for typed views on load.
    parts = []
    padding = obj["mu"].new_zeros(7, dtype=torch.uint8)
    length = 0

    def describe(value):
        nonlocal length
        if isinstance(value, torch.Tensor):
            pad = -length % 8
            if pad:
                parts.append(padding[:pad])
            raw = value.contiguous().reshape(-1).view(torch.uint8)
            parts.append(raw)
            length += pad + raw.numel()
            return {"t": [str(value.dtype).split(".")[-1], list(value.shape)]}
        if isinstance(value, dict):
            return {k: describe(v) for k, v in value.items()}
        if isinstance(value, tuple):
            return {"tuple": [describe(v) for v in value]}
        if isinstance(value, list):
            return [describe(v) for v in value]
        return value

    directory = zlib.compress(json.dumps(describe(obj), separators=(",", ":")).encode())
    footer = directory + len(directory).to_bytes(4, "little")
    parts.append(torch.frombuffer(bytearray(footer), dtype=torch.uint8))
    return length + len(footer), parts


def _pack2_blob(obj, *, compact_tables=True):
    length, parts = _blob_parts(obj)
    dev = obj["mu"].device
    rans = obj["rans"]
    if compact_tables and rans is not None:
        if obj.get("pred") == "ctx":
            fields = ("sizes", "freq") if "freq" in rans else ("sizes",)
            if "param" in rans:
                fields = ("sizes", "cells", "param")
        else:
            fields = ("alpha", "used", "freq")
        raw = b"".join(rans[k].cpu().contiguous().numpy().tobytes() for k in fields)
        coded = zlib.compress(raw)
        if len(coded) < len(raw):
            stream = {k: v for k, v in rans.items() if k not in fields}
            stream["tables"] = torch.frombuffer(bytearray(coded), dtype=torch.uint8)
            new_length, new_parts = _blob_parts(dict(obj, rans=stream))
            # A full ZIP alignment block covers padding at the end of the storage.
            if new_length + 64 <= length:
                parts = new_parts
    return {"pack2": torch.cat([p.to(dev, non_blocking=True) for p in parts])}


def _unpack2_blob(blob):
    size = int.from_bytes(blob[-4:].cpu().tolist(), "little")
    directory = json.loads(zlib.decompress(blob[-(size + 4):-4].cpu().numpy().tobytes()))
    at = 0

    def restore(value):
        nonlocal at
        if isinstance(value, dict):
            if "t" in value:
                name, shape = value["t"]
                dtype = getattr(torch, name)
                at += -at % 8
                end = at + math.prod(shape) * dtype.itemsize
                tensor = blob[at:end].view(dtype).view(shape)
                at = end
                return tensor
            if "tuple" in value:
                return tuple(restore(v) for v in value["tuple"])
            return {k: restore(v) for k, v in value.items()}
        if isinstance(value, list):
            return [restore(v) for v in value]
        return value

    obj = restore(directory)
    if at != blob.numel() - size - 4:
        raise ValueError("invalid pack2 directory")
    rans = obj["rans"]
    if rans is not None and "tables" in rans:
        raw = zlib.decompress(rans.pop("tables").cpu().numpy().tobytes())
        tables = torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(blob.device)
        if obj.get("ctx_model") == "param":
            sizes, cells = tables[:-2 * NGRP].view(torch.int32).chunk(2)
            rans.update(sizes=sizes, cells=cells, param=tables[-2 * NGRP:])
        elif obj.get("pred") == "ctx":
            _, u_buckets, scale_buckets = obj.get("ctx_spec", CTX_726)
            groups = NGRP * u_buckets * scale_buckets
            end = groups * 4
            rans["sizes"] = tables[:end].view(torch.int32)
            if tables.numel() > end:
                rans["freq"] = tables[end:].view(torch.int16).view(groups, CTX_SYMBOLS)
        else:
            rans["alpha"] = tables[:NGRP]
            rans["used"] = tables[NGRP:2 * NGRP]
            rans["freq"] = tables[2 * NGRP:].view(torch.int16)
    return obj


def _nbytes(x):
    if isinstance(x, torch.Tensor):
        return x.numel() * x.element_size()
    if isinstance(x, dict):
        return sum(_nbytes(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return sum(_nbytes(v) for v in x)
    return 0


def load_assets(path):
    # Every fixed parameter is in one file (built by tools/pack_v10.py) rather than recomputed: __init__ has to be
    # deterministic in both judge processes, and the judge allows exactly one assets file.
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"v10 needs its fixed parameters at {path}; build them with kvhack/tools/pack_v10.py, or set KVH_ASSETS "
            "to that assets.pt")
    a = torch.load(path, map_location="cpu", weights_only=True)
    w, b = a["w"].float().contiguous(), a["b"].float().contiguous()
    if w.dim() != 3 or b.shape != w.shape[:2]:
        raise ValueError(f"{path}: expected w [layers, kv_heads, hidden] and b [layers, kv_heads], "
                         f"got {tuple(w.shape)} and {tuple(b.shape)}")
    q, scale, var, unit = a["q"], a["scale"], a["var"], a["unit"]
    if q.dtype != torch.int8 or q.dim() not in (4, 5) or q.shape[1] != 2 or q.shape[-1] != q.shape[-2]:
        raise ValueError(f"{path}: q must be int8 [layers, 2, (heads), dim, dim], "
                         f"got {q.dtype} {tuple(q.shape)}")
    if unit not in ("head", "layer") or (unit == "head") != (q.dim() == 5):
        raise ValueError(f"{path}: unit {unit!r} does not match q {tuple(q.shape)}")
    if tuple(scale.shape) != tuple(q.shape[:-2]) + (q.shape[-1],):
        raise ValueError(f"{path}: scale must hold one value per column, got {tuple(scale.shape)} "
                         f"for q {tuple(q.shape)}")
    if tuple(var.shape) != tuple(q.shape[:-1]):
        raise ValueError(f"{path}: var must be [layers, 2, (heads), dim], got {tuple(var.shape)}")
    if q.shape[0] != w.shape[0]:
        raise ValueError(f"{path}: {w.shape[0]} scorer layers but {q.shape[0]} basis layers")
    mult = a.get("mult")
    if mult is not None:
        if mult.shape != (w.shape[0], 2) or not (mult.isfinite() & (mult > 0)).all():
            raise ValueError(f"{path}: mult must hold one finite positive K and V multiplier per layer")
        mult = mult.tolist() if (mult != 1).any() else None
    pred = a.get("pred")
    if pred is not None and "deflated_weights" in pred:
        payload = bytearray(zlib.decompress(pred.pop("deflated_weights").numpy().tobytes()))
        flat = torch.frombuffer(payload, dtype=torch.float16) if payload else torch.empty(0, dtype=torch.float16)
        shapes = pred.pop("weight_shapes")
        blocks = flat.split([math.prod(shape) for shape in shapes.values()])
        pred["weights"] = {key: block.view(shapes[key]) for key, block in zip(shapes, blocks)}
    return dict(w=w, b=b, q=q, scale=scale.float(), var=var.float(), unit=unit, mult=mult,
                pred=pred, ctx_freq=a.get("ctx_freq"))


def pred_sources(key, order, previous):
    l, j, h = key
    sources = [(l, 1 - j, h)] if "KV"[j] == order[1] else []
    sources.extend((l, j, earlier) for earlier in range(h))
    if previous and l:
        sources.append((l - 1, j, h))
    return sources


def _ctx_strength(x):
    # The last feature is the constant in the mean predictor.
    return x[:, :-1].abs().mean(1, keepdim=True)


def _ctx_bucket(u):
    center = CTX_U_BUCKETS // 2
    resolution = 2 if CTX_U_BUCKETS == 8 else 4
    return (resolution * u).round().clamp_(1 - center, center - 1).short() + center


def _param_location(u):
    return (u * PARAM_PHASES).round().clamp_(-PARAM_ZERO, PARAM_ZERO).int() + PARAM_ZERO


def _param_tables():
    # Integrate over the absolute signed literals. Both outside tails belong to the escape.
    loc = (torch.arange(PARAM_LOCATIONS, dtype=torch.float64, device="cpu") / PARAM_PHASES) - CTX_ALPHA
    edges = torch.arange(-CTX_ALPHA, CTX_ALPHA + 2, dtype=torch.float64, device="cpu") - 0.5
    distance = edges - loc[:, None]
    tables = torch.empty(3, PARAM_SCALES, PARAM_LOCATIONS, CTX_SYMBOLS, dtype=torch.int16, device="cpu")
    for scale in range(PARAM_SCALES):
        x = distance / (2 ** ((scale - 16) / 4))
        normal = torch.erfc(x / -math.sqrt(2)) * 0.5
        tail = (-math.sqrt(2) * x.abs()).exp() * 0.5
        laplace = torch.where(x >= 0, 1 - tail, tail)
        cdf = torch.stack((normal, (normal + laplace) * 0.5, laplace))
        prob = torch.cat((cdf.diff(dim=-1), 1 - cdf[..., -1:] + cdf[..., :1]), -1)
        freq = (4096 * prob).round().int().clamp_min_(1)
        freq.scatter_add_(-1, freq.argmax(-1, keepdim=True), 4096 - freq.sum(-1, keepdim=True, dtype=torch.int32))
        tables[:, scale] = freq
    return tables.view(-1, CTX_SYMBOLS)


def _param_parts(ids):
    location = ids & 1023
    uncertainty = (ids >> 10) & 63
    fit_group = (ids // PARAM_GROUP_STRIDE) * 2 + (uncertainty > 0).int()
    return location, uncertainty, fit_group


def _param_cell(choice, location, uncertainty):
    # Without a scale head the fitted index is absolute. With it, 16 means unit multiplier.
    scale = choice % PARAM_SCALES
    scale = torch.where(uncertainty > 0, (scale + uncertainty - 17).clamp(0, 31), scale)
    return (choice // PARAM_SCALES * PARAM_SCALES + scale) * PARAM_LOCATIONS + location


def _param_fit(symbols, groups, cost):
    # Bound the fit cost on long items. Take one sample from each equal-sized interval.
    sample_q, sample_ids = [], []
    for q, ids in zip(symbols, groups):
        if q.numel() > 4096:
            i = torch.arange(4096, dtype=torch.int64, device=q.device)
            start = i * q.numel() // 4096
            width = (i + 1) * q.numel() // 4096 - start
            # Vary the offset so repeated channels do not always occupy the sampled position.
            index = start + ((i * 2654435761) % 2147483647) % width
            q, ids = q[index], ids[index]
        sample_q.append(q)
        sample_ids.append(ids)
    q, ids = torch.cat(sample_q).cpu(), torch.cat(sample_ids).cpu()
    location, uncertainty, group = _param_parts(ids)
    symbol = _ctx_symbol(q)
    choices = torch.arange(3 * PARAM_SCALES, dtype=torch.int32, device="cpu")
    totals = torch.zeros(2 * NGRP, len(choices), dtype=torch.int64, device="cpu")
    for start in range(0, len(q), 8192):
        rows = slice(start, start + 8192)
        cell = _param_cell(choices, location[rows, None], uncertainty[rows, None])
        loss = cost[cell * CTX_SYMBOLS + symbol[rows, None]]
        totals.index_add_(0, group[rows], loss.long())
    # Fall back to the spread prior for groups absent from the sample.
    base = torch.arange(NGRP, device="cpu") % 25
    prior = torch.stack(((16 + (base - 4) * 2).clamp(0, 31), torch.full_like(base, 16)), 1)
    return torch.where(totals.sum(1) == 0, prior.flatten(), totals.argmin(1)).byte().to(groups[0].device)


def _param_encode(symbols, groups, freq, cost):
    params = _param_fit(symbols, groups, cost)
    used = torch.zeros(len(freq), dtype=torch.bool, device=freq.device)
    cells = []
    for ids in groups:
        location, uncertainty, group = _param_parts(ids)
        cell = _param_cell(params[group].int(), location, uncertainty)
        used[cell] = True
        cells.append(cell)
    active = used.nonzero().flatten().int()
    rank = used.cumsum(0, dtype=torch.int32) - 1
    dense = [rank[cell] for cell in cells]
    wire = _ctx_encode(symbols, dense, freq[active])
    wire.update(cells=active.diff(prepend=active.new_zeros(1)), param=params)
    return wire


def _ctx_passes(count):
    stride = 1 << (count - 1)
    yield slice(0, None, stride), 0
    while stride > 1:
        gap = stride // 2
        yield slice(gap, None, stride), gap
        stride = gap


def _ctx_visit_order(rec, passes):
    rows = torch.arange(rec["rows"].numel(), device=rec["rows"].device)
    return torch.cat([rows[a:b][part] for a, _, b in rec["spans"] for part, _ in _ctx_passes(passes)])


def _ctx_refine(ids, decoded, prediction, step, gap, weights):
    stride = 2 * gap
    right = decoded[stride::stride]
    if not len(right):
        return
    # Only rows with both neighbours change bucket. Keep the spread group and scale bucket.
    interior = slice(gap, -gap, stride)
    target = ids[interior]
    mean = (decoded[:-stride:stride].double() + right) * 0.5
    a, b = weights
    p = mean * a + prediction[interior] * b
    if CTX_MODEL == "param":
        target.copy_((target & ~1023) | _param_location(p / step[interior, None]))
        return
    location = _ctx_bucket(p / step[interior, None])
    old = (target // CTX_SCALE_BUCKETS) % CTX_U_BUCKETS
    target.add_((location - old) * CTX_SCALE_BUCKETS)


def _ctx_symbol(s):
    v = s.int()
    return torch.where(v.abs() <= CTX_ALPHA, v + CTX_ALPHA, CTX_SYMBOLS - 1)


def _ctx_counts(sym, groups):
    index = groups.int() * CTX_SYMBOLS + _ctx_symbol(sym)
    return torch.bincount(index.flatten().long(), minlength=CTX_GROUPS * CTX_SYMBOLS).view(CTX_GROUPS, CTX_SYMBOLS)


def _ctx_freq(counts, fixed):
    if fixed:
        # Back off an unseen bucket to its v10 group. Reserve a slot for every literal and the escape.
        pooled = counts.view(NGRP, CTX_BUCKETS, CTX_SYMBOLS).sum(1).repeat_interleave(CTX_BUCKETS, 0)
        counts = torch.where(counts.sum(1, keepdim=True) == 0, pooled, counts)
        counts[:, CTX_ALPHA] += (counts.sum(1) == 0).long()
    total = counts.sum(1, keepdim=True).clamp_min(1)
    freq = counts * 4096 // total
    freq = freq.clamp_min(1) if fixed else torch.maximum(freq, (counts > 0).long())
    freq.scatter_add_(1, counts.argmax(1, keepdim=True), 4096 - freq.sum(1, keepdim=True))
    return freq.short()


def valid_ctx_freq(freq):
    return (isinstance(freq, torch.Tensor) and freq.dtype == torch.int16
            and freq.shape == (NGRP * 8, CTX_SYMBOLS) and bool((freq > 0).all())
            and bool((freq.sum(1) == 4096).all()))


def _ctx_order(groups, boundaries):
    ids, perm = groups.sort(stable=True)
    bounds = torch.searchsorted(ids, boundaries, out_int32=True)
    return ids.int(), perm, bounds


def _ctx_encode(symbols, groups, fixed):
    # Group queues retain the order of visits within each table. Only their total lengths go on the wire.
    dev = symbols[0].device
    num_groups = fixed.shape[0] if fixed is not None else CTX_GROUPS
    id_type = torch.int32 if num_groups >= 32767 else torch.int16
    boundaries = torch.arange(num_groups + 1, dtype=id_type, device=dev)
    sizes = torch.zeros(num_groups, dtype=torch.int32, device=dev)
    counts = sizes.new_zeros((CTX_GROUPS, CTX_SYMBOLS), dtype=torch.int64) if fixed is None else None
    blocks = []
    for sym, group in zip(symbols, groups):
        if counts is not None:
            counts += _ctx_counts(sym, group)
        ids, perm, bounds = _ctx_order(group, boundaries)
        blocks.append((sym[perm], ids, sizes - bounds[:-1]))
        sizes += bounds.diff()
    n = sum(s.numel() for s in symbols)
    queue = torch.empty(n, dtype=torch.int16, device=dev)
    starts = sizes.cumsum(0, dtype=torch.int32) - sizes
    for block, ids, offset in blocks:
        local = torch.arange(block.numel(), dtype=torch.int32, device=dev)
        queue[(starts + offset)[ids] + local] = block
    del blocks
    freq = _ctx_freq(counts, False) if fixed is None else fixed
    wire = dict(n=n, sizes=sizes)
    if fixed is None:
        wire["freq"] = freq
    wire["esc"] = queue[(queue < -CTX_ALPHA) | (queue > CTX_ALPHA)]
    groups = torch.repeat_interleave(boundaries[:-1], sizes.long(), output_size=n)
    # Interleave independent lanes. The short last row leaves idle lanes untouched.
    lanes = min(n, max(1 if SIDE else 32, (n + 1023) // 1024))
    steps = (n + lanes - 1) // lanes
    state = torch.full((lanes,), 1 << 15, device=dev, dtype=torch.int32)
    freq = freq.int()
    cum = freq.cumsum(1, dtype=torch.int32) - freq
    parts = []
    chunk = max(1, (1 << 20) // lanes)
    for end in range(steps, 0, -chunk):
        start = max(0, end - chunk) * lanes
        stop = min(n, end * lanes)
        idx = groups[start:stop].int() * CTX_SYMBOLS + _ctx_symbol(queue[start:stop])
        fs, cs = freq.flatten()[idx], cum.flatten()[idx]
        words = torch.empty_like(idx, dtype=torch.int16)
        emitted = torch.empty_like(idx, dtype=torch.bool)
        for lo in reversed(range(0, len(idx), lanes)):
            f, c = fs[lo:lo + lanes], cs[lo:lo + lanes]
            x = state[:len(f)]
            emit = (x >> 19) >= f
            words[lo:lo + lanes] = x
            emitted[lo:lo + lanes] = emit
            x = torch.where(emit, x >> 16, x)
            quotient = x // f
            state[:len(f)] = (quotient << 12) + (x - quotient * f) + c
        parts.append(words[emitted])
    return dict(wire, states=state, words=torch.cat(parts[::-1]))


class ContextQueues:
    def __init__(self, stream, fixed):
        sizes, n = stream["sizes"], stream["n"]
        dev = sizes.device
        self.param = stream.get("param")
        id_type = torch.int32 if sizes.numel() >= 32767 else torch.int16
        self.boundaries = torch.arange(sizes.numel() + 1, dtype=id_type, device=dev)
        self.ends = sizes.cumsum(0, dtype=torch.int32)
        self.cursor = self.ends - sizes
        freq = stream.get("freq", fixed)
        if freq is None:
            raise ValueError("ctx stream requires fitted tables in assets.pt")
        if self.param is not None:
            active = stream["cells"].cumsum(0, dtype=torch.int32)
            self.cell_rank = torch.full((len(freq),), -1, dtype=torch.int32, device=dev)
            self.cell_rank[active] = torch.arange(len(active), dtype=torch.int32, device=dev)
            freq = freq[active]
        freq = freq.int()
        cum = freq.cumsum(1, dtype=torch.int32) - freq
        sy = torch.arange(CTX_SYMBOLS, dtype=torch.int32, device=dev)
        # Each 32-bit slot holds the symbol, its interval start, and its frequency minus one.
        entries = (sy << 24) | (cum << 12) | (freq - 1)
        lookup = torch.repeat_interleave(entries.flatten(), freq.flatten().long(), output_size=sizes.numel() * 4096)
        groups = torch.repeat_interleave(self.boundaries[:-1], sizes.long(), output_size=n)
        words, state = stream["words"], stream["states"].clone()
        lanes = state.numel()
        queue = torch.empty(n, dtype=torch.int16, device=dev)
        ptr = torch.zeros((), dtype=torch.int32, device=dev)
        for lo in range(0, n, lanes):
            base = groups[lo:lo + lanes].int() << 12
            x = state[:len(base)]
            slot = x & 4095
            entry = lookup[base + slot]
            queue[lo:lo + lanes] = (entry >> 24) - CTX_ALPHA
            x = ((entry & 4095) + 1) * (x >> 12) + slot - ((entry >> 12) & 4095)
            if words.numel():
                pull = x < (1 << 15)
                prefix = pull.cumsum(0, dtype=torch.int32)
                index = (ptr + prefix - 1).clamp_(0, words.numel() - 1)
                x = torch.where(pull, (x << 16) | (words[index].int() & 65535), x)
                ptr = ptr + prefix[-1]
            state[:len(base)] = x
        if int(ptr) != words.numel() or not (state == 1 << 15).all():
            raise ValueError("corrupt ctx rANS stream")
        queue[queue == CTX_ALPHA + 1] = stream["esc"]
        self.queue = queue

    def take(self, groups):
        if self.param is not None:
            location, uncertainty, group = _param_parts(groups)
            groups = self.cell_rank[_param_cell(self.param[group].int(), location, uncertainty)]
        ids, perm, bounds = _ctx_order(groups, self.boundaries)
        local = torch.arange(ids.numel(), dtype=torch.int32, device=ids.device)
        result = self.queue.new_empty(groups.shape)
        result[perm] = self.queue[(self.cursor - bounds[:-1])[ids] + local]
        self.cursor += bounds.diff()
        return result


class PredState:
    def __init__(self, length, pred):
        self.length, self.pred = length, pred
        self.blocks = {}

    def layer(self, l):
        oldest = l - int(self.pred["previous"])
        self.blocks = {key: block for key, block in self.blocks.items() if key[0] >= oldest}

    def features(self, key, pos, with_presence=False):
        sources = pred_sources(key, self.pred["order"], self.pred["previous"])
        if not sources:
            return (None, None) if with_presence else None
        blocks = []
        for src in sources:
            if src in self.blocks:
                blocks.append(self.blocks[src][pos])
            else:
                width = self.pred["cols"][src].numel() + 1
                blocks.append(torch.zeros(len(pos), width, device=pos.device, dtype=torch.float32))
        x = torch.cat([*blocks, blocks[0].new_ones(len(pos), 1)], dim=1)
        if with_presence:
            return x, torch.stack([b[:, -1] for b in blocks], dim=1).any(dim=1)
        return x

    def ctx_prediction(self, key, pos):
        x, present = self.features(key, pos, with_presence=True)
        if x is None:
            return None, None, None
        x = x.double()
        return x @ self.pred["weights"][key], present, x

    def contexts(self, key, pos, step, width, with_prediction=False):
        param = CTX_MODEL == "param"
        ctx = torch.full((len(pos), width), PARAM_ZERO if param else 0,
                         dtype=torch.int32 if param else torch.int16, device=pos.device)
        prediction = torch.zeros_like(ctx, dtype=torch.float64) if with_prediction else None
        p, present, x = self.ctx_prediction(key, pos)
        if p is not None:
            cols = self.pred["cols"][key]
            u = p / step[:, None]
            buckets = _param_location(u) if param else _ctx_bucket(u)
            if (param and "ctx_scale" in self.pred) or (not param and CTX_SCALE_BUCKETS > 1):
                intercept, slope = self.pred["ctx_scale"][key]
                mad = (intercept + slope * _ctx_strength(x)) / step[:, None]
                if param:
                    sigma = mad.clamp_min(1e-8) * math.sqrt(math.pi / 2)
                    scale = (16 + 4 * sigma.log2()).round().clamp_(0, 31).int()
                    buckets += (scale + 1) << 10
                else:
                    scale = (mad >= 0.5).short()
                    if CTX_SCALE_BUCKETS == 4:
                        scale += (mad >= 0.25).short() + (mad >= 1).short()
                    buckets = buckets * CTX_SCALE_BUCKETS + scale
            ctx.index_copy_(1, cols, buckets.masked_fill_(~present[:, None], PARAM_ZERO if param else 0))
            if with_prediction:
                prediction.index_copy_(1, cols, p.masked_fill_(~present[:, None], 0))
        return (ctx, prediction) if with_prediction else ctx

    def remember(self, key, pos, decoded):
        cols = self.pred["cols"][key]
        block = decoded.new_zeros(self.length, len(cols) + 1)
        block[pos, :-1] = decoded.index_select(1, cols)
        block[pos, -1] = 1
        self.blocks[key] = block

    def predict(self, key, x, like):
        p = torch.zeros_like(like)
        if x is not None:
            cols = self.pred["cols"][key]
            # Both processes use contiguous fp32 operands and the same GEMM shape on the same GPU type.
            with torch.autocast(device_type=like.device.type, enabled=False):
                p.index_copy_(1, cols, x @ self.pred["weights"][key].float())
        return p

    def predict_symbols(self, key, x, like, step):
        if x is None:
            return 0
        # Double operands keep TF32 and autocast out of the rounding decision.
        p = x.double() @ self.pred["weights"][key]
        r = torch.zeros_like(like, dtype=torch.int64)
        r.index_copy_(1, self.pred["cols"][key], (p / step[:, None]).round().long())
        return r


def _pred_precision(method):
    def run(self, *args, **kwargs):
        if self.pred is None or self.lossless_pred:
            return method(self, *args, **kwargs)
        saved = torch.get_float32_matmul_precision()
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            return method(self, *args, **kwargs)
        finally:
            torch.set_float32_matmul_precision(saved)
    return run


def orthonormal(q, scale, dev):
    """int8 basis * per-column scale, re-orthonormalised one matrix at a time.

    QR turns the rounded copy back into an exactly orthonormal basis, and flipping the columns whose R diagonal is
    negative pins the direction, so the two judge processes build the same basis from the same file.
    """
    B = q.to(device=dev).float() * scale.to(device=dev).float().unsqueeze(-2)
    flat = B.reshape(-1, B.shape[-2], B.shape[-1])
    out = torch.empty_like(flat)
    for i in range(flat.shape[0]):
        Q, R = torch.linalg.qr(flat[i].double())
        out[i] = Q.to(torch.float32) * torch.where(R.diagonal() < 0, -1.0, 1.0).to(torch.float32)
    return out.view(B.shape)


def _row_lse(q, k, causal, scale):
    # v5's flash row log-sum-exp. Only the replay-to-replay square uses a causal mask.
    if q.is_cuda:
        try:
            return torch.ops.aten._scaled_dot_product_flash_attention(
                q[None], k[None], k[None], 0.0, causal, False, scale=scale)[1][0, :, :q.shape[1]].float()
        except (RuntimeError, NotImplementedError):
            pass
    rows = max(1, min(128, (1 << 24) // (k.shape[0] * k.shape[1])))
    col = torch.arange(k.shape[1], device=k.device) if causal else None
    parts = []
    for start in range(0, q.shape[1], rows):
        logits = torch.bmm(q[:, start:start + rows], k.transpose(1, 2)).float().mul_(scale)
        if causal:
            pos = torch.arange(start, start + logits.shape[1], device=q.device)
            logits.masked_fill_(col > pos[:, None], -float("inf"))
        parts.append(logits.logsumexp(-1))
    return torch.cat(parts, dim=1)


def _pct(s):
    # Global rank as a fraction in [0, 1), so two score scales compare slot by slot.
    flat = s.reshape(-1)
    r = torch.empty_like(flat)
    r[flat.argsort()] = torch.arange(flat.numel(), device=flat.device, dtype=flat.dtype) / flat.numel()
    return r.view_as(s)


def _replay_max(attn, hidden, position_embeddings, keys, weighted):
    heads, n, dim = keys.shape
    m = hidden.shape[1]
    cos, sin = (x[0, :, None, :dim // 2] for x in position_embeddings)
    q = attn.q_norm(attn.q_proj(hidden).view(m, -1, dim))
    k = attn.k_norm(attn.k_proj(hidden).view(m, heads, dim))
    q = rope(q, cos, sin).transpose(0, 1)
    groups = q.shape[0] // heads
    k = rope(k, cos, sin).transpose(0, 1).repeat_interleave(groups, 0)
    keys = keys.repeat_interleave(groups, 0)
    scale = dim ** -0.5
    lse = torch.logaddexp(_row_lse(q, keys, False, scale), _row_lse(q, k, True, scale))
    if weighted:
        lse += hidden[0].float().norm(dim=-1).clamp_min_(1e-30).log_()
    qs = q * scale
    bias = -lse.to(q.dtype)
    best = q.new_full((q.shape[0], n), -float("inf"))
    for start in range(0, m, REPLAY_QSUB):
        rows = slice(start, start + REPLAY_QSUB)
        cur = torch.baddbmm(bias[:, rows, None], qs[:, rows], keys.transpose(1, 2)).amax(1)
        best = torch.maximum(best, cur)
    return best


def _order(x, ties, asc):
    """Indices sorting x (ascending or descending), ties broken by the earlier entry of ties[0]."""
    t = ties[0]
    first = torch.sort(t, stable=True).indices
    second = torch.sort(x[first], stable=True, descending=not asc).indices
    return first[second]


def _value_log_norm(weight, values):
    # ||W_head v|| squared = v' (W_head' W_head) v. Each group uses its own output columns.
    heads, n, dim = values.shape
    blocks = weight.float().reshape(weight.shape[0], -1, dim).transpose(0, 1)
    grams = torch.bmm(blocks.transpose(1, 2), blocks).reshape(heads, -1, dim, dim)
    v = values.float()
    result = v.new_empty(heads, grams.shape[1], n)
    for group, gram in enumerate(grams.unbind(1)):
        result[:, group] = torch.bmm(v, gram).mul_(v).sum(-1)
    return result.clamp_min_(0).log_().mul_(0.5)


class KVCompressor:
    query_window = 1

    def __init__(self, model, tokenizer):
        self.score = os.environ.get("KVH_SCORE", "kvzap")
        if self.score not in ("kvzap", "kvzip", "kvzip+", "kvzip+gm", "union", "uniongm", "ea"):
            raise ValueError("KVH_SCORE must be kvzap, kvzip, kvzip+ or union")
        self.model, self.tok = model, tokenizer
        self.keep = float(os.environ.get("KVH_KEEP", "0.2"))
        self.step = (float(os.environ.get("KVH_STEP_K", "0.5")), float(os.environ.get("KVH_STEP_V", "0.7")))
        self.tailstep = float(os.environ.get("KVH_TAILSTEP", "0.5"))
        # KVH_TAILSTEP_V: a separate tail factor for V (K keeps KVH_TAILSTEP); stored as a 4th header entry if set.
        tv = os.environ.get("KVH_TAILSTEP_V", "")
        self.tailstep_v = float(tv) if tv else None
        tiers = os.environ.get("KVH_TIERS", "")
        self.tiers = None
        if tiers not in ("", "off", "0"):
            f, hi, lo = map(float, tiers.split(":"))
            if not (0 < f < 1 and 0 < hi <= lo and math.isfinite(lo)):
                raise ValueError("KVH_TIERS needs f:hi:lo with 0 < f < 1 and finite 0 < hi <= lo")
            self.tiers = f, hi, lo
        self.rnd = float(os.environ.get("KVH_RND", "0.5"))
        shrink = os.environ.get("KVH_SHRINK", "0")
        self.auto_shrink = shrink == "auto"
        self.shrink = 0.0 if self.auto_shrink else float(shrink)
        if not 0 <= self.rnd <= 0.5 or not 0 <= self.shrink < 0.5:
            raise ValueError("v10 requires 0 <= KVH_RND <= 0.5 and 0 <= KVH_SHRINK < 0.5 or auto")
        # Fractions in [0.5, 1) sit on a 2^-24 grid in float32. Round the entry threshold up to that grid.
        self.round_cut = 1 - math.floor(self.rnd * 2**24) / 2**24
        self.rownorm = os.environ.get("KVH_ROWNORM", "0") == "1"
        self.norm = (os.environ.get("KVH_NORM_K", "0"), os.environ.get("KVH_NORM_V", "0"))
        if any(mode not in ("0", "head", "row") for mode in self.norm):
            raise ValueError("KVH_NORM_K and KVH_NORM_V accept 0, head or row")
        self.pack2 = os.environ.get("KVH_PACK2", "0") == "1"
        self.log = os.environ.get("KVH_LOG", "")
        if model is not None:
            cfg = model.config
            theta = getattr(cfg, "rope_theta", None) or cfg.rope_parameters["rope_theta"]
            if float(theta) != THETA:
                raise ValueError(f"the transform assumes RoPE theta {THETA}, this model uses {float(theta)}")
        path = os.environ.get("KVH_ASSETS", "")
        if not path:
            path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets.pt")
        a = load_assets(path)
        self.w, self.b, self.unit, self.mult = a["w"], a["b"], a["unit"], a["mult"]
        self.pred = None
        pred_mode = os.environ.get("KVH_PRED", "0")
        self.int_pred = pred_mode == "int"
        self.ctx_pred = pred_mode == "ctx"
        if CTX_MODEL not in ("archive", "param") or (CTX_MODEL == "param" and not self.ctx_pred):
            raise ValueError("KVH_CTX_MODEL=param requires KVH_PRED=ctx")
        self.ctx_passes = int(os.environ.get("KVH_CTX_PASSES", "1"))
        if self.ctx_passes not in (1, 2, 3) or (self.ctx_passes > 1 and not self.ctx_pred):
            raise ValueError("KVH_CTX_PASSES expects 1, or 2/3 with KVH_PRED=ctx")
        self.lossless_pred = self.int_pred or self.ctx_pred
        self.ctx_freq = None
        if pred_mode in ("1", "int", "ctx"):
            self.pred = a["pred"]
            if self.pred is None or self.unit != "head":
                raise ValueError("KVH_PRED requires a head basis and fitted predictor weights")
            variant = (self.pred["order"], self.pred["previous"])
            if self.int_pred and variant != ("VK", False):
                raise ValueError(f"KVH_PRED={pred_mode} requires VK independent predictor weights")
            self.pred_tag = pred_mode if self.lossless_pred else variant
            if self.ctx_pred:
                policy = os.environ.get("KVH_CTX_TABLES", "archive")
                self.ctx_spec = (self.pred["previous"], CTX_U_BUCKETS, CTX_SCALE_BUCKETS)
                if (self.pred["order"] != "VK" or CTX_U_BUCKETS not in (8, 16, 32)
                        or CTX_SCALE_BUCKETS not in (1, 2, 4)):
                    raise ValueError("invalid ctx predictor order or bucket count")
                if CTX_MODEL != "param" and CTX_SCALE_BUCKETS > 1 and "ctx_scale" not in self.pred:
                    raise ValueError("scale buckets require fitted ctx_scale weights")
                if self.ctx_passes > 1 and "ctx_temporal" not in self.pred:
                    raise ValueError("temporal passes require fitted ctx_temporal weights")
                if policy == "fixed":
                    if CTX_MODEL == "param":
                        raise ValueError("parametric contexts cannot use fixed histogram tables")
                    if self.ctx_spec != CTX_726:
                        raise ValueError("fixed ctx tables require independent layers and the original eight buckets")
                    self.ctx_freq = a["ctx_freq"]
                    if not valid_ctx_freq(self.ctx_freq):
                        raise ValueError("fixed ctx tables need positive frequencies summing to 4096 in every row")
                elif policy != "archive":
                    raise ValueError("KVH_CTX_TABLES must be archive or fixed")
                elif CTX_MODEL == "param":
                    self.ctx_freq = _param_tables()
                    self.param_cost = (-256 * (self.ctx_freq.float() / 4096).log2()).round().short().flatten()
        elif pred_mode != "0":
            raise ValueError("KVH_PRED must be 0, 1, int or ctx")
        if self.tiers and self.unit != "head":
            raise ValueError("per-head KVH_TIERS requires a head basis")
        self.q, self.scale, self.var = a["q"], a["scale"], a["var"]  # int8 [layers, 2, (heads), dim, dim]
        self._on, self._B, self._V = None, None, None
        if model is not None:
            # The judge does not time __init__, and the first item should not pay for 72 QR factorizations.
            self._dev(next(model.parameters()).device)
        self.seen = {}  # layer -> scores [kv_heads, n] of the last prefill, dropped by compress()

    def _dev(self, dev):
        # Only the group this instance uses is ever built, once per device.
        if self._on != dev:
            self._B = orthonormal(self.q, self.scale, dev)
            self._V = self.var.to(dev).float()
            if self.pred is not None:
                self._pred = dict(self.pred)
                self._pred["cols"] = {k: t.to(dev) for k, t in self.pred["cols"].items()}
                dtype = torch.float64 if self.lossless_pred else torch.float32
                self._pred["weights"] = {k: w.to(dev, dtype) for k, w in self.pred["weights"].items()}
                if self.ctx_pred and "ctx_scale" in self.pred and (CTX_SCALE_BUCKETS > 1 or CTX_MODEL == "param"):
                    self._pred["ctx_scale"] = {k: w.to(dev, dtype) for k, w in self.pred["ctx_scale"].items()}
                if self.ctx_passes > 1:
                    self._pred["ctx_temporal"] = self.pred["ctx_temporal"].to(dev, dtype)
            self._ctx_freq = self.ctx_freq.to(dev) if self.ctx_freq is not None else None
            self._on = dev
        return self._B, self._V

    def _check(self, L, H, d):
        want_q = (L, 2, H, d, d) if self.unit == "head" else (L, 2, H * d, H * d)
        want_v = (L, 2, H, d) if self.unit == "head" else (L, 2, H * d)
        if tuple(self.q.shape) != want_q or tuple(self.var.shape) != want_v:
            raise ValueError(f"assets.pt holds {tuple(self.q.shape)} and {tuple(self.var.shape)}, "
                             f"this cache needs {want_q} and {want_v}")

    @torch.no_grad()
    def observe_prefill(self, layer_idx, hidden_states, queries, keys, values):
        if self.score == "ea":
            self.seen[int(layer_idx)] = self._ea_scores(queries, keys, values)
            return
        if self.score not in ("kvzap", "union", "uniongm"):
            return
        # KVzap's linear head reads one token's hidden state alone, so the score can be taken here instead of
        # keeping 36 layers of hidden states (4.8 GB at 16k) alive until compress().
        h = hidden_states
        if not 0 <= layer_idx < self.w.shape[0]:
            raise ValueError(f"assets.pt holds {self.w.shape[0]} layers, so it cannot score layer {layer_idx}")
        if h.shape[-1] != self.w.shape[2]:
            raise ValueError(f"assets.pt scores hidden size {self.w.shape[2]}, this model's is {h.shape[-1]}")
        # Upstream casts the linear to the hidden dtype (kvzap_press.py:81), so the judge's score is a bf16 matmul
        # result; running it any other way would rank different slots. Widening afterwards keeps the scores exact.
        w = self.w[layer_idx].to(device=h.device, dtype=h.dtype)
        b = self.b[layer_idx].to(device=h.device, dtype=h.dtype)
        out = torch.empty(h.shape[1], w.shape[0], dtype=torch.float32, device=h.device)
        for a in range(0, h.shape[1], 4096):
            out[a:a + 4096] = F.linear(h[0, a:a + 4096], w, b).float()
        self.seen[int(layer_idx)] = out.T.contiguous()

    @staticmethod
    def _ea_scores(queries, keys, values):
        """log(expected attention of future queries, averaged over the GQA group, times |v|): [kv_heads, n]."""
        q, k = queries[0].float(), keys[0].float()            # [32, n, d], [8, n, d], post-RoPE
        Hq, n, d = q.shape
        Hk = k.shape[0]
        w = min(EA_WINDOW, n)
        cos, sin = rope_cos_sin(n + EA_FUTURE, d, q.device)
        qp = rope(q[:, n - w:].transpose(0, 1), cos[n - w:n], sin[n - w:n], inverse=True).transpose(0, 1)
        mu = qp.mean(1)
        xc = qp - mu[:, None]
        sig = xc.transpose(1, 2) @ xc / w                      # [32, d, d]
        # mean future rotation R = E_t RoPE(t), t in [n, n + EA_FUTURE): linear in (cos, sin), so average those
        eye = torch.eye(d, device=q.device)[:, None, :]
        R = rope(eye, cos[n:].mean(0, keepdim=True), sin[n:].mean(0, keepdim=True))[:, 0, :].T
        mut, sigt = mu @ R.T, R @ sig @ R.T
        g = Hq // Hk
        out = torch.empty(Hk, n, device=q.device)
        for h in range(Hk):
            kh = k[h]
            s = (mut[h * g:(h + 1) * g] @ kh.T) / math.sqrt(d) \
                + torch.stack([((kh @ sigt[h * g + i]) * kh).sum(-1) for i in range(g)]) / (2 * d)
            p = torch.softmax(s, -1).mean(0)
            out[h] = torch.log(p * values[0, h].float().norm(dim=-1) + 1e-30)
        return out

    @staticmethod
    def _merge_v(v, keep, score, nsink):
        """v [n, heads, d] float; keep / score [heads, nbody]. Evicted body rows are folded into the nearest kept row."""
        out = v.clone()
        for h in range(keep.shape[0]):
            kept = keep[h].nonzero().squeeze(1)
            ev = (~keep[h]).nonzero().squeeze(1)
            if ev.numel() == 0 or kept.numel() == 0:
                continue
            a = torch.exp(score[h] - score[h].max()).float()
            if kept.numel() == 1:
                near = torch.zeros_like(ev)
            else:
                j = torch.searchsorted(kept, ev).clamp(1, kept.numel() - 1)
                near = torch.where((ev - kept[j - 1]) <= (kept[j] - ev), j - 1, j)
            rows = v[nsink + kept, h]
            wsum = a[kept].clone()
            vsum = rows * wsum[:, None]
            wsum.index_add_(0, near, a[ev])
            vsum.index_add_(0, near, v[nsink + ev, h] * a[ev][:, None])
            out[nsink + kept, h] = vsum / wsum[:, None].clamp_min(1e-30)
        return out

    def _scores(self, kv):
        n, Hn = kv[0][0].shape[2], kv[0][0].shape[1]
        if not self.seen:
            raise RuntimeError("v10 takes its scores from observe_prefill; the judge calls it during prefill and "
                               "compress() clears it, so compress() without a fresh prefill has nothing to score")
        S = torch.empty(len(kv), Hn, n, device=kv[0][0].device)
        for li in range(len(kv)):
            s = self.seen.get(li)
            if s is None:
                raise RuntimeError(f"observe_prefill never saw layer {li}, which compress() has to score")
            if tuple(s.shape) != (Hn, n):
                raise RuntimeError(f"layer {li}: observe_prefill scored {tuple(s.shape)} slots but the cache has "
                                   f"{(Hn, n)} (kv_heads, tokens); a second prefill of a different length?")
            S[li] = s
        return S

    @torch.no_grad()
    def _recon_scores(self, kv, info):
        from transformers import DynamicCache

        if self.model is None or self.tok is None:
            raise ValueError("KVzip replay requires a model and tokenizer at compression")
        _, heads, n, dim = kv[0][0].shape
        dev = kv[0][0].device
        ids = info["input_ids"].to(dev)
        if ids.shape != (1, n):
            raise ValueError("KVzip replay requires one context token ID per cache position")
        if not n:
            return torch.empty(len(kv), heads, 0, device=dev)
        prefix = 3 if int(ids[0, 0]) == self.tok.convert_tokens_to_ids("<|im_start|>") else 0
        body = ids[:, prefix:]
        prompt = ids.new_tensor([self.tok(REPEAT_PROMPT, add_special_tokens=False).input_ids])
        layers = self.model.model.layers
        qheads = layers[0].self_attn.q_proj.out_features // dim
        best = torch.full((len(kv), qheads, n), -float("inf"), device=dev, dtype=torch.float32)
        weighted = self.score in ("kvzip+", "kvzip+gm")

        def score(attn, args, kwargs):
            li = attn.layer_idx
            cur = _replay_max(attn, kwargs["hidden_states"], kwargs["position_embeddings"], kv[li][0][0], weighted)
            torch.maximum(best[li], cur, out=best[li])

        hooks = []
        try:
            for layer in layers:
                hooks.append(layer.self_attn.register_forward_pre_hook(score, with_kwargs=True))
            # Like v5, every chunk starts with the original cache. A prefix-only input replays just the prompt.
            for start in range(0, max(body.shape[1], 1), REPLAY_CHUNK):
                x = torch.cat((prompt, body[:, start:start + REPLAY_CHUNK]), dim=1)
                cache = DynamicCache()
                for li, (k, v) in enumerate(kv):
                    cache.update(k, v, li)
                pos = torch.arange(n, n + x.shape[1], device=dev)[None]
                self.model.model(input_ids=x, position_ids=pos, past_key_values=cache, use_cache=True)
                del cache
        finally:
            for hook in hooks:
                hook.remove()
        best = best.view(len(kv), heads, -1, n)
        if weighted:
            for li, layer in enumerate(layers):
                best[li] += _value_log_norm(layer.self_attn.o_proj.weight, kv[li][1][0])
        else:
            best.clamp_max_(0)
        # A zero projected value ranks last and still yields a finite score.
        if self.score == "kvzip+gm":
            # RestoreKV-GM (AutoAssumption, arXiv 2611.14844): mean over the GQA group of each query head's max
            return (torch.logsumexp(best.float(), dim=2) - math.log(best.shape[2])).clamp_min_(
                math.log(torch.finfo(torch.float32).tiny))
        return best.amax(2).clamp_min_(math.log(torch.finfo(torch.float32).tiny))

    def _probe_scores(self, kv):
        """N[l, h, i] = max over the GQA group and the probe tokens of log attention to original position i."""
        from transformers import DynamicCache
        _, heads, n, dim = kv[0][0].shape
        dev = kv[0][0].device
        g = torch.Generator(device="cpu").manual_seed(CONTRAST_SEED)
        special = set(self.tok.all_special_ids)
        vocab = torch.tensor(sorted(set(self.tok.get_vocab().values()) - special))
        probe = vocab[torch.randint(len(vocab), (1, CONTRAST_LEN), generator=g)].to(dev)
        layers = self.model.model.layers
        qheads = layers[0].self_attn.q_proj.out_features // dim
        best = torch.full((len(kv), qheads, n), -float("inf"), device=dev, dtype=torch.float32)

        def score(attn, args, kwargs):
            li = attn.layer_idx
            cur = _replay_max(attn, kwargs["hidden_states"], kwargs["position_embeddings"], kv[li][0][0], False)
            torch.maximum(best[li], cur, out=best[li])

        hooks = [layer.self_attn.register_forward_pre_hook(score, with_kwargs=True) for layer in layers]
        try:
            cache = DynamicCache()
            for li, (k, v) in enumerate(kv):
                cache.update(k, v, li)
            pos = torch.arange(n, n + CONTRAST_LEN, device=dev)[None]
            self.model.model(input_ids=probe, position_ids=pos, past_key_values=cache, use_cache=True)
            del cache
        finally:
            for hook in hooks:
                hook.remove()
        return best.view(len(kv), heads, -1, n).amax(2)

    @staticmethod
    def _midrank(x):
        """Ascending midrank percentile in [0, 1]; equal values share a rank."""
        M = x.numel()
        if M < 2:
            return torch.zeros_like(x, dtype=torch.float64)
        xs = x.double()
        less = (xs[None, :] < xs[:, None]).sum(1).double()
        eq = (xs[None, :] == xs[:, None]).sum(1).double()
        return (less + 0.5 * (eq - 1)) / (M - 1)

    def _contrast(self, mask, Z, N, ntail, w=None):
        """Swap rows inside each head's boundary band; every head keeps its row count. Returns (mask, swapped, free)."""
        w = CONTRAST_W if w is None else w
        L, H, nbody = mask.shape
        nfree = nbody - ntail
        out = mask.clone()
        swapped = free = 0
        for l in range(L):
            for h in range(H):
                sel = mask[l, h, :nfree]
                z, nn = Z[l, h, :nfree], N[l, h, :nfree]
                kept, ev = sel.nonzero().squeeze(1), (~sel).nonzero().squeeze(1)
                m = kept.numel()
                b = min(m // 10, ev.numel())
                free += m
                if b == 0:
                    continue
                # lowest b kept and highest b evicted by Z; stable sorts so ties fall to the earlier position
                lo = kept[_order(z[kept], [kept], asc=True)[:b]]
                hi = ev[_order(z[ev], [ev], asc=False)[:b]]
                band = torch.cat([lo, hi])
                was = torch.cat([torch.ones(b, dtype=torch.bool, device=band.device), torch.zeros(b, dtype=torch.bool, device=band.device)])
                F = KVCompressor._midrank(z[band]) + w * KVCompressor._midrank(nn[band])
                # tie-breaks: higher F, originally selected, higher Z, earlier position
                idx = torch.arange(band.numel(), device=band.device)
                keys = sorted(idx.tolist(), key=lambda j: (-float(F[j]), -int(was[j]), -float(z[band[j]]), int(band[j])))
                chosen = band[torch.tensor(keys[:b], device=band.device)]
                newsel = torch.zeros_like(sel)
                newsel[kept] = True
                newsel[band] = False
                newsel[chosen] = True
                swapped += int((newsel & ~sel).sum())
                out[l, h, :nfree] = newsel
        return out, swapped, free

    def _select(self, S, nsink, nbody, ntail):
        # Keep mask over the body: [layers, heads, nbody] for head units, [layers, nbody] for layer units.
        L, H, dev = S.shape[0], S.shape[1], S.device
        if nbody == 0:
            return torch.zeros((L, H, 0) if self.unit == "head" else (L, 0), dtype=torch.bool, device=dev)
        body = S[:, :, nsink:].clone()
        if ntail:
            body[:, :, nbody - ntail:] = float("inf")
        # head: one budget for the whole model, so heads and layers compete and the forced tail keeps each alive.
        # layer: one budget for (layer, token), the score being the strongest head's, so a whole layer keeps a token.
        flat = body.reshape(-1) if self.unit == "head" else body.amax(1).reshape(-1)
        total = flat.numel()
        m = min(total, max(int(round(self.keep * total)), (L * H if self.unit == "head" else L) * ntail))
        keep = torch.zeros(total, dtype=torch.bool, device=dev)
        keep[flat.argsort(descending=True)[:m]] = True
        return keep.view(L, H, nbody) if self.unit == "head" else keep.view(L, nbody)

    def _layout(self, mask, ntail, steps, tstep, H, var):
        """Per layer, K then V, all heads at once: the rows to code, in coding order head -> row -> column.

        Heads keep different rows, so their kept tokens are concatenated into one flat row axis, head-major and
        ascending inside a head; the last `ntail` kept rows of a head are its tail rows, so one row axis carries
        both row classes.  A single [rows, dim] column mask then flattens to the symbol order a per-head loop gave.
        """
        unit = "layer" if mask.dim() == 2 else "head"
        nvec, dev = (1 if unit == "layer" else H), mask.device
        out = []
        for l in range(mask.shape[0]):
            if unit == "head":
                # one nonzero for the layer: the [heads, tokens] mask is head-major, so the pairs are already sorted
                pair = mask[l].nonzero()
                head, rows = pair[:, 0], pair[:, 1]
                Rl = torch.bincount(head, minlength=nvec).tolist()
            else:
                rows = mask[l].nonzero().squeeze(1)
                head = torch.zeros_like(rows)
                Rl = [rows.numel()]
            # (start, body end, end) of each head's rows; the last min(ntail, R) rows of a head are its tail rows
            spans, off = [], 0
            for Rh in Rl:
                spans.append((off, off + Rh - min(ntail, Rh), off + Rh))
                off += Rh
            body = torch.cat([torch.arange(b - a, device=dev) < m - a for a, m, b in spans])
            recs = []
            for j in (0, 1):
                factor = self.mult[l][j] if self.mult is not None else 1.0
                step, tail = steps[j] * factor, tstep[j] * factor
                cb, gb, ct, gt = self._groups(var[l, j].view(nvec, -1), step, tail, 25 if j else 0)
                stepr = torch.where(body, torch.tensor(step, device=dev), torch.tensor(tail, device=dev))
                recs.append(dict(rows=rows, head=head, body=body, Rl=Rl, spans=spans, cb=cb, ct=ct,
                                 gb=gb, gt=gt, stepr=stepr))
            out.append(recs)
        return out

    def _apply_tiers(self, layout, var, steps, hi, lo, *, scores=None, fraction=None, packed=None):
        # One shared K/V bit per kept body row, in layer, head, position order.
        writing = packed is None
        if writing:
            parts = []
        else:
            bits = unpack_mask(packed, 1, packed.numel() * 8).flatten()
        offset = 0
        for l, recs in enumerate(layout):
            rec = recs[0]
            high = torch.zeros_like(rec["body"])
            for h, (a, m, _) in enumerate(rec["spans"]):
                count = m - a
                if not count:
                    continue
                if writing:
                    kept = scores[l, h, rec["rows"][a:m]]
                    take = math.floor(fraction * count + 0.5)
                    rank = kept.argsort(descending=True, stable=True)
                    high[a + rank[:take]] = True
                    parts.append(high[a:m])
                else:
                    high[a:m] = bits[offset:offset + count]
                offset += count
            for j, rec in enumerate(recs):
                step = steps[j] * (self.mult[l][j] if self.mult is not None else 1.)
                cb, gb, ch, gh = self._groups(var[l, j], step * lo, step * hi, 25 * j)
                rec.update(cb=cb, gb=gb, ch=ch, gh=gh, high=high)
                rec["stepr"][rec["body"]] = step * lo
                rec["stepr"][high] = step * hi
        if writing:
            flags = torch.cat(parts) if parts else var.new_empty(0, dtype=torch.bool)
            return pack_mask(flags.view(1, -1))
        if packed.numel() != (offset + 7) // 8:
            raise ValueError("wrong tier bitmap size")

    def _code_mask(self, rec):
        """One (layer, K/V) block's coded-column mask."""
        nrow, dev = rec["head"].numel(), rec["head"].device
        cmask = torch.empty((nrow, rec["cb"].shape[1]), dtype=torch.bool, device=dev)
        for h, (a, m, b) in enumerate(rec["spans"]):
            if "high" in rec:
                cmask[a:m] = torch.where(rec["high"][a:m, None], rec["ch"][h], rec["cb"][h])
            else:
                cmask[a:m] = rec["cb"][h]
            cmask[m:b] = rec["ct"][h]
        return cmask

    def _grps(self, rec, cmask=None):
        """The group id of every symbol, in the order the column mask flattens the block (head -> row -> column)."""
        if "high" in rec:
            if cmask is None:
                cmask = self._code_mask(rec)
            groups = torch.empty_like(cmask, dtype=torch.uint8)
            for h, (a, m, b) in enumerate(rec["spans"]):
                groups[a:m] = torch.where(rec["high"][a:m, None], rec["gh"][h], rec["gb"][h])
                groups[m:b] = rec["gt"][h]
            return groups[cmask]
        cb, ct = rec["cb"], rec["ct"]
        ncb, nct = torch.stack([cb.sum(-1), ct.sum(-1)]).tolist()
        gb, gt = rec["gb"][cb].split(ncb), rec["gt"][ct].split(nct)
        parts = []
        for h, (a, m, b) in enumerate(rec["spans"]):
            parts += [gb[h].repeat(m - a), gt[h].repeat(b - m)]
        return torch.cat(parts)

    def _groups(self, var, step, tstep, base):
        # The fixed spread cutoff drops low-variance coordinates. Actual samples can exceed the fitted spread.
        # Every op is elementwise in float64, so taking a layer's heads together keeps each value's bits.
        v = var.double().clamp_min(1e-24).sqrt()
        b = (2 * (v / step).log2()).round().long()
        t = (2 * (v / tstep).log2()).round().long()
        cb, ct = b >= BIN_LO, t >= BIN_LO
        gb = (b.clamp(BIN_LO, BIN_HI) + 4 + base).to(torch.uint8)
        gt = (t.clamp(BIN_LO, BIN_HI) + 4 + base).to(torch.uint8)
        return cb, gb, ct, gt

    def _quantize(self, scaled, body):
        q = scaled.round()
        if self.rnd != 0.5:
            magnitude = scaled.abs()
            whole = magnitude.floor()
            deadzone = (whole + (magnitude - whole >= self.round_cut)).copysign(scaled)
            q = torch.where(body[:, None], deadzone, q)
        return q.clamp_(-32767, 32767)

    @staticmethod
    def _reconstruct(q, rec, shrink):
        if shrink is not None:
            q = q - q.sign() * (rec["body"][:, None] * shrink)
        return q * rec["stepr"][:, None]

    def _pred_rows(self, state, l, j, data, rec, cmask, shrink, encode):
        dtype = torch.int64 if self.int_pred else data.dtype
        q = torch.empty_like(data, dtype=dtype) if encode else data
        decoded = torch.empty_like(data, dtype=torch.float32)
        for h, (a, _, b) in enumerate(rec["spans"]):
            if a == b:
                continue
            key, pos = (l, j, h), rec["rows"][a:b]
            body, step = rec["body"][a:b], rec.get("decode_step", rec["stepr"])[a:b]
            features = state.features(key, pos)
            if self.int_pred:
                r = state.predict_symbols(key, features, data[a:b], step)
                if encode:
                    s = data[a:b].long()
                    q[a:b] = s - r
                else:
                    s = data[a:b] + r
                s = s.masked_fill(~cmask[a:b], 0).float()
                decoded[a:b] = self._reconstruct(s, dict(body=body, stepr=step), shrink)
            else:
                p = state.predict(key, features, data[a:b])
                if encode:
                    q[a:b] = self._quantize((data[a:b] - p) / step[:, None], body)
                residual = self._reconstruct(q[a:b], dict(body=body, stepr=step), shrink)
                decoded[a:b] = (p + residual).masked_fill_(~cmask[a:b], 0)
            state.remember(key, pos, decoded[a:b])
        return q, decoded

    def _ctx_rows(self, state, l, j, rec, cmask, shrink, *, symbols=None, queues=None):
        width = cmask.shape[1]
        step = rec.get("decode_step", rec["stepr"])
        body = rec["body"]
        if symbols is None:
            coeff = torch.empty(cmask.shape, dtype=torch.float32, device=cmask.device)
            groups = None
        else:
            q = symbols.masked_fill(~cmask, 0).float()
            coeff = self._reconstruct(q, dict(body=body, stepr=step), shrink)
            groups = torch.empty_like(symbols, dtype=torch.int32 if CTX_MODEL == "param" else symbols.dtype)
        for h, (a, m, b) in enumerate(rec["spans"]):
            if a == b:
                continue
            key, pos = (l, j, h), rec["rows"][a:b]
            if self.ctx_passes == 1:
                ids = state.contexts(key, pos, step[a:b], width)
            else:
                ids, prediction = state.contexts(key, pos, step[a:b], width, with_prediction=True)
            body_group = rec["gb"][h]
            if "high" in rec:
                body_group = torch.where(rec["high"][a:m, None], rec["gh"][h], body_group)
            body_rows = m - a
            stride = PARAM_GROUP_STRIDE if CTX_MODEL == "param" else CTX_BUCKETS
            ids[:body_rows] += body_group.to(ids.dtype) * stride
            ids[body_rows:] += rec["gt"][h].to(ids.dtype) * stride
            for part, gap in _ctx_passes(self.ctx_passes):
                if gap:
                    weights = self._pred["ctx_temporal"][l, j, h, gap - 1]
                    _ctx_refine(ids, coeff[a:b], prediction, step[a:b], gap, weights)
                if symbols is None:
                    live = cmask[a:b][part]
                    q = torch.zeros_like(coeff[a:b][part])
                    pass_ids = ids[part][live]
                    if pass_ids.numel():
                        q[live] = queues.take(pass_ids).float()
                    coeff[a:b][part] = self._reconstruct(q, dict(body=body[a:b][part], stepr=step[a:b][part]), shrink)
            if groups is not None:
                groups[a:b] = ids
            state.remember(key, pos, coeff[a:b])
        return coeff, groups

    @staticmethod
    def _read_steps(header):
        h = header.float().tolist()
        steps = (h[0] / 1e4, h[1] / 1e4)
        tails = (h[2], h[3] if len(h) > 3 else h[2])
        return steps, tuple(x * t / 1e4 for x, t in zip(steps, tails))

    def _raw_rows(self, coeff, rec, basis, mu, scale, g):
        if self.unit == "layer":
            x = coeff @ basis.T
            if g is not None:
                x = x * g[:, None]
            return x.view(len(x), *mu.shape) * scale[None, :, None] + mu
        raw = torch.empty_like(coeff)
        for h, (a, _, b) in enumerate(rec["spans"]):
            if b > a:
                x = coeff[a:b] @ basis[h].T
                if g is not None:
                    x = x * g[a:b, None]
                raw[a:b] = x * scale[h] + mu[h]
        return raw[:, None, :]

    def _norm_reference(self, rec, mu, scale):
        # The existing fp16 header supplies a typical physical norm for each head.
        ref = (mu.square().sum(-1) + mu.shape[-1] * scale.square()).sqrt()
        return ref[rec["head"][rec["body"]]][:, None] if self.unit == "head" else ref

    @staticmethod
    def _relative_norm(code):
        return torch.exp2(code.float() / 16).masked_fill(code == -128, 0)

    def _row_gain(self, rms_code, norm_code, body):
        g = torch.exp2(rms_code.float() / 8)
        if norm_code is None:
            return g
        # The norm byte also sets the quantizer scale on these body rows.
        scale = g.new_empty(body.shape)
        scale[~body] = g
        scale[body] = self._relative_norm(norm_code).square().mean(-1).sqrt().clamp_min(2**-8)
        return scale

    def _head_gain(self, original, decoded, rec):
        def energy(x):
            if self.unit == "layer":
                return x[:rec["spans"][0][1]].square().sum((0, 2))
            return torch.stack([x[a:m].square().sum() for a, m, _ in rec["spans"]])

        den = energy(decoded)
        return torch.where(den > 0, (energy(original) / den).sqrt(), 1.).clamp_max(65504).half()

    def _restore_norm(self, raw, rec, data, reference):
        if data.dtype == torch.float16:
            gain = data.float()
            if self.unit == "head":
                for h, (a, m, _) in enumerate(rec["spans"]):
                    raw[a:m].mul_(gain[h])
            else:
                raw[:rec["spans"][0][1]].mul_(gain[:, None])
            return
        rows = raw[rec["body"]]
        length = rows.norm(dim=-1)
        target = self._relative_norm(data) * reference
        gain = target / length.masked_fill(length == 0, 1)
        raw[rec["body"]] = rows * gain[..., None]
        return (length == 0).sum()

    @torch.no_grad()
    @_pred_precision
    def compress(self, kv, queries, info):
        n, dev = kv[0][0].shape[2], kv[0][0].device
        L, H, d = len(kv), kv[0][0].shape[1], kv[0][0].shape[3]
        self._check(L, H, d)
        B, var = self._dev(dev)
        # A layer unit is the same code with one vector per layer: the heads' dims laid end to end.
        dv = H * d if self.unit == "layer" else d
        nsink, nbody = min(SINK, n), max(n - SINK, 0)
        ntail = min(TAIL, nbody)
        tv = self.tailstep if self.tailstep_v is None else self.tailstep_v
        steps, tstep = self.step, (self.step[0] * self.tailstep, self.step[1] * tv)
        try:
            hv = (*steps, self.tailstep) if self.tailstep_v is None else (*steps, self.tailstep, self.tailstep_v)
            header = torch.tensor([round(x * 1e4) for x in hv], dtype=torch.int64)
            if ((self.pred and not self.lossless_pred) or self.tiers or self.mult is not None or self.rnd != 0.5
                    or self.auto_shrink or self.shrink or self.norm != ("0", "0")):
                # Use exactly the base steps the decoder reads.
                steps, tstep = self._read_steps(header)
                if min(*steps, *tstep) <= 0:
                    raise ValueError("v10 needs positive steps at the header's 1e-4 precision")
            if self.score == "union":
                # A slot is kept when either selector ranks it high: KVzip holds RULER, KVzap holds MRCR (#71).
                scores = torch.maximum(_pct(self._scores(kv)), _pct(self._recon_scores(kv, info)))
            elif self.score == "uniongm":
                # #148: KVzap (LongBench) or KVzip+ GQA-mean (RULER), by global rank fraction
                zs = _pct(self._scores(kv))
                self.score = "kvzip+gm"
                try:
                    rs = self._recon_scores(kv, info)
                finally:
                    self.score = "uniongm"
                scores = torch.maximum(zs, _pct(rs))
                del zs, rs
            else:
                scores = self._scores(kv) if self.score in ("kvzap", "ea") else self._recon_scores(kv, info)
            mask = self._select(scores, nsink, nbody, ntail)
            if CONTRAST:
                if self.score != "kvzap" or self.unit != "head":
                    raise ValueError("KVH_CONTRAST=1 needs KVH_SCORE=kvzap and head units")
                N = self._probe_scores(kv)
                mask, nsw, nfr = self._contrast(mask, scores[:, :, nsink:], N[:, :, nsink:], ntail)
                if self.log:
                    with open(self.log, "a") as fh:
                        fh.write(json.dumps({"contrast_swapped": nsw, "contrast_free": nfr}) + "\n")
                del N
            layout = self._layout(mask, ntail, steps, tstep, H, var)
            if self.lossless_pred:
                dec_steps, dec_tail = self._read_steps(header)
                if (steps, tstep) != (dec_steps, dec_tail):
                    # Plain v10 can quantize at finer precision than its stored step header.
                    for recs in layout:
                        for j, rec in enumerate(recs):
                            rec["decode_step"] = torch.where(rec["body"], dec_steps[j], dec_tail[j])
            if self.tiers:
                f, hi, lo = self.tiers
                tier_bits = self._apply_tiers(layout, var, steps, hi, lo, scores=scores[:, :, nsink:], fraction=f)
            mscores = scores[:, :, nsink:] if MERGE else None
            del scores
            columns = torch.zeros_like(var, dtype=torch.bool) if self.rnd != 0.5 and nbody > ntail else None
            fitted = torch.zeros((L, 2), dtype=torch.float16, device=dev) if self.auto_shrink and nbody > ntail else None
            hm = hadamard(d).to(dev)
            cos, sin = rope_cos_sin(n, d, dev)
            mus, ss, sk, sv, rn, syms, grps = [], [], [], [], [], [], []
            wide_parts = []
            state = PredState(nbody, self._pred) if self.pred else None
            order = tuple("KV".index(k) for k in self.pred["order"]) if state else (0, 1)
            norm_parts = [[], []]
            zero_rows = torch.zeros(2, dtype=torch.long, device=dev) if self.log else None
            checked_rows = [0, 0]
            err = torch.zeros(2, dtype=torch.float64, device=dev) if self.log else None
            den = torch.zeros(2, dtype=torch.float64, device=dev) if self.log else None
            for l, (K, V) in enumerate(kv):
                if state:
                    state.layer(l)
                raw = [K[0].float().transpose(0, 1), V[0].float().transpose(0, 1)]  # [tokens, heads, dim], post-RoPE
                if MERGE and nbody and self.unit == "head":
                    raw[1] = self._merge_v(raw[1], mask[l], mscores[l], nsink)
                if nsink and SINK_EXACT:
                    sk.append(K[0, :, :nsink].transpose(0, 1).contiguous())  # bf16 [nsink, heads, dim], post-RoPE
                    sv.append(V[0, :, :nsink].transpose(0, 1).contiguous())
                elif nsink:
                    sk.append(sink_quant(raw[0][:nsink].reshape(-1, d) @ hm, raw=SIDE))
                    sv.append(sink_quant(raw[1][:nsink].reshape(-1, d) @ hm, raw=SIDE))
                raw[0] = rope(raw[0], cos, sin, inverse=True)
                xs, ml, sl = [], [], []
                for j in (0, 1):
                    if nbody:
                        mu = raw[j][nsink:].mean(0)
                        s = (raw[j][nsink:] - mu).pow(2).mean((0, 2)).sqrt().clamp_min(1e-6)
                        xs.append((raw[j][nsink:] - mu) / s[None, :, None])
                    else:
                        mu, s = torch.zeros(H, d, device=dev), torch.ones(H, device=dev)
                        xs.append(torch.zeros(0, H, d, device=dev))
                    ml.append(mu.half())
                    sl.append(s.half())
                mus.append(torch.stack(ml))
                ss.append(torch.stack(sl))
                for j in order:
                    rec = layout[l][j]
                    nrow = rec["rows"].numel()
                    if nrow == 0:
                        continue
                    x0 = xs[j][rec["rows"], rec["head"]] if self.unit == "head" \
                        else xs[j][rec["rows"]].reshape(nrow, dv)
                    mode = self.norm[j]
                    if mode != "0" and not any(m > a for a, m, _ in rec["spans"]):
                        mode = "0"
                    norm_data = reference = None
                    if mode != "0":
                        pos = nsink + rec["rows"]
                        original = raw[j][pos, rec["head"]][:, None] if self.unit == "head" else raw[j][pos]
                        if mode == "row":
                            reference = self._norm_reference(rec, ml[j].float(), sl[j].float())
                            length = original[rec["body"]].norm(dim=-1)
                            code = (16 * (length / reference).log2()).round().clamp(-127, 127)
                            norm_data = code.masked_fill(length == 0, -128).to(torch.int8)
                    xr, g = x0, None
                    if self.rownorm:
                        rms_rows = x0 if norm_data is None else x0[~rec["body"]]
                        code = (8 * rms_rows.pow(2).mean(1).sqrt().clamp_min(1e-6).log2()).round().clamp(-128, 127)
                        code = code.to(torch.int8)
                        g = self._row_gain(code, norm_data, rec["body"])
                        xr = x0 / g[:, None]
                        rn.append(code)
                    # One gemm per head: a batched gemm is not the same product, bit for bit, on every backend.
                    y = torch.empty(nrow, dv, device=dev)
                    for h, (a, m, b) in enumerate(rec["spans"]):
                        if b > a:
                            y[a:b] = xr[a:b] @ (B[l, j, h] if self.unit == "head" else B[l, j])
                    if not state or self.lossless_pred or columns is not None or fitted is not None:
                        scaled = y / rec["stepr"][:, None]
                        q = self._quantize(scaled, rec["body"])
                    if columns is not None:
                        live = torch.stack([q[a:m].ne(0).any(0) for a, m, _ in rec["spans"]])
                        rec["cb"] &= live
                        if "ch" in rec:
                            rec["ch"] &= live
                            live = rec["cb"] | rec["ch"]
                        else:
                            live = rec["cb"]
                        columns[l, j] = live.view_as(columns[l, j])
                    cmask = self._code_mask(rec)
                    shrink = self.shrink or None
                    if fitted is not None:
                        use = cmask & rec["body"][:, None] & (q != 0)
                        residual = (q.abs() - scaled.abs()).masked_fill_(~use, 0)
                        d_fit = residual.sum() / use.sum().clamp_min(1)
                        # Largest fp16 below 0.5. Both processes use the stored value.
                        fitted[l, j] = d_fit.clamp(0, 0.499755859375)
                        shrink = fitted[l, j].float()
                    if self.ctx_pred:
                        q = q.short()
                        coeff, ids = self._ctx_rows(state, l, j, rec, cmask, shrink, symbols=q)
                        if self.ctx_passes > 1:
                            visit = _ctx_visit_order(rec, self.ctx_passes)
                            live = cmask[visit]
                            codes, group = q[visit][live], ids[visit][live]
                        else:
                            codes, group = q[cmask], ids[cmask]
                    else:
                        if state:
                            data = q if self.int_pred else y
                            q, coeff = self._pred_rows(state, l, j, data, rec, cmask, shrink, True)
                        codes = q[cmask]
                    if self.int_pred:
                        # The rANS escape payload is int16. Reserve its minimum for wider differences.
                        wide = (codes < -32767) | (codes > 32767)
                        wide_parts.append(codes[wide])
                        codes.masked_fill_(wide, -32768)
                    syms.append(codes.to(torch.int16))
                    grps.append(group if self.ctx_pred else self._grps(rec, cmask))
                    if mode == "head" or (mode == "row" and self.log):
                        if not state:
                            coeff = self._reconstruct(q.masked_fill(~cmask, 0), rec, shrink)
                        decoded = self._raw_rows(coeff, rec, B[l, j], ml[j].float(), sl[j].float(), g)
                        if mode == "head":
                            norm_data = self._head_gain(original, decoded, rec)
                        if self.log:
                            zeros = self._restore_norm(decoded, rec, norm_data, reference)
                            if mode == "row":
                                zero_rows[j] += zeros
                                checked_rows[j] += norm_data.numel()
                            err[j] += (decoded - original).square().sum(dtype=torch.float64)
                            den[j] += original.square().sum(dtype=torch.float64)
                    elif self.log:
                        if not state:
                            coeff = self._reconstruct(q.masked_fill(~cmask, 0), rec, shrink)
                        e = (coeff - y).pow(2)
                        if g is not None:
                            e = e * g[:, None].pow(2)
                        s_f, mu_f = sl[j].float(), ml[j].float()
                        if self.unit == "head":
                            err[j] += (e.sum(1).double() * s_f[rec["head"]].double().pow(2)).sum()
                            den[j] += (x0 * s_f[rec["head"]][:, None] + mu_f[rec["head"]]).pow(2).double().sum()
                        else:
                            err[j] += (e.double() * s_f.double().pow(2).repeat_interleave(d)).sum()
                            den[j] += (x0.view(nrow, H, d) * s_f[None, :, None] + mu_f[None]).pow(2).double().sum()
                    if norm_data is not None:
                        norm_parts[j].append(norm_data.flatten())
                # Queue symbols follow predictor order. Row gains and legacy streams keep K,V order.
                if order[0] == 1 and layout[l][0]["rows"].numel():
                    for parts in ((rn,) if self.ctx_pred else (syms, grps, rn, wide_parts)):
                        parts[-2:] = reversed(parts[-2:])
            rans = None
            if any(part.numel() for part in syms):
                if CTX_MODEL == "param":
                    rans = _param_encode(syms, grps, self._ctx_freq, self.param_cost)
                elif self.ctx_pred:
                    rans = _ctx_encode(syms, grps, self._ctx_freq)
                else:
                    codes, groups = torch.cat(syms), torch.cat(grps)
                    if SIDE and codes.numel() < 256 * 1024:
                        rans = tcoder.encode(codes, groups, NGRP, streams=(codes.numel() + 1023) // 1024)
                    else:
                        rans = tcoder.encode(codes, groups, NGRP)
            rows = L * H if self.unit == "head" else L
            obj = dict(rans=rans,
                       mask=pack_mask(mask.reshape(rows, nbody)), unit=int(self.unit == "layer"),
                       layers=L, heads=H, dim=d, n=n, nsink=nsink, ntail=ntail,
                       mu=torch.stack(mus), s=torch.stack(ss), sink=dict(k=sk, v=sv),
                       rn=torch.cat(rn) if rn else None,
                       steps=header)
            if state:
                obj["pred"] = self.pred_tag
                if CTX_MODEL == "param":
                    obj["ctx_model"] = "param"
                if self.ctx_pred and self.ctx_spec != CTX_726:
                    obj["ctx_spec"] = self.ctx_spec
                if self.ctx_passes > 1:
                    obj["ctx_passes"] = self.ctx_passes
                if any(part.numel() for part in wide_parts):
                    obj["pred_wide"] = torch.cat(wide_parts)
            if self.tiers:
                obj["tiers"] = (hi, lo, tier_bits)
            if columns is not None:
                obj["columns"] = pack_mask(columns.reshape(-1, dv))
            if fitted is not None or self.shrink:
                obj["shrink"] = fitted if fitted is not None else self.shrink
            if any(norm_parts):
                obj["norm"] = tuple(torch.cat(parts) if parts else None for parts in norm_parts)
            if SIDE:
                if SINK_EXACT:
                    raise ValueError("KVH_SINK_EXACT=1 is not wired into KVH_SIDE=1 packing")
                obj = _pack_side(obj)
            if self.log:
                rel = (err / den.clamp_min(1e-12)).tolist()
                stats = {}
                if self.norm != ("0", "0"):
                    stats = dict(norm_bytes=_nbytes(obj.get("norm")), norm_zero_kv=zero_rows.tolist(),
                                 norm_checked_kv=checked_rows)
                stats.update(n=n, kept=float(mask.float().mean()) if mask.numel() else 0.0,
                             rans=_nbytes(obj["rans"]), mask=_nbytes(obj["mask"]),
                             ms=_nbytes(obj["mu"]) + _nbytes(obj.get("s")), sink=_nbytes(obj["sink"]),
                             rn=_nbytes(obj["rn"]), other=_nbytes(obj.get("columns")) + _nbytes(fitted)
                             + _nbytes(obj.get("tiers")), rel_k=rel[0], rel_v=rel[1])
                with open(self.log, "a") as f:
                    f.write(json.dumps(stats) + "\n")
            # Begin local symbol dump
            if dump_path := os.environ.get("KVH_DUMP", ""):
                import io
                blocks = {}
                streams = iter(zip(syms, grps))
                for layer, recs in enumerate(layout):
                    for j in (order if self.ctx_pred else (0, 1)):
                        kind, rec = "KV"[j], recs[j]
                        if not rec["rows"].numel():
                            continue
                        q, group = next(streams)
                        if self.ctx_pred:
                            group = (group // (PARAM_GROUP_STRIDE if CTX_MODEL == "param" else CTX_BUCKETS)).byte()
                        live = self._code_mask(rec).cpu()
                        if self.ctx_passes > 1:
                            visit = _ctx_visit_order(rec, self.ctx_passes).cpu()
                            row, col = live[visit].nonzero(as_tuple=True)
                            row = visit[row]
                        else:
                            row, col = live.nonzero(as_tuple=True)
                        counts = rec["Rl"]
                        head = rec["head"].cpu()[row]
                        starts = torch.tensor([0, *counts[:-1]]).cumsum(0)
                        blocks[layer, kind] = dict(q=q.cpu(), group=group.cpu(), head=head.short(),
                                                   row=(row - starts[head]).int(), col=col.short(),
                                                   pos=rec["rows"].cpu()[row].int(),
                                                   kept_rows=counts, width=dv)
                # Match the harness serialization, including zip metadata and padding.
                with io.BytesIO() as archive:
                    torch.save(obj, archive)
                    archive_bytes = archive.tell()
                index = getattr(self, "_dump_index", 0)
                if "{item}" in dump_path:
                    dump_path = dump_path.replace("{item}", str(index))
                elif index:
                    stem, ext = os.path.splitext(dump_path)
                    dump_path = f"{stem}-{index}{ext}"
                with open(dump_path, "xb") as stream:
                    torch.save(dict(blocks=blocks, ntail=ntail, archive_bytes=archive_bytes,
                                    log=stats if self.log else None), stream)
                self._dump_index = index + 1
            # End local symbol dump
            if self.pack2:
                obj = _pack2_fields(obj)
                if PACK2_LAYOUT != "mask":
                    obj = _pack2_blob(obj, compact_tables=PACK2_LAYOUT == "tables")
            return obj
        finally:
            self.seen.clear()

    @torch.no_grad()
    @_pred_precision
    def decompress(self, c):
        if "pack2" in c:
            c = _unpack2_blob(c["pack2"])
        if "side" in c:
            c = _unpack_side(c)
        dev = c["mu"].device
        L, H, d, n = c["layers"], c["heads"], c["dim"], c["n"]
        nsink, ntail = c["nsink"], c["ntail"]
        nbody = n - nsink
        if bool(c["unit"]) != (self.unit == "layer"):
            raise ValueError(f"the object was written for unit {'layer' if c['unit'] else 'head'}, "
                             f"the assets hold {self.unit}")
        self._check(L, H, d)
        B, var = self._dev(dev)
        state = None
        order = (0, 1)
        if "pred" in c:
            if not self.pred or c["pred"] != self.pred_tag:
                raise ValueError("archive requires matching predictor assets")
            if self.ctx_pred and c.get("ctx_spec", CTX_726) != self.ctx_spec:
                raise ValueError("archive requires matching ctx layer and bucket settings")
            if self.ctx_pred and c.get("ctx_passes", 1) != self.ctx_passes:
                raise ValueError("archive requires matching ctx pass count")
            if self.ctx_pred and c.get("ctx_model", "archive") != CTX_MODEL:
                raise ValueError("archive requires matching ctx model")
            state = PredState(nbody, self._pred)
            order = tuple("KV".index(k) for k in self.pred["order"])
        dv = H * d if self.unit == "layer" else d
        steps, tstep = self._read_steps(c["steps"])
        nrows = L * H if self.unit == "head" else L
        mask = _decode_mask2(c["mask"], nrows, nbody, ntail)
        mask = mask.view(L, H, nbody) if self.unit == "head" else mask.view(L, nbody)
        layout = self._layout(mask, ntail, steps, tstep, H, var)
        if "tiers" in c:
            hi, lo, packed = c["tiers"]
            self._apply_tiers(layout, var, steps, hi, lo, packed=packed)
        columns = unpack_mask(c["columns"], var.numel() // dv, dv).view_as(var) if "columns" in c else None
        shrink = c.get("shrink")
        ctx = c.get("pred") == "ctx"
        queues = ContextQueues(c["rans"], self._ctx_freq) if ctx and c["rans"] is not None else None
        grps, at = [], 0
        for l in range(L):
            for j in (0, 1):
                rec = layout[l][j]
                if columns is not None:
                    rec["cb"] &= columns[l, j].view_as(rec["cb"])
                    if "ch" in rec:
                        rec["ch"] &= columns[l, j].view_as(rec["ch"])
                cmask = self._code_mask(rec)
                if ctx:
                    rec["cmask"] = cmask
                    continue
                grp = self._grps(rec, cmask)
                rec.update(cmask=cmask, at=at, nsym=grp.numel())
                grps.append(grp)
                at += rec["nsym"]
        sym = tcoder.decode(c["rans"], torch.cat(grps)).to(dev) if at else \
            torch.zeros(0, dtype=torch.int16, device=dev)
        if "pred_wide" in c:
            sym = sym.long()
            sym[sym == -32768] = c["pred_wide"].to(dev)
        cos, sin = rope_cos_sin(n, d, dev)
        hm = hadamard(d).to(dev)
        rn_at = 0
        norm = c.get("norm", (None, None))
        norm_at = [0, 0]
        report_zeros = not self.log and any(t is not None and t.dtype == torch.int8 for t in norm)
        zero_rows = torch.zeros(2, dtype=torch.long, device=dev) if report_zeros else None
        out = []
        for l in range(L):
            if state:
                state.layer(l)
            K = torch.zeros(H, n, d, device=dev)
            V = torch.zeros(H, n, d, device=dev)
            if nsink and isinstance(c["sink"]["k"][l], torch.Tensor):
                K[:, :nsink] = c["sink"]["k"][l].to(dev).float().permute(1, 0, 2)  # exact bf16 sinks
                V[:, :nsink] = c["sink"]["v"][l].to(dev).float().permute(1, 0, 2)
            elif nsink:
                K[:, :nsink] = (sink_dequant(c["sink"]["k"][l], d, dev) @ hm.T).view(nsink, H, d).permute(1, 0, 2)
                V[:, :nsink] = (sink_dequant(c["sink"]["v"][l], d, dev) @ hm.T).view(nsink, H, d).permute(1, 0, 2)
            rms = [None, None]
            if c["rn"] is not None:
                for j, rec in enumerate(layout[l]):
                    count = rec["rows"].numel()
                    if norm[j] is not None and norm[j].dtype == torch.int8:
                        count -= sum(m - a for a, m, _ in rec["spans"])
                    rms[j] = c["rn"][rn_at:rn_at + count].to(dev)
                    rn_at += count
            for j in order:
                rec = layout[l][j]
                nrow = rec["rows"].numel()
                if nrow == 0:
                    continue
                d_fit = shrink[l, j].float() if isinstance(shrink, torch.Tensor) else shrink
                if ctx:
                    y, _ = self._ctx_rows(state, l, j, rec, rec["cmask"], d_fit, queues=queues)
                else:
                    int_symbols = state is not None and self.int_pred
                    y = torch.zeros(nrow, dv, device=dev, dtype=sym.dtype if int_symbols else torch.float32)
                    if rec["nsym"]:
                        y[rec["cmask"]] = sym[rec["at"]:rec["at"] + rec["nsym"]].to(y.dtype)
                    if state:
                        _, y = self._pred_rows(state, l, j, y, rec, rec["cmask"], d_fit, False)
                    elif rec["nsym"]:
                        y = self._reconstruct(y, rec, d_fit)
                mu, s = c["mu"][l, j].float(), c["s"][l, j].float()
                norm_data = row_codes = reference = g = None
                if norm[j] is not None:
                    nbody_rows = sum(m - a for a, m, _ in rec["spans"])
                    if nbody_rows:
                        per_row = 1 if self.unit == "head" else H
                        row_mode = norm[j].dtype == torch.int8
                        count = nbody_rows * per_row if row_mode else H
                        norm_data = norm[j][norm_at[j]:norm_at[j] + count]
                        norm_at[j] += count
                        if row_mode:
                            norm_data = row_codes = norm_data.view(nbody_rows, per_row)
                            reference = self._norm_reference(rec, mu, s)
                if rms[j] is not None:
                    g = self._row_gain(rms[j], row_codes, rec["body"])
                raw = self._raw_rows(y, rec, B[l, j], mu, s, g)
                if norm_data is not None:
                    zeros = self._restore_norm(raw, rec, norm_data, reference)
                    if report_zeros and row_codes is not None:
                        zero_rows[j] += zeros
                if self.unit == "head":
                    for h, (a, m, b) in enumerate(rec["spans"]):
                        if b > a:
                            block = raw[a:b, 0]
                            if j == 0:
                                pos = nsink + rec["rows"][a:b]
                                block = rope(block, cos[pos, 0], sin[pos, 0])
                            (K if j == 0 else V)[h, nsink:nsink + b - a] = block
                else:
                    if j == 0:
                        pos = nsink + rec["rows"]
                        raw = rope(raw, cos[pos], sin[pos])
                    (K if j == 0 else V)[:, nsink:nsink + nrow] = raw.permute(1, 0, 2)
            Rl = layout[l][0]["Rl"]
            cnt = torch.full((H,), nsink + Rl[0], dtype=torch.long, device=dev) if self.unit == "layer" \
                else nsink + torch.tensor(Rl, dtype=torch.long, device=dev)
            mask_out = torch.arange(n, device=dev)[None, :] < cnt[:, None]
            out.append((K[None].bfloat16(), V[None].bfloat16(), mask_out[None]))
        if queues is not None and not torch.equal(queues.cursor, queues.ends):
            raise ValueError("ctx queue lengths disagree with decoded contexts")
        if report_zeros:
            checked = [t.numel() if t is not None and t.dtype == torch.int8 else 0 for t in norm]
            print(f"v10 norm_zero_kv={zero_rows.tolist()} norm_checked_kv={checked}")
        return out
