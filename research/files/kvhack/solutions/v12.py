"""KVzap selection and per-head KLT with lossless prediction of fine-body integers."""
import math
import os
import zlib

import torch
import torch.nn.functional as F

THETA = 1_000_000.0
BIN_LO = -4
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


def sink_quant(x):
    """v8's quant_rows(x, 4): row-RMS Lloyd-Max at 4 bits, two codes per byte, Huffman-only zlib."""
    rms = x.pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-6).half()
    pos = torch.tensor(LM4, device=x.device)
    levels = torch.cat([-pos.flip(0), pos])
    q = torch.bucketize(x / rms.float(), (levels[1:] + levels[:-1]) / 2).to(torch.uint8)
    return dict(q=_zip(_pack4(q)), rms=rms, m=int(x.shape[0]))


def sink_dequant(d, dim, device):
    m = d["m"]
    if m == 0:
        return torch.zeros(0, dim, device=device)
    pos = torch.tensor(LM4, device=device)
    levels = torch.cat([-pos.flip(0), pos])
    q = _unpack4(_unzip(d["q"], device), m * dim, device).view(m, dim)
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


def load_assets(path):
    # Every fixed parameter is in one file (built by tools/pack_v12.py) rather than recomputed: __init__ has to be
    # deterministic in both judge processes, and the judge allows exactly one assets file.
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"v12 needs its fixed parameters at {path}; build them with kvhack/tools/pack_v12.py, or set KVH_ASSETS "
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
    return dict(w=w, b=b, q=q, scale=scale.float(), var=var.float(), unit=unit)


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


class KVCompressor:
    query_window = 1

    def __init__(self, model, tokenizer):
        self.keep = float(os.environ.get("KVH_FINE", "0.2"))
        self.step = (float(os.environ.get("KVH_STEP_K", "1.0")), float(os.environ.get("KVH_STEP_V", "1.5")))
        self.coarse = float(os.environ.get("KVH_COARSE", "4"))
        self.pred = int(os.environ.get("KVH_PRED", "1"))
        self.matches = int(os.environ.get("KVH_MATCHES", "2"))
        self.window = int(os.environ.get("KVH_WINDOW", "128"))
        if self.pred not in (0, 1) or not 0 <= self.matches <= 2 or not 3 <= self.window <= 255:
            raise ValueError("expected PRED 0/1, MATCHES 0..2 and WINDOW 3..255")
        self.tailstep = float(os.environ.get("KVH_TAILSTEP", "0.5"))
        self.sink = int(os.environ.get("KVH_SINK", "4"))
        self.tail = int(os.environ.get("KVH_TAIL", "128"))
        # Odd window: a slot takes the best score within POOL // 2 tokens, so spans around a strong token are kept
        # together (copying an answer needs the tokens after its key, not only the key).
        self.pool = int(os.environ.get("KVH_POOL", "1"))
        if self.pool < 1 or self.pool % 2 == 0:
            raise ValueError("KVH_POOL must be a positive odd window")
        if not 0 <= self.keep <= 1 or self.sink < 0 or self.tail < 0:
            raise ValueError("invalid fine fraction, sink or tail length")
        if not all(math.isfinite(x) and x > 0 for x in (*self.step, self.tailstep)) or not (
                self.coarse == 0 or math.isfinite(self.coarse) and self.coarse >= 1):
            raise ValueError("steps must be positive and the coarse multiplier must be zero (evict) or at least one")
        if model is not None:
            cfg = model.config
            theta = getattr(cfg, "rope_theta", None) or cfg.rope_parameters["rope_theta"]
            if float(theta) != THETA:
                raise ValueError(f"the transform assumes RoPE theta {THETA}, this model uses {float(theta)}")
        path = os.environ.get("KVH_ASSETS", "")
        if not path:
            path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets.pt")
        a = load_assets(path)
        self.w, self.b, self.unit = a["w"], a["b"], a["unit"]
        self.q, self.scale, self.var = a["q"], a["scale"], a["var"]  # int8 [layers, 2, (heads), dim, dim]
        if self.unit != "head":
            raise ValueError("soft eviction requires per-head KLT assets")
        self._on = None
        if model is not None:
            # Build the fixed basis before the first timed item.
            self._dev(next(model.parameters()).device)
        self.seen = {}  # layer -> scores [kv_heads, n] of the last prefill, dropped by compress()

    def _dev(self, dev):
        if self._on != dev:
            self._B = orthonormal(self.q, self.scale, dev)
            self._cols = {}
            for l in range(self.var.shape[0]):
                for j, step in enumerate(self.step):
                    spread = self.var[l, j].double().clamp_min(1e-24).sqrt()
                    for tier, delta in enumerate((step, step * self.tailstep, step * self.coarse)):
                        if tier == 2 and not self.coarse:
                            continue
                        active = (2 * (spread / delta).log2()).round() >= BIN_LO
                        self._cols[l, j, tier] = [row.nonzero().flatten().to(dev) for row in active]
            self._on = dev

    @torch.no_grad()
    def observe_prefill(self, layer_idx, hidden_states, queries, keys, values):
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

    def _scores(self, kv):
        n, Hn = kv[0][0].shape[2], kv[0][0].shape[1]
        if not self.seen:
            raise RuntimeError("v12 takes its scores from observe_prefill; the judge calls it during prefill and "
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

    def _select(self, scores, nsink, ntail):
        body = scores[:, :, nsink:].clone(memory_format=torch.contiguous_format)
        if self.pool > 1:
            body = F.max_pool1d(body, self.pool, 1, self.pool // 2)
        if ntail:
            body[:, :, -ntail:] = float("inf")
        flat = body.reshape(-1)
        count = max(round(self.keep * flat.numel()), body.shape[0] * body.shape[1] * ntail)
        fine = torch.zeros_like(flat, dtype=torch.bool)
        fine[flat.argsort(descending=True)[:count]] = True
        return fine.view_as(body)

    def _blocks(self, l, j, rows):
        step = self.step[j]
        for tier, delta in enumerate((step, step * self.tailstep, step * self.coarse)):
            if tier == 2 and not self.coarse:
                continue
            for h, cols in enumerate(self._cols[l, j, tier]):
                pos = rows[h][tier]
                if pos.numel() and cols.numel():
                    yield h, pos, cols, delta, tier

    @torch.no_grad()
    def compress(self, kv, queries, info):
        L = len(kv)
        _, H, n, d = kv[0][0].shape
        dev = kv[0][0].device
        if self.q.shape != (L, 2, H, d, d):
            raise ValueError("per-head KLT basis does not match the cache")
        self._dev(dev)
        nsink = min(self.sink, n)
        ntail = min(self.tail, n - nsink)
        nmain = n - nsink - ntail
        try:
            fine = self._select(self._scores(kv), nsink, ntail)[:, :, :nmain]
        finally:
            self.seen.clear()
        rows = _positions(fine, ntail, self.coarse)
        mask = pack_mask(fine.reshape(L * H, nmain))
        cos, sin = rope_cos_sin(n, d, dev)
        hm = hadamard(d).to(dev)
        fine_blocks = []
        mus, scales, sinks, streams = [], [], [], []
        for l, layer in enumerate(kv):
            for j, tensor in enumerate(layer):
                raw = tensor[0].float().transpose(0, 1)
                if nsink:
                    sinks.append(sink_quant(raw[:nsink].reshape(-1, d) @ hm))
                if j == 0:
                    raw = rope(raw, cos, sin, inverse=True)
                body = raw[nsink:]
                parts = [[], []]
                if body.shape[0]:
                    mu = body.mean(0)
                    x = body - mu
                    s = x.square().mean((0, 2)).sqrt().clamp_min(1e-6)
                    y = torch.bmm((x / s[None, :, None]).transpose(0, 1), self._B[l, j])
                    for h, pos, cols, delta, tier in self._blocks(l, j, rows[l]):
                        # Gather adjacent coordinates, then place each coordinate's symbols together for deflate.
                        q = (y[h, pos[:, None], cols] / delta).round().clamp(-32767, 32767)
                        q = q.to(torch.int16)
                        if self.pred and tier == 0:
                            fine_blocks.append(q)
                        else:
                            parts[int(tier == 2)].append(q.T.reshape(-1))
                else:
                    mu = raw.new_zeros(H, d)
                    s = raw.new_ones(H)
                mus.append(mu.half())
                scales.append(s.half())
                streams.append(tuple(encode_ints(torch.cat(p)) if p else None for p in parts))
        obj = dict(n=n, nsink=nsink, ntail=ntail, mask=mask, streams=streams, sinks=sinks,
                   mu=torch.stack(mus).view(L, 2, H, d), s=torch.stack(scales).view(L, 2, H))
        if fine_blocks:
            obj["pred"] = encode_fine(fine_blocks, self.matches, self.window)
        return obj

    @torch.no_grad()
    def decompress(self, c):
        mu, scales = c["mu"], c["s"]
        L, _, H, d = mu.shape
        dev = mu.device
        self._dev(dev)
        n, nsink, ntail = c["n"], c["nsink"], c["ntail"]
        nbody = n - nsink
        fine = unpack_mask(c["mask"], L * H, nbody - ntail).reshape(L, H, nbody - ntail)
        rows = _positions(fine, ntail, self.coarse)
        cos, sin = rope_cos_sin(n, d, dev)
        hm = hadamard(d).to(dev)
        predicted = iter(())
        if "pred" in c:
            shapes = [(fine_pos.numel(), cols.numel()) for l in range(L) for j in (0, 1)
                      for (fine_pos, _, _), cols in zip(rows[l], self._cols[l, j, 0])
                      if fine_pos.numel() and cols.numel()]
            predicted = decode_fine(c["pred"], shapes, self.matches, dev)
        out = []
        for l in range(L):
            layer = []
            for j in (0, 1):
                i = 2 * l + j
                raw = torch.empty((n, H, d), device=dev)
                if nsink:
                    raw[:nsink] = (sink_dequant(c["sinks"][i], d, dev) @ hm.T).view(nsink, H, d)
                if nbody:
                    ints = [decode_ints(p, dev) if p is not None else None for p in c["streams"][i]]
                    at = [0, 0]
                    y = torch.zeros((H, nbody, d), device=dev)
                    for h, pos, cols, delta, tier in self._blocks(l, j, rows[l]):
                        if tier == 0 and "pred" in c:
                            q = next(predicted)
                        else:
                            stream = int(tier == 2)
                            end = at[stream] + pos.numel() * cols.numel()
                            q = ints[stream][at[stream]:end].view(cols.numel(), pos.numel()).T
                            at[stream] = end
                        y[h, pos[:, None], cols] = q.float() * delta
                    x = torch.bmm(y, self._B[l, j].transpose(1, 2)).transpose(0, 1)
                    x = x * scales[l, j].float()[None, :, None] + mu[l, j].float()
                    raw[nsink:] = rope(x, cos[nsink:], sin[nsink:]) if j == 0 else x
                layer.append(raw.transpose(0, 1).unsqueeze(0).to(torch.bfloat16).contiguous())
            if not self.coarse:
                mask = F.pad(fine[l], (nsink, ntail), value=True)
                layer.append(mask[None])
            out.append(tuple(layer))
        return out


def _positions(fine, ntail, with_coarse):
    L, H, nmain = fine.shape
    counts = fine.sum(-1).flatten().tolist()
    # Two nonzero calls for the whole cache. Both lists are head-major and in original token order.
    def positions(mask, sizes):
        return mask.reshape(-1).nonzero().flatten().remainder_(max(1, nmain)).split(sizes)

    selected = positions(fine, counts)
    coarse = positions(~fine, [nmain - m for m in counts]) if with_coarse else [None] * len(counts)
    tail = torch.arange(nmain, nmain + ntail, device=fine.device)
    heads = list(zip(selected, [tail] * (L * H), coarse))
    return [heads[l * H:(l + 1) * H] for l in range(L)]


def encode_ints(q):
    """Two signed nibbles per byte, with -8 reserved for a literal int16."""
    n = q.numel()
    escaped = (q < -7) | (q > 7)
    code = torch.where(escaped, 8, q & 15).to(torch.uint8)
    if n % 2:
        code = F.pad(code, (0, 1))
    packed = (code[::2] | (code[1::2] << 4)).cpu().numpy()
    # RLE deflate handles long zero runs. Trees adapt locally as the coordinate changes.
    z = zlib.compressobj(1, zlib.DEFLATED, -15, 9, zlib.Z_RLE)
    payload = z.compress(packed) + z.flush()
    return (n, torch.frombuffer(bytearray(payload), dtype=torch.uint8), q[escaped].cpu())


def decode_ints(obj, dev):
    n, payload, escapes = obj
    raw = zlib.decompress(payload.cpu().numpy().tobytes(), -15)
    if n == 0:
        return torch.empty(0, dtype=torch.int16, device=dev)
    packed = torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(dev)
    nib = torch.stack((packed & 15, packed >> 4), dim=1).reshape(-1)[:n]
    q = (nib ^ 8).to(torch.int16) - 8
    if escapes.numel():
        q[nib == 8] = escapes.to(dev)
    return q


FRAME = 256
SEARCH_DIMS = 12
STRIP = 8
GROUP = 8


class _Frames:
    """Equal-length prediction frames for ragged (layer, kind, head) sequences."""

    def __init__(self, shapes, device):
        self.shapes = shapes
        self.width = min(FRAME, max(n for n, d in shapes))
        self.dim = max(d for n, d in shapes)
        self.counts = [(n + self.width - 1) // self.width for n, d in shapes]
        owners = [u for u, count in enumerate(self.counts) for _ in range(count)]
        self.owner = torch.tensor(owners, device=device)
        self.size = len(owners)
        # Fit one complete frame near the middle of each sequence, or its only partial frame.
        samples = []
        start = 0
        for (n, d), count in zip(shapes, self.counts):
            samples.append(start + max(0, (n // self.width - 1) // 2))
            start += count
        self.sample = torch.tensor(samples, device=device)

    def pack(self, blocks):
        bank = blocks[0].new_zeros(self.size, self.width + 1, self.dim)
        start = 0
        for q, count in zip(blocks, self.counts):
            n, d = q.shape
            full, tail = divmod(n, self.width)
            bank[start:start + full, 1:, :d] = q[:full * self.width].reshape(full, self.width, d)
            if tail:
                bank[start + full, 1:tail + 1, :d] = q[-tail:]
            start += count
        return bank

    def unpack(self, bank):
        start = 0
        for (n, d), count in zip(self.shapes, self.counts):
            yield bank[start:start + count, 1:, :d].reshape(-1, d)[:n]
            start += count


def _weighted(ref, weight):
    # Signed Q6. Ties round upward on both devices. Products fit in int32.
    return (ref.int() * weight + 32) >> 6


def _search_keys(history):
    keys = history[:, 1:, :SEARCH_DIMS].float().transpose(1, 2).contiguous()
    return keys, keys.square().sum(1, keepdim=True)


def _match(remainder, keys, norm, ranks, candidates, window, previous):
    # 2 <leftover, key> - ||key||² is the reduction in squared error at unit gain.
    score = torch.bmm(remainder[:, :, :keys.shape[1]].float(), keys)
    score.mul_(2).sub_(norm)
    lag = ranks[:, None] - candidates
    score.masked_fill_((lag < 3) | (lag > window), -torch.inf)
    if previous is not None:
        score.masked_fill_(previous[:, :, None] == candidates, -torch.inf)
    best, index = score.max(-1)
    return torch.where(best > 0, index + 1, 0)


def _residual(history, start, end, keys, norm, candidates, window, matches, weights=None, valid=None):
    device = history.device
    ranks = torch.arange(start, end, device=device)
    lanes = torch.arange(history.shape[0], device=device)[:, None]
    leftover = history[:, start:end].int()
    fit_refs, offsets = [], []
    previous = None
    for tap in range(2 + matches):
        if tap < 2:
            ref = history[:, (ranks - tap - 1).clamp_min(0)]
        else:
            previous = _match(leftover, keys, norm, ranks, candidates, window, previous)
            ref = history[lanes, previous]
            offsets.append(torch.where(previous > 0, ranks - previous, 0).byte())
        if weights is None:
            # Fit each direction to the error left by the preceding, already rounded taps.
            x = ref.float() * valid
            gain = (x * leftover).sum(1) / x.square().sum(1).clamp_min(1)
            weight = (64 * gain.clamp(-1, 1)).round().to(torch.int8)
            fit_refs.append(ref)
        else:
            weight = weights[:, tap]
        leftover.sub_(_weighted(ref, weight[:, None]))
    return leftover.short(), fit_refs, offsets


def _fit_weights(sample, candidates, lengths, matches, window):
    valid = (candidates <= lengths[:, None])[:, :, None]
    keys, norm = _search_keys(sample) if matches else (None, None)
    # Provisional scalar fits let the second search see what the first match left over.
    _, refs, _ = _residual(sample, 1, sample.shape[1], keys, norm, candidates, window, matches, valid=valid)
    # Joint least squares per direction on those references. A small ridge handles duplicate taps.
    refs.append(sample[:, 1:])
    design = torch.stack(refs, dim=-1).transpose(1, 2).contiguous().float()
    design.mul_(valid.transpose(1, 2).unsqueeze(-1))
    gram = design.transpose(-1, -2) @ design
    gram_x = gram[..., :-1, :-1].contiguous()
    diag = gram_x.diagonal(dim1=-2, dim2=-1)
    diag.add_(diag.amax(-1, keepdim=True).clamp_min(1) * 1e-4)
    weights = torch.linalg.solve(gram_x, gram[..., :-1, -1:])
    return (weights.squeeze(-1).transpose(1, 2).clamp(-1, 1) * 64).round().to(torch.int8)


def _side_bytes(x):
    data = x.contiguous().view(torch.uint8).cpu().numpy()
    z = zlib.compressobj(1, zlib.DEFLATED, -15)
    return torch.frombuffer(bytearray(z.compress(data) + z.flush()), dtype=torch.uint8)


def encode_fine(blocks, matches, window):
    layout = _Frames([q.shape for q in blocks], blocks[0].device)
    history = layout.pack(blocks)
    device = history.device
    candidates = torch.arange(1, layout.width + 1, device=device)
    lengths = torch.tensor([min(n, layout.width) for n, d in layout.shapes], device=device)
    weights = _fit_weights(history[layout.sample], candidates, lengths, matches, window)
    frame_weights = weights[layout.owner]
    keys, norm = _search_keys(history) if matches else (None, None)
    residual = torch.empty_like(history)
    offsets = torch.empty(layout.size, layout.width, matches, dtype=torch.uint8, device=device)
    # Integer lifting makes the encoder's supplied q exactly the decoder's restored history.
    # This permits searching several target ranks at once without a floating-point feedback path.
    for start in range(1, layout.width + 1, STRIP):
        end = min(start + STRIP, layout.width + 1)
        err, _, lags = _residual(history, start, end, keys, norm, candidates, window, matches, frame_weights)
        residual[:, start:end] = err
        if matches:
            offsets[:, start - 1:end - 1] = torch.stack(lags, -1)
    streams = []
    group = []
    for block in layout.unpack(residual):
        group.append(block.T.reshape(-1))
        if len(group) == GROUP:
            streams.append(encode_ints(torch.cat(group)))
            group.clear()
    if group:
        streams.append(encode_ints(torch.cat(group)))
    return streams, _side_bytes(weights), _side_bytes(offsets.transpose(1, 2)) if matches else None


def decode_fine(obj, shapes, matches, device):
    streams, gain_bytes, lag_bytes = obj
    layout = _Frames(shapes, device)
    blocks = []
    for i, stream in enumerate(streams):
        group = shapes[i * GROUP:(i + 1) * GROUP]
        symbols = decode_ints(stream, device)
        for (n, d), q in zip(group, symbols.split([n * d for n, d in group])):
            blocks.append(q.view(d, n).T)
    history = layout.pack(blocks)
    del blocks
    weights = _unzip(gain_bytes, device).view(torch.int8).reshape(len(shapes), 2 + matches, layout.dim)
    weights = weights[layout.owner]
    if matches:
        offsets = _unzip(lag_bytes, device).view(layout.size, matches, layout.width)
        ranks = torch.arange(1, layout.width + 1, device=device)
        refs = torch.where(offsets > 0, ranks - offsets, 0)
    lanes = torch.arange(layout.size, device=device)
    # Row zero is the all-zero reference for missing history and rejected matches.
    for t in range(1, layout.width + 1):
        pred = _weighted(history[:, t - 1], weights[:, 0])
        pred.add_(_weighted(history[:, max(0, t - 2)], weights[:, 1]))
        for m in range(matches):
            ref = history[lanes, refs[:, m, t - 1]]
            pred.add_(_weighted(ref, weights[:, 2 + m]))
        # Encode and decode modulo 2^16. Even opposite-sign int16 extremes round trip.
        history[:, t].add_(pred)
    return layout.unpack(history)
