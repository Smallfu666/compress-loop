"""KVzap with anchor-lifted sketches (KVH_LIFT=90/110/130) or the original c01 soft eviction."""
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
    # Every fixed parameter is in one file (built by tools/pack_v11.py) rather than recomputed: __init__ has to be
    # deterministic in both judge processes, and the judge allows exactly one assets file.
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"v11 needs its fixed parameters at {path}; build them with kvhack/tools/pack_v11.py, or set KVH_ASSETS "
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


class _SoftEviction:
    query_window = 1

    def __init__(self, model, tokenizer):
        self.keep = float(os.environ.get("KVH_FINE", "0.2"))
        self.step = (float(os.environ.get("KVH_STEP_K", "1.0")), float(os.environ.get("KVH_STEP_V", "1.5")))
        self.coarse = float(os.environ.get("KVH_COARSE", "4"))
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
        if not all(math.isfinite(x) and x > 0 for x in (*self.step, self.tailstep, self.coarse)) or self.coarse < 1:
            raise ValueError("steps must be positive and the coarse multiplier must be at least one")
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
            raise RuntimeError("v11 takes its scores from observe_prefill; the judge calls it during prefill and "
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
            for h, cols in enumerate(self._cols[l, j, tier]):
                pos = rows[h][tier]
                if pos.numel() and cols.numel():
                    yield h, pos, cols, delta, int(tier == 2)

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
        rows = _positions(fine, ntail)
        mask = pack_mask(fine.reshape(L * H, nmain))
        cos, sin = rope_cos_sin(n, d, dev)
        hm = hadamard(d).to(dev)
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
                    for h, pos, cols, delta, stream in self._blocks(l, j, rows[l]):
                        # Gather adjacent coordinates, then place each coordinate's symbols together for deflate.
                        q = (y[h, pos[:, None], cols] / delta).round().clamp(-32767, 32767)
                        parts[stream].append(q.to(torch.int16).T.reshape(-1))
                else:
                    mu = raw.new_zeros(H, d)
                    s = raw.new_ones(H)
                mus.append(mu.half())
                scales.append(s.half())
                streams.append(tuple(encode_ints(torch.cat(p)) if p else None for p in parts))
        return dict(n=n, nsink=nsink, ntail=ntail, mask=mask, streams=streams, sinks=sinks,
                    mu=torch.stack(mus).view(L, 2, H, d), s=torch.stack(scales).view(L, 2, H))

    @torch.no_grad()
    def decompress(self, c):
        mu, scales = c["mu"], c["s"]
        L, _, H, d = mu.shape
        dev = mu.device
        self._dev(dev)
        n, nsink, ntail = c["n"], c["nsink"], c["ntail"]
        nbody = n - nsink
        fine = unpack_mask(c["mask"], L * H, nbody - ntail).reshape(L, H, nbody - ntail)
        rows = _positions(fine, ntail)
        cos, sin = rope_cos_sin(n, d, dev)
        hm = hadamard(d).to(dev)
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
                    for h, pos, cols, delta, stream in self._blocks(l, j, rows[l]):
                        end = at[stream] + pos.numel() * cols.numel()
                        q = ints[stream][at[stream]:end].view(cols.numel(), pos.numel())
                        y[h, pos[:, None], cols] = q.T.float() * delta
                        at[stream] = end
                    x = torch.bmm(y, self._B[l, j].transpose(1, 2)).transpose(0, 1)
                    x = x * scales[l, j].float()[None, :, None] + mu[l, j].float()
                    raw[nsink:] = rope(x, cos[nsink:], sin[nsink:]) if j == 0 else x
                layer.append(raw.transpose(0, 1).unsqueeze(0).to(torch.bfloat16).contiguous())
            out.append(tuple(layer))
        return out


def _positions(fine, ntail):
    L, H, nmain = fine.shape
    counts = fine.sum(-1).flatten().tolist()
    # Two nonzero calls for the whole cache. Both lists are head-major and in original token order.
    def positions(mask, sizes):
        return mask.reshape(-1).nonzero().flatten().remainder_(max(1, nmain)).split(sizes)

    selected = positions(fine, counts)
    coarse = positions(~fine, [nmain - m for m in counts])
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


_BUDGETS = {
    90: ((112, 176), (80, 96)),
    110: ((104, 152), (64, 64)),
    130: ((96, 136), (56, 40)),
}
_TAIL_BITS = (160, 224)


class _VisibleRows:
    """Map original positions to compact, head-padded rows and three disjoint coding passes."""

    def __init__(self, keep, anchors, width):
        counts = keep.sum(1)
        self.count = counts.clamp_min(1)[:, None]
        self.valid = torch.arange(width, device=keep.device)[None] < counts[:, None]
        self.head, self.pos = keep.nonzero(as_tuple=True)
        self.row = torch.arange(self.pos.numel(), device=keep.device) - (counts.cumsum(0) - counts)[self.head]
        tail = self.pos >= anchors.shape[1]
        primary = F.pad(anchors, (0, keep.shape[1] - anchors.shape[1]))[self.head, self.pos]
        self.groups = [(self.head[group], self.row[group]) for group in (tail, primary, ~(tail | primary))]

    def project(self, values, basis):
        compact = values.new_zeros(*self.valid.shape, values.shape[-1])
        compact[self.head, self.row] = values
        coeff = torch.bmm(compact, basis)
        mean = (coeff.sum(1) / self.count).half()
        centered = (coeff - mean.float()[:, None]) * self.valid[..., None]
        spread = (centered.square().sum(1) / self.count).sqrt().clamp_min(1e-6).half()
        return centered / spread.float()[:, None], torch.stack((mean, spread))

    def predict(self, decoded):
        keys, values = decoded.unbind()
        features = keys[..., :24]
        train = features.clone()
        train[self.groups[2]] = 0
        gram = train.transpose(1, 2) @ train
        gram.diagonal(dim1=1, dim2=2).add_(16)
        weights = torch.linalg.solve(gram, train.transpose(1, 2) @ values)
        heads, rows = self.groups[2]
        return (features @ weights)[heads, rows]

    def prefer_lift(self, direct_error, lifted_error):
        change = direct_error.new_zeros(*self.valid.shape, direct_error.shape[-1])
        change[self.groups[2]] = lifted_error.square() - direct_error.square()
        return change.sum(1) < 0


class _Planes:
    """The bit order is shared by the encoder and decoder, including tied marginal gains."""

    def __init__(self, offers, heads, bits):
        chosen = offers[:, :bits]
        columns = chosen // 4
        widths = columns.new_zeros(offers.shape[0], offers.shape[1] // 4)
        widths.scatter_add_(1, columns, torch.ones_like(columns))
        self.widths = widths[heads]
        self.columns = columns[heads]
        self.shifts = (chosen % 4).int()[heads]
        self.size = heads.numel() * ((bits + 7) // 8)

    def pack(self, codes):
        planes = (codes.gather(1, self.columns).int() >> self.shifts) & 1
        return pack_mask(planes).flatten()

    def unpack(self, payload):
        rows, bits = self.columns.shape
        planes = unpack_mask(payload.view(rows, -1), rows, bits).int() << self.shifts
        codes = torch.zeros_like(self.widths, dtype=torch.int32)
        return codes.scatter_add_(1, self.columns, planes)


class _Lloyd:
    def __init__(self, device):
        gains = (1 - .36338, .36338 - .11748, .11748 - .03455, .03455 - .00950)
        self.gains = torch.tensor(gains, dtype=torch.float64, device=device)
        positive = ((.797885,), (.45278, 1.51042), (.2451, .7560, 1.3439, 2.1519), LM4)
        levels = torch.zeros(5, 16)
        cuts, offsets = [], [0]
        for width, values in enumerate(positive, 1):
            table = torch.tensor([-value for value in reversed(values)] + list(values))
            levels[width, :table.numel()] = table
            offsets.append(len(cuts))
            cuts.extend(((table[:-1] + table[1:]) / 2 + width * 8).tolist())
        self.levels = levels.to(device)
        self.offsets = torch.tensor(offsets, device=device)
        self.cuts = torch.tensor(cuts, device=device)

    def quantize(self, values, widths):
        # The four disjoint intervals let one bucketize handle all widths, including zero.
        codes = torch.bucketize(values.clamp(-3, 3) + 8 * widths, self.cuts) - self.offsets[widths]
        return codes, self.levels[widths, codes]

    def passes(self, layout, stats, point):
        dim = stats.shape[-1]
        for kind in (0, 1):
            gains = stats[kind, 1].double().square()[..., None] * self.gains
            order = gains.flatten(1).argsort(dim=1, descending=True, stable=True)
            for group, (indices, budget) in enumerate(zip(layout.groups, (_TAIL_BITS, *_BUDGETS[point]))):
                heads = indices[0]
                if heads.numel():
                    bits = max(1, round(budget[kind] * dim / 128))
                    yield kind, indices, _Planes(order, heads, bits), kind == 1 and group == 2


class KVCompressor(_SoftEviction):
    def __init__(self, model, tokenizer):
        self.point = int(os.environ.get("KVH_LIFT", "0"))
        if self.point and self.point not in _BUDGETS:
            raise ValueError("KVH_LIFT must be 0, 90, 110 or 130")
        super().__init__(model, tokenizer)

    def _dev(self, dev):
        if not self.point:
            return super()._dev(dev)
        if self._on != dev:
            self._B = orthonormal(self.q, self.scale, "cpu").to(dev)
            self._lloyd = _Lloyd(dev)
            self._on = dev

    def _route(self, kv, sinks, tail):
        try:
            scores = self._scores(kv)
        finally:
            self.seen.clear()
        keep = self._select(scores, sinks, tail)
        body = keep[..., :keep.shape[-1] - tail]
        priority = scores[..., sinks:sinks + body.shape[-1]][body]
        flags = torch.zeros_like(priority, dtype=torch.bool)
        flags[priority.argsort(descending=True)[:round(priority.numel() / 4)]] = True
        anchors = torch.zeros_like(body)
        anchors[body] = flags
        return keep, anchors, pack_mask(body.flatten(0, 1)), pack_mask(flags[None])

    def _encode(self, layout, stats, source):
        decoded = torch.zeros_like(source)
        use = torch.zeros_like(stats[0, 0], dtype=torch.bool)
        chunks = []
        for kind, indices, planes, bridge in self._lloyd.passes(layout, stats, self.point):
            target = source[kind][indices]
            codes, direct = self._lloyd.quantize(target, planes.widths)
            if bridge:
                prediction = layout.predict(decoded)
                residual, delta = self._lloyd.quantize(target - prediction, planes.widths)
                use = layout.prefer_lift(direct - target, prediction + delta - target)
                codes = torch.where(use[indices[0]], residual, codes)
            else:
                decoded[kind][indices] = direct
            chunks.append(planes.pack(codes))
        return chunks, use

    def _decode(self, layout, stats, use, payload):
        decoded = stats.new_zeros(2, *layout.valid.shape, stats.shape[-1], dtype=torch.float32)
        offset = 0
        for kind, indices, planes, bridge in self._lloyd.passes(layout, stats, self.point):
            codes = planes.unpack(payload[offset:offset + planes.size])
            offset += planes.size
            values = self._lloyd.levels[planes.widths, codes]
            if bridge:
                values += layout.predict(decoded) * use[indices[0]]
            decoded[kind][indices] = values
        mean, spread = stats.float().unbind(1)
        return decoded * spread[:, :, None] + mean[:, :, None], offset

    @torch.no_grad()
    def compress(self, kv, queries, info):
        if not self.point:
            return super().compress(kv, queries, info)
        layers = len(kv)
        batch, heads, length, dim = kv[0][0].shape
        device = kv[0][0].device
        if batch != 1 or self.q.shape != (layers, 2, heads, dim, dim):
            raise ValueError("per-head KLT basis does not match cache")
        self._dev(device)
        sinks = min(length, self.sink)
        tail = min(length - sinks, self.tail)
        keep, anchors, mask, flags = self._route(kv, sinks, tail)
        widths = keep.sum(-1).amax(-1).tolist()
        cos, sin = rope_cos_sin(length, dim, device)
        first = torch.stack([tensor[0, :, :sinks] for layer in kv for tensor in layer])
        sink_data = sink_quant(first.reshape(-1, dim).float() @ hadamard(dim).to(device))
        metadata, chunks, gates = [], [], []
        for layer, (keys, values) in enumerate(kv):
            layout = _VisibleRows(keep[layer], anchors[layer], widths[layer])
            pos = layout.pos + sinks
            raw = keys[0, layout.head, pos].float()
            raw = rope(raw, cos[pos, 0], sin[pos, 0], inverse=True)
            key, key_stats = layout.project(raw, self._B[layer, 0])
            value, value_stats = layout.project(values[0, layout.head, pos].float(), self._B[layer, 1])
            stats = torch.stack((key_stats, value_stats))
            parts, use = self._encode(layout, stats, torch.stack((key, value)))
            metadata.append(stats)
            chunks.extend(parts)
            gates.append(use)
        payload = torch.cat(chunks) if chunks else mask.new_empty(0)
        return dict(point=self.point, length=length, sinks=sink_data, mask=mask, flags=flags,
                    stats=torch.stack(metadata), use=pack_mask(torch.cat(gates)), payload=payload)

    @torch.no_grad()
    def decompress(self, obj):
        if not self.point:
            return super().decompress(obj)
        if obj["point"] != self.point:
            raise ValueError("archive and KVH_LIFT settings differ")
        stats, payload = obj["stats"], obj["payload"]
        device = stats.device
        self._dev(device)
        layers, _, _, heads, dim = stats.shape
        length = obj["length"]
        sinks = min(length, self.sink)
        tail = min(length - sinks, self.tail)
        body = unpack_mask(obj["mask"], layers * heads, length - sinks - tail).view(layers, heads, -1)
        anchors = torch.zeros_like(body)
        flags = obj["flags"]
        anchors.masked_scatter_(body, unpack_mask(flags, 1, flags.numel() * 8))
        keep = F.pad(body, (0, tail), value=True)
        widths = keep.sum(-1).amax(-1).tolist()
        use = unpack_mask(obj["use"], layers * heads, dim).view(layers, heads, dim)
        first = sink_dequant(obj["sinks"], dim, device) @ hadamard(dim).to(device).T
        first = first.view(layers, 2, heads, sinks, dim)
        cos, sin = rope_cos_sin(length, dim, device)
        out = []
        for layer, width in enumerate(widths):
            layout = _VisibleRows(keep[layer], anchors[layer], width)
            coeff, size = self._decode(layout, stats[layer], use[layer], payload)
            payload = payload[size:]
            raw = coeff @ self._B[layer].transpose(-1, -2)
            pos = layout.pos + sinks
            indices = layout.head, layout.row
            raw[0][indices] = rope(raw[0][indices], cos[pos, 0], sin[pos, 0])
            raw.masked_fill_(~layout.valid[None, :, :, None], 0)
            keys, values = torch.cat((first[layer], raw), dim=2).bfloat16().unbind()
            mask = F.pad(layout.valid, (sinks, 0), value=True)
            out.append((keys[None], values[None], mask[None]))
        if payload.numel():
            raise ValueError("unexpected bytes after sketch payload")
        return out
