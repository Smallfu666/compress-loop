"""Reconstruct all 36 layers from a shared 3-bit vector with a nonlinear residual."""
import os
import torch

RANK = 1536
THETA = 1_000_000.0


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


def normalize(kv):
    n = kv[0][0].shape[2]
    device = kv[0][0].device
    cos, sin = rope_cos_sin(n, 128, device)
    x = torch.empty(n - 1, len(kv), 2, 8, 128, dtype=torch.float16, device=device)
    means, scales, sink = [], [], []
    for i, pair in enumerate(kv):
        for j, raw in enumerate(pair):
            sink.append(raw[0, :, 0])
            y = raw[0, :, 1:].transpose(0, 1).float()
            if j == 0:
                y = rope(y, cos[1:], sin[1:], inverse=True)
            mu = y.mean(0)
            s = (y - mu).square().mean((0, 2)).clamp_min(1e-10).sqrt()
            x[:, i, j] = (y - mu) / s[:, None]
            means.append(mu.half())
            scales.append(s.half())
    side = (torch.stack(sink), torch.stack(means), torch.stack(scales))
    return x.flatten(1), side


def unpack_matrix(obj):
    data, step = obj
    q = torch.stack((data & 15, data >> 4), dim=-1).flatten(-2)
    return ((q.float() - 7) * step.float()).flatten(1)


def quantize(z):
    std = z.square().mean(0).sqrt().clamp_min(1e-5).half()
    # Eight-level normal-source quantizer, symmetric around zero.
    y = z / std.float()
    mag = (y.abs() > .50055).byte() + (y.abs() > 1.04995).byte() + (y.abs() > 1.7479).byte()
    return mag | ((y < 0).byte() << 2), std


def pack(q):
    # Eight 3-bit symbols per three contiguous bytes.
    v = q.reshape(q.size(0), -1, 8).int()
    word = (v << (3 * torch.arange(8, device=q.device, dtype=torch.int32))).sum(-1, dtype=torch.int32)
    return torch.stack((word, word >> 8, word >> 16), dim=-1).byte().contiguous()


def unpack(b):
    x = b.int()
    word = x[..., 0] | (x[..., 1] << 8) | (x[..., 2] << 16)
    shifts = 3 * torch.arange(8, device=b.device, dtype=torch.int32)
    return ((word[..., None] >> shifts) & 7).flatten(1).byte()


def levels(q):
    centers = torch.tensor([.2451, .7560, 1.3439, 2.1519], device=q.device)
    return centers[(q & 3).long()] * (1 - 2 * (q >> 2).float())


def analysis_matrix(a):
    g = a @ a.T
    g.diagonal().add_(1e-4)
    return (torch.linalg.solve(g, torch.eye(g.shape[0], device=a.device)) @ a).T.contiguous().half()


class KVCompressor:
    query_window = 1

    def __init__(self, model, tokenizer):
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets.pt")
        params = torch.load(p, map_location="cuda", weights_only=True)
        self.center = unpack_matrix(params["center"]).half()
        self.filter = params["filter"]
        self.analysis = None
        self.mode = "synthesis"

    @torch.no_grad()
    def compress(self, kv, queries, info):
        if self.analysis is None:
            self.analysis = analysis_matrix(self.center.float())
        x, side = normalize(kv)
        z = torch.cat([(chunk @ self.analysis).float() for chunk in x.split(2048)])
        codes, scale = quantize(z)
        return pack(codes), side, scale

    @torch.no_grad()
    def decompress(self, obj):
        wire, side, scale = obj
        q = levels(unpack(wire))
        coeff = (q * scale.float()).half()
        hidden = features(q, self.filter) if self.mode == "synthesis" else None
        n = wire.shape[0] + 1
        cos, sin = rope_cos_sin(n, 128, wire.device)
        layers = []
        for layer in range(36):
            part = slice(layer * 2048, (layer + 1)*2048)
            y = (coeff @ self.center[:, part]).float()
            if hidden is not None:
                y.add_(hidden @ self.filter["out"][:, part].bfloat16())
            layers.append(restore(y, side, layer, cos, sin))
        return layers


def features(q, weights):
    h = q.bfloat16() @ weights["in"].bfloat16()
    return torch.nn.functional.silu(h.float() + weights["bias"].float()).bfloat16()


def restore(y, side, layer, cos, sin):
    sink, mu, rms = side
    data = []
    for j, u in enumerate(y.reshape(-1, 2, 8, 128).unbind(1)):
        i = 2 * layer + j
        x = u * rms[i, :, None].float() + mu[i].float()
        if j == 0:
            x = rope(x, cos[1:], sin[1:])
        data.append(torch.cat((sink[i, :, None], x.transpose(0, 1).bfloat16()), 1)[None])
    return tuple(data)
