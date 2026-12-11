import math
import os

import torch
import torch.nn.functional as F

# Fraction of prompt tokens kept per head, bits per kept value, sink tokens always kept.
KEEP = float(os.environ.get("KVH_KEEP", "0.2"))
BITS = int(os.environ.get("KVH_BITS", "4"))
SINK = 4
GROUP = 128
POOL = 7


def pack_bits(q, b):
    # q: uint8 values < 2**b, any shape -> uint8 [b, ceil(numel/8)] bit planes
    q = q.reshape(-1)
    pad = (-q.numel()) % 8
    if pad:
        q = torch.cat([q, q.new_zeros(pad)])
    w = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.uint8, device=q.device)
    planes = [(((q >> j) & 1).view(-1, 8) * w).sum(1, dtype=torch.uint8) for j in range(b)]
    return torch.stack(planes)


def unpack_bits(p, b, numel):
    w = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.uint8, device=p.device)
    q = torch.zeros(p.shape[1] * 8, dtype=torch.uint8, device=p.device)
    for j in range(b):
        q |= (((p[j][:, None] & w) > 0).to(torch.uint8) << j).view(-1)
    return q[:numel]


def quant(x, b, dim):
    # Asymmetric uniform quantization with min/scale per slice along `dim`.
    lo = x.amin(dim, keepdim=True)
    hi = x.amax(dim, keepdim=True)
    scale = (hi - lo).clamp_min(1e-6) / (2 ** b - 1)
    q = ((x - lo) / scale).round().clamp(0, 2 ** b - 1).to(torch.uint8)
    return q, lo.half(), scale.half()


def dequant(q, lo, scale):
    return q.float() * scale.float() + lo.float()


class KVCompressor:
    query_window = 64

    def __init__(self, model, tokenizer):
        pass

    @torch.no_grad()
    def compress(self, kv, queries, info):
        n = kv[0][0].shape[2]
        keep = min(n, max(SINK + self.query_window, math.ceil(KEEP * n)))
        layers = []
        for (k, v), q in zip(kv, queries):
            k, v, q = k[0].float(), v[0].float(), q[0].float()
            H, W = k.shape[0], q.shape[1]
            qg = q.view(H, -1, W, 128)
            logit = torch.einsum("hgwd,hnd->hgwn", qg, k) / math.sqrt(128)
            # window query w sits at position n - W + w and must not see later tokens
            pos = torch.arange(n, device=k.device)
            future = pos[None, :] > (n - W + torch.arange(W, device=k.device))[:, None]
            logit.masked_fill_(future, float("-inf"))
            s = logit.softmax(-1).mean((1, 2))
            s = F.max_pool1d(s[:, None], POOL, 1, POOL // 2)[:, 0]
            s[:, :SINK] = float("inf")
            s[:, n - W:] = float("inf")
            idx = s.topk(keep, -1).indices.sort(-1).values
            ks = k.gather(1, idx[..., None].expand(-1, -1, 128))
            vs = v.gather(1, idx[..., None].expand(-1, -1, 128))
            # keys: per-channel over groups of GROUP tokens; values: per token
            pad = (-keep) % GROUP
            kp = torch.cat([ks, ks[:, -1:].expand(-1, pad, -1)], 1) if pad else ks
            kp = kp.view(H, -1, GROUP, 128)
            kq, klo, ksc = quant(kp, BITS, 2)
            vq, vlo, vsc = quant(vs, BITS, 2)
            layers.append(dict(kq=pack_bits(kq, BITS), klo=klo, ksc=ksc,
                               vq=pack_bits(vq, BITS), vlo=vlo, vsc=vsc))
        return dict(n=n, keep=keep, layers=layers)

    @torch.no_grad()
    def decompress(self, c):
        n, keep = c["n"], c["keep"]
        out = []
        for d in c["layers"]:
            H = d["klo"].shape[0]
            groups = d["klo"].shape[1]
            kq = unpack_bits(d["kq"], BITS, H * groups * GROUP * 128).view(H, groups, GROUP, 128)
            k = dequant(kq, d["klo"], d["ksc"]).view(H, -1, 128)[:, :keep]
            vq = unpack_bits(d["vq"], BITS, H * keep * 128).view(H, keep, 128)
            v = dequant(vq, d["vlo"], d["vsc"])
            out.append((k[None].bfloat16(), v[None].bfloat16()))
        return out
