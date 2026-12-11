import math
import os

import torch
import torch.nn.functional as F

# TIERS: "frac:bits,frac:bits,..." from most to least important; tokens past the last tier are evicted.
# Fractions are of all (head, token) slots of a layer; the window and sink tokens always go to the first tier.
TIERS = [(float(f), int(b)) for f, b in (t.split(":") for t in os.environ.get("KVH_TIERS", "0.05:8,0.15:4").split(","))]
SCOPE = os.environ.get("KVH_SCOPE", "layer")  # "head": same count per head, "layer": heads share a layer budget
ROTATE = os.environ.get("KVH_ROTATE", "1") == "1"
SINK = 4
POOL = 7


def hadamard(n):
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / math.sqrt(n)


def pack_bits(q, b):
    # q: uint8 values < 2**b -> uint8 [b, ceil(numel/8)] bit planes
    q = q.reshape(-1)
    pad = (-q.numel()) % 8
    if pad:
        q = torch.cat([q, q.new_zeros(pad)])
    w = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.uint8, device=q.device)
    return torch.stack([(((q >> j) & 1).view(-1, 8) * w).sum(1, dtype=torch.uint8) for j in range(b)])


def unpack_bits(p, b, numel):
    w = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.uint8, device=p.device)
    q = torch.zeros(p.shape[1] * 8, dtype=torch.uint8, device=p.device)
    for j in range(b):
        q |= (((p[j][:, None] & w) > 0).to(torch.uint8) << j).view(-1)
    return q[:numel]


def quant_rows(x, b):
    # Per-row asymmetric uniform quantization; x [m, d] float32.
    lo = x.amin(1, keepdim=True)
    scale = (x.amax(1, keepdim=True) - lo).clamp_min(1e-6) / (2 ** b - 1)
    q = ((x - lo) / scale).round().clamp(0, 2 ** b - 1).to(torch.uint8)
    return dict(q=pack_bits(q, b), lo=lo.half(), sc=scale.half())


def dequant_rows(d, b, m):
    q = unpack_bits(d["q"], b, m * 128).view(m, 128)
    return q.float() * d["sc"].float() + d["lo"].float()


class KVCompressor:
    query_window = 64

    def __init__(self, model, tokenizer):
        self.H = hadamard(128).cuda()

    def scores(self, k, q, n):
        H, W = k.shape[0], q.shape[1]
        logit = torch.einsum("hgwd,hnd->hgwn", q.view(H, -1, W, 128), k) / math.sqrt(128)
        pos = torch.arange(n, device=k.device)
        logit.masked_fill_(pos[None, :] > (n - W + torch.arange(W, device=k.device))[:, None], float("-inf"))
        s = logit.softmax(-1).mean((1, 2))
        s = F.max_pool1d(s[:, None], POOL, 1, POOL // 2)[:, 0]
        s[:, :SINK] = float("inf")
        s[:, n - W:] = float("inf")
        return s

    @torch.no_grad()
    def compress(self, kv, queries, info):
        n = kv[0][0].shape[2]
        layers = []
        for (k, v), q in zip(kv, queries):
            k, v, q = k[0].float(), v[0].float(), q[0].float()
            Hn = k.shape[0]
            s = self.scores(k, q, n)
            # rank of each slot; tier j holds ranks in [edge[j], edge[j+1])
            if SCOPE == "head":
                order = s.argsort(1, descending=True)
                rank = torch.empty_like(order)
                rank.scatter_(1, order, torch.arange(n, device=k.device).expand(Hn, n))
                total = n
            else:
                flat = s.reshape(-1).argsort(descending=True)
                rank = torch.empty_like(flat)
                rank[flat] = torch.arange(Hn * n, device=k.device)
                rank = rank.view(Hn, n)
                total = Hn * n
            forced = (SINK + self.query_window) * (Hn if SCOPE == "layer" else 1)
            edges, acc = [0], 0.0
            for f, _ in TIERS:
                acc += f
                edges.append(min(total, max(forced if len(edges) == 1 else edges[-1], round(acc * total))))
            if ROTATE:
                k = k @ self.H
                v = v @ self.H
            tiers = []
            for j, (_, b) in enumerate(TIERS):
                sel = (rank >= edges[j]) & (rank < edges[j + 1])
                cnt = sel.sum(1).to(torch.int32)
                hh, tt = sel.nonzero(as_tuple=True)
                tiers.append(dict(cnt=cnt, k=quant_rows(k[hh, tt], b), v=quant_rows(v[hh, tt], b)))
            layers.append(tiers)
        return dict(layers=layers)

    @torch.no_grad()
    def decompress(self, c):
        out = []
        for tiers in c["layers"]:
            ks, vs, cnts = [], [], []
            for (_, b), d in zip(TIERS, tiers):
                m = int(d["cnt"].sum())
                cnts.append(d["cnt"].long())
                ks.append(dequant_rows(d["k"], b, m))
                vs.append(dequant_rows(d["v"], b, m))
            cnt = torch.stack(cnts)  # [tiers, heads]
            Hn = cnt.shape[1]
            per_head = cnt.sum(0)
            L = int(per_head.max())
            K = torch.zeros(Hn, L, 128, device=cnt.device)
            V = torch.zeros(Hn, L, 128, device=cnt.device)
            fill = torch.zeros(Hn, dtype=torch.long, device=cnt.device)
            for j in range(len(TIERS)):
                c_j = cnt[j]
                head = torch.repeat_interleave(torch.arange(Hn, device=cnt.device), c_j)
                start = torch.cumsum(c_j, 0) - c_j
                slot = fill[head] + torch.arange(head.numel(), device=cnt.device) - start[head]
                K[head, slot] = ks[j]
                V[head, slot] = vs[j]
                fill += c_j
            if ROTATE:
                K = K @ self.H.T
                V = V @ self.H.T
            mask = torch.arange(L, device=cnt.device)[None, :] < per_head[:, None]
            out.append((K[None].bfloat16(), V[None].bfloat16(), mask[None]))
        return out
