"""Two-block K-conditioned innovation codec. Bundle tcoder.py at packaging time."""
import os
import torch

RK, RV = 1024, 512
GROUP = 8
COLS = 2 * (RK + RV)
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


def unpack_matrix(obj):
    data, step = obj
    q = torch.stack((data & 15, data >> 4), dim=-1).flatten(-2)
    return ((q.float() - 7) * step.float()).flatten(1)


def features(kv, b, kind, rot, start=1):
    n = kv[0][0].shape[2]
    out = torch.empty(n-start, 18, 8, 128, device=kv[0][0].device)
    for layer in range(18):
        x = kv[b*18+layer][kind][0, :, start:].transpose(0, 1).float()
        if not kind:
            x = rope(x, rot[0][start:], rot[1][start:], inverse=True)
        out[:, layer] = x
    return out.flatten(1)


def basis(packed):
    q, scale = packed
    return (q.float() * scale.float()).flatten(1)


def groups(n):
    # Columns are contiguous on the wire, and share a histogram in bands of 8.
    return torch.arange(COLS//GROUP, device="cuda", dtype=torch.int32).repeat_interleave(n*GROUP)


def bits(sample, step):
    # Proxy used only to set the step. The harness measures the full rANS object.
    g = COLS // GROUP
    z = (sample / step).round().clamp_(-63, 63).int().reshape(g, -1)
    i = z + 63 + torch.arange(g, device=z.device, dtype=torch.int32)[:, None] * 128
    cnt = torch.bincount(i.flatten().long(), minlength=g*128).reshape(g, 128).float()
    p = cnt / z.shape[1]
    return float(-(p * p.clamp_min(1e-12).log2()).sum()) * GROUP


class KVCompressor:
    def __init__(self, model, tokenizer):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets.pt")
        raw = torch.load(path, weights_only=True, map_location="cuda")
        self.blocks = []
        for b in raw:
            self.blocks.append((b["mk"], b["sk"], basis(b["k"]), b["mv"], b["sv"],
                                basis(b["v"]), unpack_matrix(b["pred"]) if "pred" in b else None))

    def analyze(self, kv):
        n = kv[0][0].shape[2]
        rot = rope_cos_sin(n, 128, kv[0][0].device)
        codes = []
        for b, (mk, sk, uk, mv, sv, uv, pred) in enumerate(self.blocks):
            k = features(kv, b, 0, rot).sub_(mk).div_(sk)
            ck = k @ uk.T
            del k
            v = features(kv, b, 1, rot).sub_(mv).div_(sv)
            cv = v @ uv.T
            del v
            # Compute the effect of the *received* K coordinates in V space.
            cross = pred @ uv.T if pred is not None else None
            codes.append((ck, cv, cross))
        return codes

    def quantized(self, codes, n):
        rough = torch.cat([a for k,v,b in codes for a in (k, v-k@b if b is not None else v)], 1)
        sample = rough[::max(1, (n-1)//1536)].T.contiguous()
        del rough
        # Include headroom for the exact sink, tables and stream states.
        budget = 8 * (689 - 171000/n)
        lo, hi = .05, 32.
        for _ in range(10):
            mid = (lo * hi)**.5
            if bits(sample, mid) > budget:
                lo = mid
            else:
                hi = mid
        q = []
        for k, v, cross in codes:
            qk = (k/hi).round()
            if cross is not None:
                v = v - (qk*hi) @ cross
            q.extend((qk, (v/hi).round()))
        return torch.cat(q, 1).T.contiguous().to(torch.int32), hi

    @torch.no_grad()
    def compress(self, kv, queries, info):
        n = kv[0][0].shape[2]
        sink = torch.stack([t[0, :, 0] for pair in kv for t in pair]).cpu()
        q, step = self.quantized(self.analyze(kv), n)
        if int(q.abs().max()) >= 32768:
            raise ValueError("symbol outside int16 range")
        stream = encode(q.flatten(), groups(n-1), COLS//GROUP, streams=32768 if n >= 10000 else 16384)
        return n, step, sink, {k: v.cpu() if torch.is_tensor(v) else v for k,v in stream.items()}

    def symbols(self, archive):
        n, _, _, stream = archive
        rans = {k: v.cuda() if torch.is_tensor(v) else v for k,v in stream.items()}
        return decode(rans, groups(n-1)).view(COLS, n-1)

    @torch.no_grad()
    def decompress(self, archive):
        n, step, sink, _ = archive
        coeff = self.symbols(archive).T.float() * step
        sink = sink.cuda()
        cos, sin = rope_cos_sin(n, 128, coeff.device)
        out = [[None, None] for _ in range(36)]
        for b, (mk, sk, uk, mv, sv, uv, pred) in enumerate(self.blocks):
            i = b * (RK + RV)
            k = coeff[:, i:i+RK]
            v = coeff[:, i+RK:i+RK+RV]
            for j, (code, u, mu, std) in enumerate(((k, uk, mk, sk), (v, uv, mv, sv))):
                y = code @ u
                if j and pred is not None:
                    y.addmm_(k, pred)
                y.mul_(std).add_(mu)
                src = y.view(n-1, 18, 8, 128)
                for l in range(18):
                    layer = b * 18 + l
                    t = torch.empty(1, 8, n, 128, dtype=torch.bfloat16, device=y.device)
                    t[0, :, 0] = sink[2*layer+j]
                    x = src[:, l]
                    if not j:
                        x = rope(x, cos[1:], sin[1:])
                    t[0, :, 1:] = x.transpose(0, 1)
                    out[layer][j] = t
                del src, y, x
        return [tuple(pair) for pair in out]
