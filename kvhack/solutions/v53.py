"""Separate lexical means and contextual detail with a self-inverse orthogonal transform."""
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


def split_tokens(ids, adaptive):
    # Store group numbers, never a vocabulary or the model's embeddings.
    seq = ids[0].tolist()
    groups, first, index, count = {}, [], [], {}
    pairs = list(zip(seq, seq[1:]))
    for i, (prev, t) in enumerate(pairs):
        code = groups.setdefault(t, len(first))
        if code == len(first):
            first.append(i)
        index.append(code)
        count[prev, t] = count.get((prev,t), 0) + 1
    flags = [min(count[p], 16) for p in pairs] if adaptive else [1]*len(pairs)
    return (torch.tensor(index, dtype=torch.int16, device=ids.device),
            torch.tensor(first, dtype=torch.int16, device=ids.device),
            torch.tensor(flags, dtype=torch.uint8, device=ids.device))


def geometry(header):
    group, first, freq = header
    group, first = group.long(), first.long()
    size = torch.bincount(group, minlength=len(first)).float()
    root = size.sqrt()
    detail = torch.ones_like(group, dtype=torch.int32)
    detail[first] = 0
    # Frequent transitions get a larger step. DC rows use a fixed neutral rate.
    scales = freq.float() ** .23
    scales[first[size > 1]] = 1.0
    return group, first, root[:, None], detail, scales[:, None]


def reflect(x, geo):
    # H = I - 2uu^T/(u^Tu), u=e_0-1/sqrt(m). Hx[0]=sum(x)/sqrt(m).
    # All singletons are exactly unchanged. H is its own inverse.
    group, first, root, _, _ = geo
    sums = x.new_zeros((len(first), x.shape[1]))
    sums.index_add_(0, group, x)
    means = sums / root
    adjustment = (x[first] - means) / (root-1).clamp_min(.1)
    y = x + adjustment[group]
    y[first] = means
    return y


def ids_for(detail):
    bands = torch.arange(COLS, device=detail.device, dtype=torch.int32) // GROUP
    return (bands[:, None]*2 + detail[None, :]).flatten()


def bits(sample, table, step):
    g = COLS // GROUP * 2
    z = (sample / step).round().clamp_(-63, 63).int().flatten()
    idx = z + 63 + table * 128
    cnt = torch.bincount(idx.long(), minlength=g*128).reshape(g, 128).float()
    p = cnt / cnt.sum(1, keepdim=True).clamp_min(1)
    return float(-(cnt * p.clamp_min(1e-12).log2()).sum()) / sample.size(1)


class KVCompressor:
    def __init__(self, model, tokenizer):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets.pt")
        raw = torch.load(path, weights_only=True, map_location="cuda")
        self.blocks = []
        self.adaptive = True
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

    def prepare(self, kv, header, verify=False):
        geo = geometry(header)
        codes = []
        for k, v, cross in self.analyze(kv):
            if cross is None:
                raise ValueError("conditional assets required")
            kk = reflect(k, geo)
            vv = reflect(v, geo)
            if verify:
                for x, z in ((k,kk), (v,vv)):
                    err = (reflect(z, geo)-x).square().sum() / x.square().sum()
                    assert err < 1e-9, float(err)
            codes.append((kk/geo[4], vv/geo[4], cross))
        return codes, geo[3]

    def quantized(self, codes, detail, n, forced=None):
        if forced is None:
            stride = max(1, (n-1)//2048)
            proxy = torch.cat([a for k,v,b in codes for a in
                               (k[::stride], v[::stride]-k[::stride]@b)], 1).T.contiguous()
            table = ids_for(detail[::stride])
            lo, hi = .05, 64.
            budget = 8*(681 - 188000/n)
            for _ in range(10):
                mid = (lo*hi)**.5
                if bits(proxy, table, mid) > budget:
                    lo = mid
                else:
                    hi = mid
        else:
            hi = forced
        q = []
        for k, v, cross in codes:
            qk = (k/hi).round()
            q.extend((qk, ((v-(qk*hi)@cross)/hi).round()))
        return torch.cat(q, 1).T.contiguous().int(), hi

    @torch.no_grad()
    def compress(self, kv, queries, info):
        n = kv[0][0].shape[2]
        header = split_tokens(info["input_ids"], self.adaptive)
        sink = torch.stack([t[0, :, 0] for pair in kv for t in pair]).cpu()
        codes, detail = self.prepare(kv, header)
        table = ids_for(detail)
        forced = None
        for _ in range(3):
            q, step = self.quantized(codes, detail, n, forced)
            if int(q.abs().max()) >= 32768:
                raise ValueError("symbol outside int16 range")
            stream = encode(q.flatten(), table, COLS//GROUP*2, streams=32768 if n >= 10000 else 16384)
            used = sum(t.numel()*t.element_size() for t in stream.values() if torch.is_tensor(t))
            used += sum(t.numel()*t.element_size() for t in (*header,sink))
            if used < 721*n:
                break
            forced = step * max(1.04, (used/(704*n))**1.5)
        return (n, step, sink, tuple(t.cpu() for t in header),
                {k:v.cpu() if torch.is_tensor(v) else v for k,v in stream.items()})

    def symbols(self, archive, geo):
        n, _, _, _, stream = archive
        rans = {k: v.cuda() if torch.is_tensor(v) else v for k,v in stream.items()}
        return decode(rans, ids_for(geo[3])).view(COLS, n-1)

    @torch.no_grad()
    def decompress(self, archive):
        n, step, sink, header, _ = archive
        geo = geometry(tuple(t.cuda() for t in header))
        coeff = reflect(self.symbols(archive, geo).T.float() * step * geo[4], geo)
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
