import math
import os
import zlib

import torch
import torch.nn.functional as F
from transformers import DynamicCache

# TIERS: "frac:bits,frac:bits,..." from most to least important; tokens past the last tier are evicted.
# Fractions are of all (head, token) slots of a layer; the window and sink tokens always go to the first tier.
# A tier is "frac:bits" or "frac:kbits/vbits".
TIERS = [(float(f), tuple(int(x) for x in (b.split("/") * 2)[:2]))
         for f, b in (t.split(":") for t in os.environ.get("KVH_TIERS", "0.05:8,0.15:4").split(","))]
SCOPE = os.environ.get("KVH_SCOPE", "layer")  # head: same count per head; layer: heads share a layer budget; global: one budget
ROTATE = os.environ.get("KVH_ROTATE", "1") == "1"
CENTER = os.environ.get("KVH_CENTER", "1") == "1"  # subtract the per-head mean K/V before rotation
LLOYD = os.environ.get("KVH_LLOYD", "1") == "1"  # Gaussian Lloyd-Max levels for <= 4 bits

# Lloyd-Max reconstruction levels for N(0, 1), positive half; the code is symmetric.
LM_LEVELS = {
    1: [0.7979],
    2: [0.4528, 1.5104],
    3: [0.2451, 0.7560, 1.3440, 2.1520],
    4: [0.1284, 0.3881, 0.6568, 0.9424, 1.2562, 1.6181, 2.0690, 2.7326],
}
SINK = 4
POOL = int(os.environ.get("KVH_POOL", "7"))
FWD = int(os.environ.get("KVH_FWD", "0"))  # tokens after a high-score token inherit its score (copy spans)
AGG = os.environ.get("KVH_AGG", "mean")  # how queries and grouped heads are combined: mean or max
LOOK = int(os.environ.get("KVH_LOOK", "64"))  # greedy tokens generated in compress() to score with real decode queries
RMS8 = os.environ.get("KVH_RMS8", "0") == "1"  # store the row RMS as an 8-bit log2 code instead of fp16
ZIP = os.environ.get("KVH_ZIP", "1") == "1"  # Huffman-code the packed symbols with zlib
LOOKMIX = os.environ.get("KVH_LOOKMIX", "max")  # how window and lookahead scores combine: max or sum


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


def lm_table(b, device):
    pos = torch.tensor(LM_LEVELS[b], device=device)
    levels = torch.cat([-pos.flip(0), pos])
    return levels, (levels[1:] + levels[:-1]) / 2


def pack_dense(q, per):
    # Put `per` symbols of 8/per bits into each byte (per in 1, 2, 4, 8).
    w = 8 // per
    q = q.reshape(-1)
    pad = (-q.numel()) % per
    if pad:
        q = torch.cat([q, q.new_zeros(pad)])
    q = q.view(-1, per).to(torch.int32)
    shifts = torch.arange(per, device=q.device, dtype=torch.int32) * w
    return (q << shifts).sum(1).to(torch.uint8)


def unpack_dense(p, per, numel):
    w = 8 // per
    shifts = torch.arange(per, device=p.device, dtype=torch.int32) * w
    return ((p.to(torch.int32)[:, None] >> shifts) & ((1 << w) - 1)).reshape(-1)[:numel].to(torch.uint8)


def zip_bytes(t):
    # Kept as a uint8 tensor: torch.save (pickle protocol 2) stores a bytes object as a latin-1 string, which
    # UTF-8 expands to two bytes for every value above 127.
    c = zlib.compressobj(9, zlib.DEFLATED, -15, 9, zlib.Z_HUFFMAN_ONLY)
    return torch.frombuffer(bytearray(c.compress(t.cpu().numpy().tobytes()) + c.flush()), dtype=torch.uint8)


def unzip_bytes(t, device):
    raw = zlib.decompress(t.cpu().numpy().tobytes(), -15)
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(device)


def encode_codes(q, b):
    if not ZIP:
        return pack_bits(q, b)
    if b in (1, 2, 4, 8):
        return zip_bytes(pack_dense(q, 8 // b))
    # b = 3: sign plane (incompressible) + 2-bit magnitude symbols, 4 per byte
    half = 1 << (b - 1)
    sign = q >= half
    mag = torch.where(sign, q - half, half - 1 - q).to(torch.uint8)
    return (pack_bits(sign.to(torch.uint8), 1), zip_bytes(pack_dense(mag, 8 // (b - 1))))


def decode_codes(p, b, numel, device):
    if not ZIP:
        return unpack_bits(p, b, numel)
    if b in (1, 2, 4, 8):
        return unpack_dense(unzip_bytes(p, device), 8 // b, numel)
    half = 1 << (b - 1)
    sign = unpack_bits(p[0], 1, numel).bool()
    mag = unpack_dense(unzip_bytes(p[1], device), 8 // (b - 1), numel)
    return torch.where(sign, mag + half, half - 1 - mag).to(torch.uint8)


def quant_rows(x, b):
    # Per-row quantization of x [m, 128] float32: Lloyd-Max levels scaled by the row RMS, or uniform min/max.
    if LLOYD and b in LM_LEVELS:
        rms = x.pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-6)
        if RMS8:
            # log2 rms in steps of 1/16 octave from 2^-10 to 2^6
            code = ((rms.log2() + 10) * 16).round().clamp(0, 255).to(torch.uint8)
            rms_f = torch.exp2(code.float() / 16 - 10)
            stored = code
        else:
            stored = rms.half()
            rms_f = stored.float()
        levels, cuts = lm_table(b, x.device)
        q = torch.bucketize(x / rms_f, cuts).to(torch.uint8)
        return dict(q=encode_codes(q, b), rms=stored)
    lo = x.amin(1, keepdim=True)
    scale = (x.amax(1, keepdim=True) - lo).clamp_min(1e-6) / (2 ** b - 1)
    q = ((x - lo) / scale).round().clamp(0, 2 ** b - 1).to(torch.uint8)
    return dict(q=encode_codes(q, b), lo=lo.half(), sc=scale.half())


def dequant_rows(d, b, m, device):
    q = decode_codes(d["q"], b, m * 128, device).view(m, 128)
    if "rms" in d:
        levels, _ = lm_table(b, q.device)
        r = d["rms"]
        r = torch.exp2(r.float() / 16 - 10) if r.dtype == torch.uint8 else r.float()
        return levels[q.long()] * r
    return q.float() * d["sc"].float() + d["lo"].float()


class KVCompressor:
    query_window = int(os.environ.get("KVH_W", "64"))

    def __init__(self, model, tokenizer):
        self.H = hadamard(128).cuda()
        self.model = model
        self.stop = {tokenizer.convert_tokens_to_ids("<|im_end|>"), tokenizer.eos_token_id} if tokenizer else set()

    @torch.no_grad()
    def lookahead(self, kv, info):
        # Greedy-decode with the full cache and return the post-RoPE queries of every generated step, per layer.
        n = kv[0][0].shape[2]
        ids = info["input_ids"].to(kv[0][0].device)
        cache = DynamicCache()
        for i, (k, v) in enumerate(kv):
            cache.update(k[:, :, : n - 1], v[:, :, : n - 1], i)
        got = [[] for _ in kv]
        hooks = []

        def grab(mod, args, kwargs):
            h = kwargs["hidden_states"]
            cos, sin = kwargs["position_embeddings"]
            q = mod.q_norm(mod.q_proj(h).view(*h.shape[:-1], -1, 128)).transpose(1, 2)
            cos, sin = cos[:, None], sin[:, None]
            q = q * cos + torch.cat([-q[..., 64:], q[..., :64]], -1) * sin
            got[mod.layer_idx].append(q[0, :, -1].float())

        for layer in self.model.model.layers:
            hooks.append(layer.self_attn.register_forward_pre_hook(grab, with_kwargs=True))
        try:
            tok = ids[:, n - 1:n]
            for step in range(LOOK):
                pos = torch.tensor([[n - 1 + step]], device=tok.device)
                logits = self.model(input_ids=tok, position_ids=pos, past_key_values=cache, use_cache=True).logits
                t = int(logits[0, -1].argmax())
                if t in self.stop:
                    break
                tok = torch.tensor([[t]], device=tok.device)
        finally:
            for h in hooks:
                h.remove()
        del cache
        return [torch.stack(g, 1) for g in got]  # each [32, steps, 128]

    def look_scores(self, k, q, n):
        # Mean attention of the generated queries over the prompt keys (no causal mask needed: all are earlier).
        H = k.shape[0]
        p = (torch.einsum("hgtd,hnd->hgtn", q.view(H, -1, q.shape[1], 128), k) / math.sqrt(128)).softmax(-1)
        return p.mean((1, 2)) if AGG == "mean" else p.amax((1, 2))

    def scores(self, k, q, n, qg=None):
        H, W = k.shape[0], q.shape[1]
        logit = torch.einsum("hgwd,hnd->hgwn", q.view(H, -1, W, 128), k) / math.sqrt(128)
        pos = torch.arange(n, device=k.device)
        logit.masked_fill_(pos[None, :] > (n - W + torch.arange(W, device=k.device))[:, None], float("-inf"))
        p = logit.softmax(-1)
        s = p.mean((1, 2)) if AGG == "mean" else p.amax((1, 2))
        if qg is not None:
            sg = self.look_scores(k, qg, n)
            s = torch.maximum(s, sg) if LOOKMIX == "max" else s + sg
        s = F.max_pool1d(s[:, None], POOL, 1, POOL // 2)[:, 0]
        if FWD:
            s = torch.maximum(s, F.max_pool1d(F.pad(s[:, None], (FWD, 0), value=0.0), FWD + 1, 1)[:, 0])
        s[:, :SINK] = float("inf")
        s[:, n - W:] = float("inf")
        return s

    @torch.no_grad()
    def compress(self, kv, queries, info):
        n = kv[0][0].shape[2]
        Hn = kv[0][0].shape[1]
        look = self.lookahead(kv, info) if LOOK > 0 and self.model is not None else [None] * len(kv)
        S = torch.stack([self.scores(k[0].float(), q[0].float(), n, g) for (k, _), q, g in zip(kv, queries, look)])  # [layers, heads, n]
        del look
        # Rank every slot inside its scope (one head, one layer, or the whole model); tier j holds ranks in
        # [edge[j], edge[j+1]).
        unit = {"head": S.shape[2], "layer": Hn * S.shape[2], "global": S.numel()}[SCOPE]
        flat = S.reshape(-1, unit)
        order = flat.argsort(1, descending=True)
        ranks = torch.empty_like(order)
        ranks.scatter_(1, order, torch.arange(unit, device=S.device).expand_as(order))
        ranks = ranks.view_as(S)
        forced = (SINK + self.query_window) * unit // n
        edges, acc = [0], 0.0
        for f, _ in TIERS:
            acc += f
            edges.append(min(unit, max(forced if len(edges) == 1 else edges[-1], round(acc * unit))))
        del S, flat, order
        layers = []
        for (k, v), rank in zip(kv, ranks):
            k, v = k[0].float(), v[0].float()
            mk = k.mean(1, keepdim=True) if CENTER else torch.zeros_like(k[:, :1])
            mv = v.mean(1, keepdim=True) if CENTER else torch.zeros_like(v[:, :1])
            k = k - mk
            v = v - mv
            if ROTATE:
                k = k @ self.H
                v = v @ self.H
            tiers = [dict(mk=mk.half(), mv=mv.half())]
            for j, (_, b) in enumerate(TIERS):
                sel = (rank >= edges[j]) & (rank < edges[j + 1])
                cnt = sel.sum(1).to(torch.int32)
                hh, tt = sel.nonzero(as_tuple=True)
                tiers.append(dict(cnt=cnt, k=quant_rows(k[hh, tt], b[0]), v=quant_rows(v[hh, tt], b[1])))
            layers.append(tiers)
        return dict(layers=layers)

    @torch.no_grad()
    def decompress(self, c):
        out = []
        for tiers in c["layers"]:
            means, tiers = tiers[0], tiers[1:]
            ks, vs, cnts = [], [], []
            for (_, b), d in zip(TIERS, tiers):
                m = int(d["cnt"].sum())
                cnts.append(d["cnt"].long())
                ks.append(dequant_rows(d["k"], b[0], m, d["cnt"].device))
                vs.append(dequant_rows(d["v"], b[1], m, d["cnt"].device))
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
            K = K + means["mk"].float()
            V = V + means["mv"].float()
            mask = torch.arange(L, device=cnt.device)[None, :] < per_head[:, None]
            out.append((K[None].bfloat16(), V[None].bfloat16(), mask[None]))
        return out
