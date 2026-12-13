"""p1_pca: the key-heavy all-position cross-layer PCA codec of #164/#169 (arm `pcak983`), unchanged in method, with an
int8 basis so that the two files a submission may carry stay under the judge's 100 MiB assets limit.

Layers are split into blocks (2 x 18). Per block, separately for K and V, a token's vectors over the block's
layers x heads x dim (18 x 8 x 128 = 18,432) are concatenated; K is de-RoPEd first and re-RoPEd on decompress. Each
(layer, head) slice is standardised by a fixed shift / rms, centred by the fitted mean and projected onto the top-r
principal components fitted offline on public text (tools/p1_fit.py). Coefficients are rounded at one uniform step f
(in units of the per-(layer, head) rms) and entropy-coded with the repo's rANS coder, one adaptive table per
component; a component whose range exceeds 127 steps is split into a high part and a 6-bit low part. Token 0 (the
attention sink) is stored exactly in bf16. No token is dropped and no mask is used.

The basis is stored as int8 with one fp32 scale per column (the same storage tools/pack_v10.py uses for the frontier):
the projection and the reconstruction share the quantised basis, so quantising it perturbs the subspace, not the
encoder/decoder agreement.

Env: KVH_PCA_ASSETS (assets .pt from tools/p1_fit.py), KVH_PCA_RK / KVH_PCA_RV (ranks per block, K / V),
KVH_PCA_F (step), KVH_PCA_FK / KVH_PCA_FV (per-kind step overrides), KVH_PCA_LOG (per-item jsonl diagnostics).
"""
import json
import math
import os

import torch

_PREC = 12
_M = 1 << _PREC
_LOW = 1 << 15  # with 16-bit words the state stays in [_LOW, _LOW << 16), which fits a signed 32-bit int
_THRESH = (_LOW >> _PREC) << 16  # x >= freq * _THRESH emits one word; the decoder pulls exactly when the shifted state < _LOW


def _normalise(counts):
    """[G, K] counts -> [G, K] int32 rows summing to _M, >= 1 wherever a symbol was seen."""
    g, k = counts.shape
    total = counts.sum(1, keepdim=True)
    f = counts * _M // total.clamp(min=1)
    f = torch.where(counts > 0, f.clamp(min=1), torch.zeros_like(f))
    rows = torch.arange(g, device=counts.device)
    f[rows, f.argmax(1)] += (_M - f.sum(1)).clamp(min=0)
    for _ in range(k):
        over = f.sum(1) > _M
        if not bool(over.any()):
            break
        f[rows, f.argmax(1)] -= over.to(f.dtype)
    if not bool((f.sum(1) == _M).all()):
        raise ValueError("frequency normalisation failed")
    return f.to(torch.int32)


def _geometry(alpha, used):
    """Per-group alphabet size, flat table offset and flat slot-table offset (all int32 [G])."""
    size = torch.where(used, 2 * alpha.long() + 2, torch.zeros_like(alpha.long()))
    off = size.cumsum(0) - size
    rank = used.long().cumsum(0) - 1
    soff = torch.where(used, rank * _M, torch.zeros_like(rank))
    return size.to(torch.int32), off.to(torch.int32), soff.to(torch.int32)


def _symbols(v, g, alpha):
    a = alpha[g]
    return torch.clamp(v, -a, a) + a, (v < -a) | (v > a), a


def rans_encode(sym, grp, ngroups, streams=0):
    n = sym.numel()
    if grp.numel() != n:
        raise ValueError("grp must have one id per symbol")
    dev = sym.device
    grp = grp.to(dev)
    s = int(streams)
    if s <= 0:
        s = 1 << int(round(math.log2(max(1, n // 3000)))) if n else 256
        s = min(max(s, 256), 131072)
    if s < 1:
        raise ValueError("streams must be positive")
    steps = (n + s - 1) // s
    vbuf = torch.zeros(s, dtype=torch.int32, device=dev)
    gbuf = torch.zeros(s, dtype=torch.int32, device=dev)
    # The two statistics passes need no stream structure, so they run in large chunks, not one step at a time.
    big = 1 << 23
    alpha = torch.zeros(ngroups, dtype=torch.int32, device=dev)
    for lo in range(0, n, big):
        alpha.scatter_reduce_(0, grp[lo:lo + big].long(), sym[lo:lo + big].to(torch.int32).abs(), reduce="amax")
    alpha8 = alpha.clamp(max=127).to(torch.uint8)
    alpha32 = alpha8.to(torch.int32)

    counts = torch.zeros((ngroups, 256), dtype=torch.int64, device=dev)
    for lo in range(0, n, big):
        g = grp[lo:lo + big].to(torch.int32)
        sy, out, a = _symbols(sym[lo:lo + big].to(torch.int32), g, alpha32)
        sy = torch.where(out, 2 * a + 1, sy)
        counts += torch.bincount((g * 256 + sy).long(), minlength=ngroups * 256).view(ngroups, 256)
    used = counts.sum(1) > 0
    size, off, _ = _geometry(alpha8, used)
    total = int(size.sum())
    freq_full = _normalise(counts)
    tab = torch.empty(total, dtype=torch.int16, device=dev)
    u = used.nonzero().flatten()
    for t in u.tolist():
        nt = int(size[t])
        tab[off[t]:off[t] + nt] = freq_full[t, :nt].to(torch.int16)
    tab32 = tab.to(torch.int32)
    pref = tab32.cumsum(0) - tab32
    rep = torch.repeat_interleave(off[u], size[u].long())
    cum = pref - pref[rep]
    pg = int(u[0]) if u.numel() else 0
    pad_sym = int(freq_full[pg].argmax()) if u.numel() else 0

    x = torch.full((s,), _LOW, dtype=torch.int64, device=dev)
    gbuf.fill_(pg)
    rows = min(steps, max(1, n // s)) if n else 1
    buf = torch.empty((rows, s), dtype=torch.int16, device=dev)
    mask = torch.empty((rows, s), dtype=torch.bool, device=dev)
    parts = []
    esc_parts = []
    for end in range(steps, 0, -rows):
        start = max(0, end - rows)
        m = end - start
        for step in range(end - 1, start - 1, -1):
            lo = step * s
            cnt = min(s, n - lo)
            vbuf[:cnt] = sym[lo:lo + cnt]
            gbuf[:cnt] = grp[lo:lo + cnt]
            gbuf[cnt:] = pg
            sy, out, a = _symbols(vbuf, gbuf, alpha32)
            out[cnt:] = False
            if u.numel():
                esc_parts.append(vbuf[out].to(torch.int16))
            sy = torch.where(out, 2 * a + 1, sy)
            sy[cnt:] = pad_sym
            idx = off[gbuf] + sy
            fq = tab32[idx].to(torch.int64)
            cq = cum[idx].to(torch.int64)
            emit = x >= fq * _THRESH
            buf[step - start] = ((((x & 0xFFFF) + 32768) & 0xFFFF) - 32768).to(torch.int16)
            mask[step - start] = emit
            x = torch.where(emit, x >> 16, x)
            x = (x // fq) * _M + (x % fq) + cq
        parts.append(buf[:m][mask[:m]])
    words = torch.cat(parts[::-1]) if parts else torch.empty(0, dtype=torch.int16, device=dev)
    ev = torch.cat(esc_parts[::-1]) if esc_parts else torch.empty(0, dtype=torch.int16, device=dev)
    return {
        "n": int(n),
        "freq": tab,
        "alpha": alpha8,
        "used": used.to(torch.uint8),
        "states": x.to(torch.int32),
        "words": words,
        "esc": ev,
    }


def rans_decode(obj, grp):
    n = int(obj["n"])
    if grp.numel() != n:
        raise ValueError("grp must match the encoded length")
    freq = obj["freq"]
    dev = freq.device
    grp = grp.to(dev)
    alpha8 = obj["alpha"].to(dev)
    used = obj["used"].to(dev).to(torch.bool)
    words = obj["words"].to(dev)
    ev = obj["esc"].to(dev)
    states = obj["states"].to(dev)
    size, off, soff = _geometry(alpha8, used)
    tab32 = freq.to(torch.int32)
    pref = tab32.cumsum(0) - tab32
    u = used.nonzero().flatten()
    rep = torch.repeat_interleave(off[u], size[u].long())
    cum = pref - pref[rep]
    ids = torch.arange(tab32.numel(), device=dev) - rep
    s2s = torch.repeat_interleave(ids, tab32.long()).to(torch.uint8)
    alpha32 = alpha8.to(torch.int32)
    s = states.numel()
    steps = (n + s - 1) // s
    pg = int(u[0]) if u.numel() else 0
    gbuf = torch.full((s,), pg, dtype=torch.int32, device=dev)
    out = torch.empty(n, dtype=torch.int16, device=dev)
    x = states.to(torch.int64)
    nw = words.numel()
    ne = ev.numel()
    ptr = torch.zeros((), dtype=torch.int64, device=dev)
    eptr = torch.zeros((), dtype=torch.int64, device=dev)
    for step in range(steps):
        lo = step * s
        cnt = min(s, n - lo)
        gbuf[:cnt] = grp[lo:lo + cnt]
        gbuf[cnt:] = pg
        slot = x & (_M - 1)
        slot32 = slot.to(torch.int32)
        a = alpha32[gbuf]
        sy = s2s[soff[gbuf] + slot32].to(torch.int32)
        val = sy - a
        idx = off[gbuf] + sy
        fq = tab32[idx]
        cq = cum[idx]
        x = fq.to(torch.int64) * (x >> _PREC) + slot - cq.to(torch.int64)
        need = x < _LOW
        cs = torch.cumsum(need.to(torch.int64), 0)
        if nw:
            take = (ptr + cs - 1).clamp(min=0, max=nw - 1).to(torch.int32)
            w = words[take].to(torch.int32) & 0xFFFF
            x = torch.where(need, (x << 16) | w.to(torch.int64), x)
        ptr = ptr + cs[-1]
        esc = sy > 2 * a
        esc[cnt:] = False
        if ne:
            ecs = torch.cumsum(esc.to(torch.int64), 0)
            eidx = (eptr + ecs - 1).clamp(min=0, max=ne - 1).to(torch.int32)
            val = torch.where(esc, ev[eidx].to(torch.int32), val)
            eptr = eptr + ecs[-1]
        out[lo:lo + cnt] = val[:cnt].to(torch.int16)
    if int(ptr) != nw or int(eptr) != ne or not bool((x == _LOW).all()):
        raise ValueError("corrupt rANS stream")
    return out


# The rate point this file codes. The step for it comes from the assets' step table (tools/p1_fit.py an --targets),
# so 983 / 819 / 700 are one pack away each and never need a refit. RK / RV are the coded ranks per block.
TARGET = "983"
RK = 1280
RV = 768

# r2a: two-level step. The outer CUT_K / CUT_V components of each block (the smallest-variance ones, the part whose
# presence the rank arms priced at +2.2 .. +3.2 points) keep the parent's step F_TAIL; the inner components are
# coded at F_HEAD. Measured offline on captured public 4k KV: every tail component stays bit-identical to the
# parent while the file shrinks from 1511 to 1177 B/token (kvhack/notes/r2a_two_level.py).
F_TAIL = 1.1369
F_HEAD = 2.0
CUT_K = 1088
CUT_V = 653

THETA = 1_000_000.0
GSTRIDE = 2048  # group ids per matrix part (component index < GSTRIDE); hi groups at 0.., lo groups at GSTRIDE..
LO_BITS = 6
CHUNK = 4096  # rows reconstructed at a time, to bound the fp32 working set on a 32 GB card


def rope_cos_sin(n, dim, device):
    inv = THETA ** (-torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim)
    ang = torch.arange(n, dtype=torch.float32, device=device)[:, None] * inv[None, :]
    return ang.cos()[:, None], ang.sin()[:, None]  # [n, 1, dim/2]


def rope(x, cos, sin, inverse=False):
    # x [n, heads, dim]; halves layout (Qwen3 rotate_half)
    half = x.shape[-1] // 2
    a, b = x[..., :half], x[..., half:]
    if inverse:
        return torch.cat([a * cos + b * sin, b * cos - a * sin], -1)
    return torch.cat([a * cos - b * sin, b * cos + a * sin], -1)


def block_matrix(kv, layers, j, cos, sin):
    """[n, len(layers)*H*d] fp32 for kind j (0 = K, de-RoPEd; 1 = V)."""
    cols = []
    for l in layers:
        x = kv[l][j][0].float().transpose(0, 1)  # [n, H, d], post-RoPE for K
        if j == 0:
            x = rope(x, cos, sin, inverse=True)
        cols.append(x.reshape(x.shape[0], -1))
    return torch.cat(cols, 1)


def entropy_bits(q):
    """Sum over columns of n * H(column) for an integer matrix q [n, r]."""
    if q.numel() == 0:
        return 0.0
    qq = (q - q.min(0).values).long()
    w = int(qq.max()) + 1
    r = q.shape[1]
    idx = qq + torch.arange(r, device=q.device)[None, :] * w
    c = torch.bincount(idx.flatten(), minlength=r * w).view(r, w).double()
    n = q.shape[0]
    p = c / n
    return float(-(c * torch.where(p > 0, p.log2(), torch.zeros_like(p))).sum())


def _modes(q):
    amax = q.abs().amax(0)
    return torch.where(amax == 0, 0, torch.where(amax <= 127, 1, 2)).to(torch.uint8)


def _streams(modes, n, m):
    """Group ids for matrix m's symbols, in coding order: mode-1 columns, then mode-2 hi columns, then mode-2 lo."""
    dev = modes.device
    idx = torch.arange(modes.numel(), device=dev)
    s1, s2 = idx[modes == 1], idx[modes == 2]
    base = m * 2 * GSTRIDE
    parts = [(base + s1)[:, None].expand(-1, n), (base + s2)[:, None].expand(-1, n),
             (base + GSTRIDE + s2)[:, None].expand(-1, n)]
    return s1, s2, torch.cat([p.reshape(-1) for p in parts])


def dequant(mat):
    """assets mat -> float32 off / scale / U on CPU, from the int8 basis and its per-column scales."""
    u = mat["Uq"].float() * mat["Us"].float()[None, :]
    return {"off": mat["off"].float(), "scale": mat["scale"].float(), "U": u}


class KVCompressor:
    def __init__(self, model, tokenizer):
        path = os.environ.get("KVH_PCA_ASSETS", "")
        if not path:  # the judge loads this file by path, next to assets.pt
            path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets.pt")
        a = torch.load(path, map_location="cpu", weights_only=True)
        self.blocks = [list(b) for b in a["blocks"]]
        self.rk = int(os.environ.get("KVH_PCA_RK", "") or RK)
        self.rv = int(os.environ.get("KVH_PCA_RV", "") or RV)
        target = os.environ.get("KVH_PCA_TARGET", "") or TARGET
        steps = a.get("steps") or {}
        fv = "1.1369"
        if not fv:
            if str(target) not in {str(k) for k in steps}:
                raise ValueError(f"assets hold no step for {target} B/token: {sorted(steps)}")
            fv = [v for k, v in steps.items() if str(k) == str(target)][0]
        f = float(fv)
        self.target = target
        fk = os.environ.get("KVH_PCA_FK", "")
        fv = os.environ.get("KVH_PCA_FV", "")
        self.fk = float(fk) if fk else f
        self.fv = float(fv) if fv else f
        # r2a two-level allocation: one step vector per (block, kind); components >= cut keep F_TAIL.
        ft = os.environ.get("KVH_PCA_F", "")
        self.f_tail = float(ft) if ft else F_TAIL
        fh = os.environ.get("KVH_PCA_FH", "")
        self.f_head = float(fh) if fh else F_HEAD
        ck = os.environ.get("KVH_PCA_CUTK", "")
        cv = os.environ.get("KVH_PCA_CUTV", "")
        self.cut = (int(ck) if ck else CUT_K, int(cv) if cv else CUT_V)
        self.log = None
        self.mats = []  # per (block, kind): off [D], scale [D], U [D, r] fp32, step [r] fp32
        for b in range(len(self.blocks)):
            for j in (0, 1):
                e = a["mats"][2 * b + j]
                r = self.rk if j == 0 else self.rv
                if r > e["Uq"].shape[1] or r > GSTRIDE:
                    raise ValueError(f"rank {r} exceeds the stored basis {e['Uq'].shape[1]}")
                d = dequant(e)
                cut = min(self.cut[j], r)
                step = torch.full((r,), self.f_head, dtype=torch.float32)
                step[cut:] = self.f_tail
                self.mats.append({"off": d["off"], "scale": d["scale"], "U": d["U"][:, :r].contiguous(),
                                  "step": step})
        self.ngroups = len(self.mats) * 2 * GSTRIDE
        self._dev_cache = None

    def _mats(self, dev):
        if self._dev_cache is None or self._dev_cache[0] != dev:
            self._dev_cache = (dev, [{k: v.to(dev).float() for k, v in m.items()} for m in self.mats])
        return self._dev_cache[1]

    @torch.no_grad()
    def compress(self, kv, queries, info):
        dev = kv[0][0].device
        L, H, n, d = len(kv), kv[0][0].shape[1], kv[0][0].shape[2], kv[0][0].shape[3]
        mats = self._mats(dev)
        cos, sin = rope_cos_sin(n, d, dev)
        sink = torch.stack([torch.stack([kv[l][j][0, :, 0] for l in range(L)]) for j in (0, 1)])  # [2, L, H, d] bf16
        n1 = n - 1
        syms, grps, modes = [], [], []
        diag = {"n": n, "mats": []}
        ent = 0.0
        for b, layers in enumerate(self.blocks):
            for j in (0, 1):
                m = 2 * b + j
                M = mats[m]
                step = M["step"]
                X = block_matrix([(K[:, :, 1:], V[:, :, 1:]) for K, V in kv], layers, j, cos[1:], sin[1:])
                raw = X.clone() if self.log else None  # diagnostics only; the coded path keeps one buffer
                X.sub_(M["off"]).div_(M["scale"])
                c = X @ M["U"]
                q = torch.round(c / step).to(torch.int32)
                if self.log:
                    zh = (q.float() * step) @ M["U"].T
                    xh = zh * M["scale"] + M["off"]
                    diag["mats"].append({
                        "rel_raw": float((raw - xh).pow(2).sum().sqrt() / raw.pow(2).sum().sqrt()),
                        "rel_norm": float((X - zh).pow(2).sum().sqrt() / X.pow(2).sum().sqrt()),
                        "rel_trunc": float((X - c @ M["U"].T).pow(2).sum().sqrt() / X.pow(2).sum().sqrt()),
                        "bits": entropy_bits(q)})
                    ent += diag["mats"][-1]["bits"]
                    del zh, xh, raw
                del X, c
                md = _modes(q)
                s1, s2, g = _streams(md, n1, m)
                hi = torch.div(q[:, s2], 1 << LO_BITS, rounding_mode="floor")
                lo = q[:, s2] - (hi << LO_BITS)
                syms.append(torch.cat([q[:, s1].T.reshape(-1), hi.T.reshape(-1), lo.T.reshape(-1)]))
                grps.append(g)
                modes.append(md)
        sym = torch.cat(syms)
        grp = torch.cat(grps)
        rans = rans_encode(sym, grp, self.ngroups)
        obj = {"n": n, "steps": torch.tensor([self.f_tail, self.f_head, float(self.cut[0]), float(self.cut[1])],
                                            dtype=torch.float32),
               "modes": torch.cat(modes).cpu(), "rans": {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in rans.items()},
               "sink": sink.cpu()}
        if self.log:
            diag["ent_Bpt"] = ent / 8 / n
            diag["table_B"] = int(rans["freq"].numel() * 2)
            diag["esc"] = int(rans["esc"].numel())
            with open(self.log, "a") as fh:
                fh.write(json.dumps(diag) + "\n")
        return obj

    @torch.no_grad()
    def decompress(self, c):
        dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        mats = self._mats(dev)
        n = int(c["n"])
        n1 = n - 1
        st = [float(x) for x in c["steps"]]
        if len(st) == 2:  # parent objects carry one uniform step per kind
            f_tail, f_head, cutk, cutv = st[0], st[0], 0, 0
        else:
            f_tail, f_head, cutk, cutv = st
        # the object, not this process's env, decides the allocation: rebuild the step vectors from it
        for m in range(len(mats)):
            r = mats[m]["U"].shape[1]
            cut = min(int(cutk if m % 2 == 0 else cutv), r)
            step = torch.full((r,), f_head, dtype=torch.float32, device=dev)
            step[cut:] = f_tail
            mats[m]["step"] = step
        sink = c["sink"].to(dev)
        L, H, d = sink.shape[1], sink.shape[2], sink.shape[3]
        modes_all = c["modes"].to(dev)
        rs = [M["U"].shape[1] for M in mats]
        modes, grps, at = [], [], 0
        for m, r in enumerate(rs):
            md = modes_all[at:at + r]
            at += r
            s1, s2, g = _streams(md, n1, m)
            modes.append((s1, s2, g.numel()))
            grps.append(g)
        rans = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in c["rans"].items()}
        sym = rans_decode(rans, torch.cat(grps)).to(dev).to(torch.int32)
        cos, sin = rope_cos_sin(n, d, dev)
        K = torch.empty(L, n, H, d, dtype=torch.bfloat16, device=dev)
        V = torch.empty(L, n, H, d, dtype=torch.bfloat16, device=dev)
        K[:, 0] = sink[0]
        V[:, 0] = sink[1]
        pos = 0
        for b, layers in enumerate(self.blocks):
            for j in (0, 1):
                m = 2 * b + j
                M = mats[m]
                s1, s2, cnt = modes[m]
                seg = sym[pos:pos + cnt]
                pos += cnt
                step = M["step"]
                a1, a2 = s1.numel() * n1, s2.numel() * n1
                v1 = seg[:a1].view(-1, n1)
                vh = seg[a1:a1 + a2].view(-1, n1)
                vl = seg[a1 + a2:a1 + 2 * a2].view(-1, n1)
                for lo_r in range(0, n1, CHUNK):
                    hi_r = min(n1, lo_r + CHUNK)
                    q = torch.zeros(hi_r - lo_r, rs[m], dtype=torch.int32, device=dev)
                    if s1.numel():
                        q[:, s1] = v1[:, lo_r:hi_r].T
                    if s2.numel():
                        q[:, s2] = (vh[:, lo_r:hi_r].T << LO_BITS) + vl[:, lo_r:hi_r].T
                    x = ((q.float() * step) @ M["U"].T) * M["scale"] + M["off"]
                    x = x.view(hi_r - lo_r, len(layers), H, d)
                    for i, l_ in enumerate(layers):
                        xl = x[:, i]
                        if j == 0:
                            K[l_, lo_r + 1:hi_r + 1] = rope(xl, cos[lo_r + 1:hi_r + 1], sin[lo_r + 1:hi_r + 1]).to(torch.bfloat16)
                        else:
                            V[l_, lo_r + 1:hi_r + 1] = xl.to(torch.bfloat16)
                    del q, x
        return [(K[l].transpose(0, 1).unsqueeze(0).contiguous(), V[l].transpose(0, 1).unsqueeze(0).contiguous())
                for l in range(L)]
