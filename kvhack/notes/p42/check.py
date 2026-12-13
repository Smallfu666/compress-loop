"""NCHC-only synthetic checks of solutions/v42: group moments and a fresh-decoder round trip.

    python notes/p42/check.py    (from the kvhack directory)
"""
import io
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from solutions.v42 import moments, KVCompressor

DEVICE = "cuda"
SINK, TAIL = 4, 12  # rows v42 stores directly at both ends of the context

# (kind, size) of each group: empty, single, even and odd sizes, no heterogeneity, duplicates,
# equal projections, a skewed projection, extreme magnitudes and a constant V.
GROUPS = [("random", 0), ("random", 1), ("random", 2), ("random", 5), ("random", 8), ("same", 6),
          ("dup", 7), ("flat", 4), ("skew", 11), ("extreme", 9), ("vconst", 3)]


def group_rows(kind, size, u, gen):
    """K and V rows (float64) of one group whose direction is the unit vector u."""
    d = u.numel()

    def randn(*shape):
        return torch.randn(*shape, dtype=torch.float64, generator=gen)

    if kind == "random":
        return 3 * randn(size, d), randn(size, d)
    if kind == "same":
        return (3 * randn(1, d)).expand(size, d).clone(), randn(1, d).expand(size, d).clone()
    if kind == "dup":
        pick = torch.arange(size) * 3 // size
        return (3 * randn(3, d))[pick], randn(3, d)[pick]
    if kind == "flat":
        w = randn(size, d)
        w -= (w @ u)[:, None] * u
        return 2.5 * u + w, randn(size, d)
    if kind == "skew":
        e = torch.rand(size, dtype=torch.float64, generator=gen).log().square()
        return randn(1, d) + e[:, None] * u + .1 * randn(size, d), randn(size, d) + e[:, None]
    if kind == "extreme":
        scale = torch.full((size, 1), 1e-3, dtype=torch.float64)
        scale[::2] = 1e4
        k, v = scale * randn(size, d), scale * randn(size, d)
        k[-1], v[-1] = k[0], v[0]
        return k, v
    if kind == "vconst":
        return 3 * randn(size, d), randn(1, d).expand(size, d).clone()
    raise ValueError(kind)


def designed_case(heads, d, gen):
    """Every head holds every group once, under its own group ids and in its own row order."""
    b = len(GROUPS)
    u = torch.randn(heads, b, d, dtype=torch.float64, generator=gen)
    u = (u / u.norm(dim=-1, keepdim=True)).float()
    ks, vs, ls = [], [], []
    for h in range(heads):
        ids = torch.randperm(b, generator=gen) if h else torch.arange(b)
        parts = [(*group_rows(kind, size, u[h, g].double(), gen), torch.full((size,), int(g)))
                 for (kind, size), g in zip(GROUPS, ids)]
        k, v, labels = (torch.cat(x) for x in zip(*parts))
        order = torch.randperm(labels.numel(), generator=gen)
        ks.append(k[order])
        vs.append(v[order])
        ls.append(labels[order])
    return torch.stack(ks).float(), torch.stack(vs).float(), u, torch.stack(ls)


def close(actual, expected, scale, where, rtol=1e-4, atol=1e-6):
    err = (actual - expected).abs()
    allowed = rtol * scale + atol
    assert (err <= allowed).all(), f"{where}: error {err.max():.3g}, worst ratio {(err / allowed).max():.3g}"


def verify(k, v, u, labels, tag):
    """Each group g must keep its size, its K and V sums and sum_i (u_g . k_i) v_i in slots 2g and 2g+1."""
    heads, n, d = k.shape
    b = u.shape[1]
    args = [x.to(DEVICE) for x in (k, v, u, labels)]
    before = [x.clone() for x in args]
    keys, values, counts = moments(*args)
    assert all(torch.equal(x, y) for x, y in zip(args, before)), f"{tag}: moments changed its inputs"
    assert keys.shape == values.shape == (heads, 2 * b, d), (tag, keys.shape, values.shape)
    assert counts.shape == (heads, 2 * b), (tag, counts.shape)
    assert torch.isfinite(keys).all() and torch.isfinite(values).all(), f"{tag}: non-finite representatives"
    c = counts.double().cpu()
    assert torch.equal(c, c.round()) and (c >= 0).all(), f"{tag}: counts must be non-negative integers"
    keys, values = keys.double().cpu(), values.double().cpu()
    k, v, u = k.double(), v.double(), u.double()
    for h in range(heads):
        for g in range(b):
            rows = labels[h] == g
            kg, vg, ug = k[h, rows], v[h, rows], u[h, g]
            w, kp, vp = c[h, 2 * g:2 * g + 2], keys[h, 2 * g:2 * g + 2], values[h, 2 * g:2 * g + 2]
            where = f"{tag} head {h} group {g} size {int(rows.sum())}"
            assert w.sum() == rows.sum(), f"{where}: counts {w.tolist()}"
            close(w @ kp, kg.sum(0), kg.abs().sum(0), where + " K sum")
            close(w @ vp, vg.sum(0), vg.abs().sum(0), where + " V sum")
            t = kg @ ug
            close((w * (kp @ ug)) @ vp, t @ vg, t.abs() @ vg.abs(), where + " projected K times V")


def check_moments():
    gen = torch.Generator().manual_seed(42)
    for d in (8, 128):
        verify(*designed_case(3, d, gen), f"designed d={d}")
    # Many ordinary groups of uneven size; the last group id is never used.
    heads, n, b, d = 8, 600, 9, 128
    k = 3 * torch.randn(heads, n, d, generator=gen)
    v = torch.randn(heads, n, d, generator=gen)
    u = torch.randn(heads, b, d, generator=gen)
    u = u / u.norm(dim=-1, keepdim=True)
    verify(k, v, u, torch.randint(0, b - 1, (heads, n), generator=gen), "random")


def within_4bit(decoded, original):
    # 4-bit codes with one fp16 scale per 32 values: half a step is amax / 14, plus bf16 rounding.
    x = original.float().unflatten(-1, (-1, 32))
    bound = x.abs().amax(-1, keepdim=True) * (1 / 14 + 1 / 64) + 1e-6
    return bool(((decoded.float().unflatten(-1, (-1, 32)) - x).abs() <= bound).all())


def check_roundtrip():
    gen = torch.Generator(device=DEVICE).manual_seed(7)
    for n in (16, 177, 517):
        kv = [tuple(torch.randn(1, 8, n, 128, device=DEVICE, generator=gen).bfloat16() for _ in "kv")
              for _ in range(2)]
        enc = KVCompressor(None, None)
        assert enc.mode == "pair", enc.mode
        for layer, (k, v) in enumerate(kv):
            q = torch.randn(1, 32, n, 128, device=DEVICE, generator=gen).bfloat16()
            enc.observe_prefill(layer, None, q, k.clone(), v.clone())
        archive = enc.compress(kv, [], {"context_length": n})
        assert not getattr(enc, "seen", {}), "compress must clear its prefill state"
        buf = io.BytesIO()
        torch.save(archive, buf)
        size = buf.tell()
        del enc, archive
        wire = torch.load(io.BytesIO(buf.getvalue()), weights_only=False)
        out = KVCompressor(None, None).decompress(wire)
        assert len(out) == len(kv), (n, len(out))
        for layer, (entry, ref) in enumerate(zip(out, kv)):
            assert len(entry) == 2, f"n={n} layer {layer}: expected (K, V) without a mask"
            for name, x, y in zip("KV", entry, ref):
                assert x.dtype == torch.bfloat16 and x.shape == (1, 8, n, 128), (n, layer, name, x.dtype, x.shape)
                assert torch.isfinite(x).all(), (n, layer, name)
                for rows in (slice(0, SINK), slice(n - TAIL, n)):
                    assert within_4bit(x[:, :, rows], y[:, :, rows]), (n, layer, name, rows)
        print("round trip n", n, "bytes", size, "ratio", round(8192 * n / size, 2), flush=True)


if __name__ == "__main__":
    check_moments()
    check_roundtrip()
    print("v42 moment and round-trip checks passed", flush=True)
