"""r1a probe: real byte split of the 663 operating point on captured generic KV, and the ideal rate of
row-scale entropy contexts. CPU only, no model, no attention, no decode.

  dump     run solutions/v10.py's own compress() with KVH_LOG + KVH_DUMP on a captured cache
  analyse  from the dumped symbols, compare H(sym | group) with H(sym | group, row class[, layer])

The captured file holds a list of (K, V) bf16 tensors per layer, shape [1, kv_heads, n, 128]. It has no hidden
states, so the KVzap kept set cannot be reproduced: the probe feeds a seeded random score, which is unbiased for
per-row rate statistics but is not the deployed subpopulation.
"""
import argparse
import hashlib
import io
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from solutions.v10 import KVCompressor, _nbytes  # noqa: E402

CAP = os.environ.get("KVH_CAPTURE_ROOT", "captures")  # generic controller-provided calibration root, read-only


def cmd_build(a):
    """assets.pt exactly as tools/pack_v10.py --unit head --fit all would write it."""
    from tools.pack_v10 import quantise

    store = torch.load(a.klt, map_location="cpu", weights_only=True)
    basis, var = store["head_all"]
    q, scale = quantise(basis)
    kv = torch.load(a.kvzap, map_location="cpu", weights_only=True)
    assert kv["w"].shape[0] == q.shape[0]
    torch.save(dict(w=kv["w"], b=kv["b"], q=q, scale=scale, var=var.float(), unit="head"), a.out)
    print(json.dumps(dict(out=a.out, q=list(q.shape), var=list(var.shape), bytes=os.path.getsize(a.out))))


def entropy_bits(counts, ctx, nctx, nsym):
    """Exact empirical -sum c log2 p of a [nctx, nsym] count matrix, in bits."""
    tot = counts.sum(1, keepdim=True).clamp_min(1)
    nz = counts > 0
    p = counts[nz].double() / tot.expand_as(counts)[nz].double()
    return float(-(counts[nz].double() * p.log2()).sum())


def load_capture(path, layers=None):
    if not os.path.isabs(path):  # a bare name is resolved inside the controller's capture directory
        path = os.path.join(CAP, path)
    cap = torch.load(path, map_location="cpu", weights_only=True)
    kv = [(k.clone(), v.clone()) for k, v in cap["layers"]]  # [1, heads, n, dim], as v10 expects
    if layers:
        kv = kv[:layers]
    return kv, cap


def cmd_dump(a):
    kv, cap = load_capture(a.captured, a.layers)
    n = kv[0][0].shape[2]
    L, H, d = len(kv), kv[0][0].shape[1], kv[0][0].shape[3]
    if a.layers:  # a truncated capture needs a truncated assets file to pass _check
        store = torch.load(a.assets, map_location="cpu", weights_only=True)
        cut = a.assets + f".{a.layers}.pt"
        torch.save({k: (v[:a.layers] if isinstance(v, torch.Tensor) and v.dim() and v.shape[0] ==
                        store["q"].shape[0] else v) for k, v in store.items()}, cut)
        a.assets = cut
    os.environ["KVH_ASSETS"] = a.assets
    os.environ["KVH_KEEP"] = str(a.keep)
    os.environ["KVH_STEP_K"] = str(a.step_k)
    os.environ["KVH_STEP_V"] = str(a.step_v)
    os.environ["KVH_LOG"] = a.log
    os.environ["KVH_DUMP"] = a.dump
    comp = KVCompressor(None, None)
    g = torch.Generator().manual_seed(a.seed)
    comp.seen = {l: torch.rand(H, n, generator=g) for l in range(L)}
    t0 = time.time()
    with torch.inference_mode():
        obj = comp.compress(kv, None, {})
    dt = time.time() - t0
    parts = {k: _nbytes(v) for k, v in obj.items()}
    with io.BytesIO() as buf:  # the harness serialises the returned object exactly like this
        torch.save(obj, buf)
        archive = buf.tell()
    rec = dict(captured=os.path.basename(a.captured), n=n, layers=L, heads=H, dim=d,
               keep=a.keep, step_k=a.step_k, step_v=a.step_v, seed=a.seed,
               archive_bytes=archive, compress_seconds=round(dt, 2),
               parts=parts, total_parts=_nbytes(obj),
               orig_bytes=int(sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in kv)))
    with open(a.out, "w") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec))


def row_table(block, ntail):
    """Per coded symbol: body flag and (head, row-within-head) id, from the dump's row/col/head arrays."""
    head, row, col = block["head"].long(), block["row"].long(), block["col"].long()
    counts = torch.as_tensor(block["kept_rows"], dtype=torch.long)
    body = torch.zeros_like(row, dtype=torch.bool)
    for h in range(counts.numel()):
        nb = max(int(counts[h]) - min(ntail, int(counts[h])), 0)
        sel = head == h
        body[sel] = row[sel] < nb
    rid = head * int(counts.max()) + row
    return body, rid, head, row, col


def cmd_analyse(a):
    dump = torch.load(a.dump, map_location="cpu", weights_only=True)
    ntail = int(dump["ntail"])
    res = []
    for (layer, kind), b in sorted(dump["blocks"].items()):
        q = b["q"].long()
        grp = b["group"].long()
        body, rid, head, row, col = row_table(b, ntail)
        # Per-row scale of the body rows: RMS of the coded symbols of that row (the tail uses another step, so it
        # gets its own class below and never mixes into a body table).
        nrow = int(rid.max()) + 1 if rid.numel() else 0
        sq = torch.zeros(nrow)
        cnt = torch.zeros(nrow)
        sq.index_add_(0, rid, (q * q).double())
        cnt.index_add_(0, rid, torch.ones_like(q, dtype=torch.double))
        rms = (sq / cnt.clamp_min(1)).sqrt()
        entry = dict(layer=layer, kind=kind, symbols=int(q.numel()), rows=int(nrow),
                     body_symbols=int(body.sum()), tail_symbols=int((~body).sum()),
                     rms_p01=float(rms[rms > 0].quantile(0.01)) if (rms > 0).any() else 0.0,
                     rms_p50=float(rms.median()), rms_p99=float(rms.quantile(0.99)))
        entry["rms_p99_over_p50"] = entry["rms_p99"] / max(entry["rms_p50"], 1e-9)
        res.append(entry)
    print(json.dumps(dict(blocks=res, archive_bytes=dump.get("archive_bytes"), log=dump.get("log"))))


def cmd_rates(a):
    """Ideal rates for several contexts, pooled over the whole item."""
    dump = torch.load(a.dump, map_location="cpu", weights_only=True)
    ntail = int(dump["ntail"])
    syms, grps, rids, layers_, kinds, bodies = [], [], [], [], [], []
    base = 0
    for (layer, kind), b in sorted(dump["blocks"].items()):
        q = b["q"].long()
        body, rid, head, row, col = row_table(b, ntail)
        rid = rid + base
        base = int(rid.max()) + 1 if rid.numel() else base
        syms.append(q)
        grps.append(b["group"].long())
        rids.append(rid)
        bodies.append(body)
        layers_.append(torch.full_like(q, layer))
        kinds.append(torch.full_like(q, "KV".index(kind)))
    sym = torch.cat(syms)
    grp = torch.cat(grps)
    rid = torch.cat(rids)
    body = torch.cat(bodies)
    lay = torch.cat(layers_)
    kind = torch.cat(kinds)

    # Row scale class from the row's coded-symbol RMS (a proxy for the transmitted class the decoder would get).
    nrow = int(rid.max()) + 1
    sq = torch.zeros(nrow, dtype=torch.double)
    cnt = torch.zeros(nrow, dtype=torch.double)
    sq.index_add_(0, rid, (sym * sym).double())
    cnt.index_add_(0, rid, torch.ones_like(sym, dtype=torch.double))
    lrms = (sq / cnt.clamp_min(1)).sqrt().log2()
    out = {}
    for ncls in (1, 2, 3, 4, 8):
        if ncls == 1:
            row_cls = torch.zeros_like(rid)
        else:
            qs = torch.quantile(lrms[cnt > 0], torch.linspace(0, 1, ncls + 1, dtype=lrms.dtype)[1:-1])
            row_cls = torch.bucketize(lrms, qs)
        cls = row_cls[rid]
        uniq, rank = torch.unique(sym, return_inverse=True)
        nsym = uniq.numel()
        variants = {
            "group": grp,
            "group+rowclass": grp * ncls + cls,
            "group+layer": grp * 64 + lay,
            "group+rowclass+layer": (grp * ncls + cls) * 64 + lay,
        }
        for name, ctx in variants.items():
            u, inv = torch.unique(ctx, return_inverse=True)
            counts = torch.zeros(u.numel(), nsym, dtype=torch.int64)
            counts.index_put_((inv, rank), torch.ones_like(rank), accumulate=True)
            bits = entropy_bits(counts, None, u.numel(), nsym)
            out[name] = dict(ncls=ncls, contexts=int(u.numel()), bits=bits, bpv=bits / sym.numel())
    print(json.dumps(dict(symbols=int(sym.numel()), distinct=int(torch.unique(sym).numel()),
                          archive_bytes=dump.get("archive_bytes"), rates=out), indent=1))


def cmd_compare(a):
    """v13 against v10 on the same captured cache: serialised bytes, and every decoded tensor compared bit for bit."""
    from solutions import v10, v13

    kv, cap = load_capture(a.captured, a.layers)
    n = kv[0][0].shape[2]
    L, H, d = len(kv), kv[0][0].shape[1], kv[0][0].shape[3]
    assets = a.assets
    if a.layers:
        store = torch.load(a.assets, map_location="cpu", weights_only=True)
        assets = a.assets + f".{a.layers}.pt"
        torch.save({k: (v[:a.layers] if isinstance(v, torch.Tensor) and v.dim() and v.shape[0] ==
                        store["q"].shape[0] else v) for k, v in store.items()}, assets)
    os.environ.update(KVH_ASSETS=assets, KVH_KEEP=str(a.keep), KVH_STEP_K=str(a.step_k),
                      KVH_STEP_V=str(a.step_v), KVH_LOG="")
    res = {}
    for name, cls in (("v10", v10.KVCompressor), ("v13", v13.KVCompressor)):
        comp = cls(None, None)
        g = torch.Generator().manual_seed(a.seed)
        comp.seen = {l: torch.rand(H, n, generator=g) for l in range(L)}
        t0 = time.time()
        with torch.inference_mode():
            obj = comp.compress(kv, None, {})
            out = comp.decompress(obj)
        with io.BytesIO() as buf:
            torch.save(obj, buf)
            nbytes = buf.tell()
        res[name] = dict(archive_bytes=nbytes, parts={k: _nbytes(v) for k, v in obj.items()},
                         seconds=round(time.time() - t0, 1),
                         digest=[hashlib.sha256(t.contiguous().view(torch.int16).numpy().tobytes()).hexdigest()[:16]
                                 for layer in out for t in layer])
        del obj, out, comp
    same = res["v10"]["digest"] == res["v13"]["digest"]
    res["bit_identical"] = same
    res["saving_pct"] = round(100 * (1 - res["v13"]["archive_bytes"] / res["v10"]["archive_bytes"]), 3)
    print(json.dumps(res))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--klt", default=CAP + "/klt_v1.pt")
    b.add_argument("--kvzap", default=CAP + "/assets_kvzap.pt")
    b.add_argument("--out", required=True)
    b.set_defaults(func=cmd_build)
    d = sub.add_parser("dump")
    d.add_argument("--captured", default=CAP + "/generic4k.pt")
    d.add_argument("--assets", required=True)
    d.add_argument("--dump", required=True)
    d.add_argument("--log", required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--keep", type=float, default=0.20)
    d.add_argument("--step-k", type=float, default=1.6)
    d.add_argument("--step-v", type=float, default=1.5)
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--layers", type=int, default=0)
    d.set_defaults(func=cmd_dump)
    an = sub.add_parser("analyse")
    an.add_argument("--dump", required=True)
    an.set_defaults(func=cmd_analyse)
    c = sub.add_parser("compare")
    c.add_argument("--captured", default=CAP + "/generic4k.pt")
    c.add_argument("--assets", required=True)
    c.add_argument("--keep", type=float, default=0.20)
    c.add_argument("--step-k", type=float, default=1.6)
    c.add_argument("--step-v", type=float, default=1.5)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--layers", type=int, default=0)
    c.set_defaults(func=cmd_compare)
    r = sub.add_parser("rates")
    r.add_argument("--dump", required=True)
    r.set_defaults(func=cmd_rates)
    a = p.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
