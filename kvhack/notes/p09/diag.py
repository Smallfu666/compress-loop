"""P09 ceiling check: can kept rows be rebuilt from an earlier kept row of the same head (same token trigram)?

Run from kvhack/ in a GPU allocation, on a KVH_REUSE=0 pack:
    python -u notes/p09/diag.py SOLUTION OUT.jsonl --sets mrcr,r8,lb:3
For every item it wraps the encoder, without changing what it writes, and records from the exact quantized symbols:
- rows with a reference: kept body rows whose trigram (token and two predecessors) last occurred at a kept row
  of the same head and layer;
- copy-eligible rows: copying the reference's symbols costs at most 1.35x the squared error of coding the row
  (the #94 bound, in step units);
- an order-0, per-column estimate of the bits that residual coding (symbols minus the reference's) would save on
  rows with a reference that are not copy-eligible, as a fraction of all body-row bits;
- deletion drift: attention mass, over the encoder's context query window, of rows whose K and V are both
  copy-eligible and whose score is in the bottom quarter of that head's kept body rows.
These are estimates for a go/no-go decision, not archive sizes.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "p08"))

BOUND = 1.35
BASE = 200003  # above the Qwen3 vocabulary, so (head, trigram) keys below are exact


def col_bits(q):
    """Order-0 bits of each column of integer symbols q [rows, d], summed over rows."""
    if q.shape[0] == 0:
        return torch.zeros(q.shape[1], dtype=torch.float64, device=q.device)
    v = q.long().clamp(-512, 512) + 512
    d = q.shape[1]
    flat = v + torch.arange(d, device=q.device) * 1025
    counts = torch.bincount(flat.reshape(-1), minlength=d * 1025).reshape(d, 1025).double()
    p = counts / counts.sum(1, keepdim=True)
    return -(counts * torch.where(counts > 0, p.log2(), torch.zeros_like(p))).sum(1)


def analyse(enc, cap, kv, queries, ids, nsink):
    n = kv[0][0].shape[2]
    ids = ids.reshape(n).long()
    tri = torch.full((n,), -1, dtype=torch.long, device=ids.device)
    assert int(ids.max()) < BASE
    tri[2:] = (ids[:-2] * BASE + ids[1:-1]) * BASE + ids[2:]
    order = tuple("KV".index(k) for k in enc.pred["order"]) if enc.pred else (0, 1)
    recs = [(l, j) for l in range(len(kv)) for j in order if cap["layout"][l][j]["rows"].numel()]
    assert len(recs) == len(cap["q"]), (len(recs), len(cap["q"]))
    got = dict(zip(recs, cap["q"]))
    tot = dict(rows=0, ref=0, copyK=0, copyV=0, both=0, bits=0.0, saved=0.0, cand=0)
    masses = []
    S = cap["S"].float()
    for l in range(len(kv)):
        elig = {}
        for j in (0, 1):
            rec = cap["layout"][l][j]
            if (l, j) not in got:
                continue
            scaled, q = got[(l, j)]
            body = rec["body"]
            rows, head = rec["rows"][body], rec["head"][body]
            qb, sb = q[body], scaled[body]
            pos = nsink + rows
            key = tri[pos]
            # previous kept occurrence of the same trigram in the same head
            gid = head * BASE ** 3 + key
            srt = torch.sort(gid, stable=True).indices  # rows are already position-ascending inside a head
            g = gid[srt]
            same = torch.zeros_like(g, dtype=torch.bool)
            same[1:] = (g[1:] == g[:-1]) & (key[srt][1:] >= 0)
            ref = torch.full_like(srt, -1)
            ref[srt[1:][same[1:]]] = srt[:-1][same[1:]]
            has = ref >= 0
            idx = has.nonzero().squeeze(1)
            copy_err = (sb[idx] - qb[ref[idx]]).pow(2).sum(1)
            direct = (sb[idx] - qb[idx]).pow(2).sum(1)
            ok = torch.zeros_like(has)
            ok[idx] = copy_err <= BOUND * direct
            elig[j] = (rows, head, ok)
            bits = col_bits(qb)
            resid = idx[~ok[idx]]
            if resid.numel():
                r = qb[resid] - qb[ref[resid]]
                # same rows, same small-sample estimator on both sides; one bit per row for the reference flag
                tot["saved"] += max(float((col_bits(qb[resid]) - col_bits(r)).sum()) - resid.numel(), 0.0)
            tot["bits"] += float(bits.sum())
            tot["rows"] += qb.shape[0]
            tot["ref"] += int(has.sum())
            tot["copyK" if j == 0 else "copyV"] += int(ok.sum())
        if len(elig) < 2:
            continue
        (rk, hk, okk), (rv, hv, okv) = elig[0], elig[1]
        assert torch.equal(rk, rv) and torch.equal(hk, hv)
        both = okk & okv
        tot["both"] += int(both.sum())
        K = kv[l][0][0].float()  # [H, n, d], post-RoPE
        Q = queries[l][0].float()  # [Hq, W, d]
        H, d = K.shape[0], K.shape[2]
        grp = Q.shape[0] // H
        for h in range(H):
            sel = hk == h
            prow = nsink + rk[sel]
            if prow.numel() == 0:
                continue
            sc = S[l, h, prow]
            low = sc <= torch.quantile(sc.float(), 0.25)
            drop = both[sel] & low
            tot["cand"] += int(drop.sum())
            if not drop.any():
                continue
            tail_pos = nsink + cap["tailrows"][l][h]
            keep = torch.cat([torch.arange(nsink, device=K.device), prow, tail_pos])
            logits = Q[h * grp:(h + 1) * grp] @ K[h, keep].T / math.sqrt(d)
            p = logits.softmax(-1)
            masses.append(p[..., nsink:nsink + prow.numel()][..., drop].sum(-1).reshape(-1))
    m = torch.cat(masses).double() if masses else torch.zeros(0, dtype=torch.float64)
    half = max(tot["rows"] / 2, 1)
    out = dict(tot, ref_frac=tot["ref"] / max(tot["rows"], 1), copyK_frac=tot["copyK"] / half,
               copyV_frac=tot["copyV"] / half, both_frac=tot["both"] / half,
               resid_saving_frac=tot["saved"] / tot["bits"] if tot["bits"] else 0.0, delete_frac=tot["cand"] / half,
               mass_n=m.numel(), mass_gt_1pct=int((m > 0.01).sum()), mass_sum=float(m.sum()))
    if m.numel():
        out.update(delete_mass_mean=float(m.mean()), delete_mass_p99=float(torch.quantile(m, 0.99))
                   if m.numel() < 2**24 else float(m.sort().values[int(0.99 * (m.numel() - 1))]),
                   delete_mass_max=float(m.max()), delete_dlse_max=float(-torch.log1p(-m.max().clamp(max=1 - 1e-9))))
    return out


def install(cls):
    """Wrap a packed KVCompressor class so every compress() leaves its statistics in the returned dict's
    cap["stats"]; the archive it returns is unchanged."""
    cap = {}
    orig_layout, orig_quant, orig_select, orig_compress = cls._layout, cls._quantize, cls._select, cls.compress

    def layout(self, mask, ntail, *rest):
        out = orig_layout(self, mask, ntail, *rest)
        cap["layout"] = out
        cap["tailrows"] = [[mask[l, h].nonzero().squeeze(1)[mask[l, h].sum() - min(ntail, int(mask[l, h].sum())):]
                            for h in range(mask.shape[1])] for l in range(mask.shape[0])]
        return out

    def quant(self, scaled, body):
        q = orig_quant(self, scaled, body)
        if "q" in cap:  # only inside compress()
                cap["q"].append((scaled.detach().float().clone(), q.detach().float().clone()))
        return q

    def select(self, S, nsink, nbody, ntail):
        cap["S"], cap["nsink"] = S, nsink
        return orig_select(self, S, nsink, nbody, ntail)

    def compress(self, kv, queries, info):
        cap.clear()
        cap["q"] = []
        obj = orig_compress(self, kv, queries, info)
        with torch.no_grad():
            cap["stats"] = analyse(self, cap, kv, queries, info["input_ids"], cap["nsink"])
        cap.pop("q")
        return obj

    cls._layout, cls._quantize, cls._select, cls.compress = layout, quant, select, compress
    return cap


def main():
    import harness
    import run as p08
    ap = argparse.ArgumentParser()
    ap.add_argument("solution")
    ap.add_argument("out")
    ap.add_argument("--sets", required=True)
    ap.add_argument("--data2", default=None)
    a = ap.parse_args()
    assert harness.PROTOCOL == "agnostic:mask=normal"
    todo = []
    for spec in a.sets.split(","):
        name, _, k = spec.partition(":")
        chosen = p08.items(name, a.data2 or p08.os.environ.get("SB_DATA2"))
        todo += [(name, it) for it in (chosen[:int(k)] if k else chosen)]
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL, revision=p08.REV)
    model = harness.AutoModelForCausalLM.from_pretrained(harness.MODEL, revision=p08.REV, dtype=torch.bfloat16,
                                                         device_map="cuda", attn_implementation="kvh").eval()
    comp_c = harness.load_solution(a.solution, model, tok)
    comp_d = harness.load_solution(a.solution, model, tok)
    assert not comp_c.reuse, "run the diagnostic on a KVH_REUSE=0 pack"
    harness.check_hooks(model)
    cap = install(type(comp_c))
    with open(a.out, "x") as f:
        for shard, it in todo:
            r = harness.run_item(model, tok, comp_c, comp_d, it)
            row = dict(shard=shard, id=r["id"], n=r["n"], nbytes=r["nbytes"], orig=r["orig"], score=r["score"],
                       t_total=r["t_total"], item_hash=harness.item_identity(it), **cap["stats"])
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()
                              if k not in ("item_hash",)}), flush=True)


if __name__ == "__main__":
    main()
