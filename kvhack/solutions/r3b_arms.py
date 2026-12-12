"""r3b gate arms: A/H/B K-step arms on actual selected rows, real tcoder bytes, v10-faithful decode.

This is the CPU-verifiable core of the r3b public-calibration kill gate (see
../notes/r3b_gate_prereg.md, committed before any implementation).  What it does:

- Consumes a frozen capture (dict, schema 2): the parent's actual per-(layer,head) selection,
  its full-float32 normalized X_sel/X_sel_v coefficients before KLT, archival fp16 mu/s,
  parent-decoded V and coded sinks, the capture's own prefill Sigma_q, and the token ids.
  Nothing is re-selected or re-fitted here.
- Encodes the K stream (optionally V, for the v10 equivalence check) exactly like v10's plain
  path: per (layer, kind, head) coded domain y = ((raw - mu)/s) @ basis; the spread-based column
  drop and half-octave table ids of v10's _groups; round-half-to-even with the +-32767 clamp;
  symbols in v10's own order (head -> row -> coded column, body rows before tail rows in the row
  axis); ONE real `tcoder` rANS stream whose frequency tables, escapes and states are inside the
  serialized object.  Payload = complete torch.save bytes of the archive.
- Arms: A (v10's int64 1e4-scaled steps header), H (one fp16 step per (layer, KV head)), B (one
  fp16 step per (layer, KV head, column)).  Encode and decode both consume the steps at their
  serialized precision (fp16 tables / the 1e4-rounded header), never a float64 surrogate.
- Decodes to the parent's cache layout: compacted ascending rows at nsink.., each row re-RoPE'd
  at its own position, zero-filled, prefix validity mask - bit-exactly equal to the unmodified
  `v10.KVCompressor.decompress` on a v10-schema archive (unit test).
- Fits H/B on FIT captures only: per-column grid-Lagrangian with the separable Sigma_q proxy as
  the internal heuristic, and the global lambda bisected on REAL serialized bytes against A.

What it does NOT do: no model forward, no KL, no benchmark access, no H0 accounting anywhere.
The driver (r3b_gate_driver.py) owns the H200 stages; this module is device-agnostic torch.
"""
import io
import math

import torch

try:
    import tcoder
except ImportError:  # same fallback as v10 itself
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import tcoder

import v10  # solutions/v10.py at the base commit: rope, rope_cos_sin, hadamard, sinks, masks, decompress
from r3_k_allocation_probe import column_entropy_bits, group_index  # tested == v10._groups for scalars

SCHEMA = 2
NGRP_PER_KIND = 25  # v10's K table ids are 0..24 (base 0); V adds 25
QCLAMP = 32767
STEP_SCALE = 1e4  # v10's steps header: int64 round(x * 1e4)

# Schema 2 field contract (unambiguous, enforced by validate_capture):
#   X_sel / X_sel_v : the parent-ENCODER normalized coefficients BEFORE the KLT, float32,
#                     computed with v10's own ops (float32 mu/s over all non-sink rows) on
#                     the compression device.  The ONLY fields the arm encoder reads.
#   mu / s          : the fp16 ARCHIVAL constants from the parent's obj - DECODER-side only;
#                     reconstruction upcasts them exactly like v10.decompress.  They are NOT
#                     the encoder's normalization constants and are never used to build y.
#   K_raw_diag      : raw RoPE-removed selected K rows, bf16, diagnostics only.
#   V_dec           : the parent-DECODED V rows (from comp.decompress(obj)), bf16.
#   reconstructed K lives only in decode_arm's output, never in the capture.

# Re-exports the tests and the driver use.
sink_quant, sink_dequant = v10.sink_quant, v10.sink_dequant
hadamard, rope, rope_cos_sin = v10.hadamard, v10.rope, v10.rope_cos_sin
pack_mask = v10.pack_mask


def _assets_of(capture, assets):
    if assets is not None:
        return assets
    a = capture.get("_assets")
    if a is None:
        raise ValueError("no assets: pass assets= or set capture['_assets']")
    return a


def validate_capture(cap):
    """Fail closed unless the dict is the frozen schema-2 capture the gate protocol defines."""
    if cap.get("schema") != SCHEMA or cap.get("kind") != "r3b-capture":
        raise ValueError("not an r3b schema-2 capture")
    L = len(cap["X_sel"])
    n, nsink, ntail = cap["n"], cap["nsink"], cap["ntail"]
    if not (0 < nsink < n and 0 < ntail <= n - nsink):
        raise ValueError("bad n/nsink/ntail")
    if tuple(cap["mask"].shape) != (L, cap["heads"], n - nsink):
        raise ValueError(f"mask shape {tuple(cap['mask'].shape)}")
    for key, want in (("mu", (L, 2, cap["heads"], cap["dim"])), ("s", (L, 2, cap["heads"])),
                      ("sigma_q", (L, cap["heads"], cap["dim"], cap["dim"]))):
        if tuple(cap[key].shape) != want:
            raise ValueError(f"{key} shape {tuple(cap[key].shape)} != {want}")
    if cap["mu"].dtype != torch.float16 or cap["s"].dtype != torch.float16:
        raise ValueError("mu/s must be the parent's fp16 archival constants")
    for l in range(L):
        R = int(cap["counts"][l].sum())
        for key in ("X_sel", "X_sel_v", "V_dec", "K_raw_diag"):
            if cap[key][l].shape[0] != R:
                raise ValueError(f"layer {l}: {key} disagrees with counts")
        if cap["X_sel"][l].dtype != torch.float32 or cap["X_sel_v"][l].dtype != torch.float32:
            raise ValueError("X_sel/X_sel_v must hold the parent's float32 normalized rows")
        if cap["rows"][l].shape[0] != R or cap["head"][l].shape[0] != R:
            raise ValueError(f"layer {l}: row blocks disagree with counts")
        if int(cap["counts"][l].sum()) != int(cap["mask"][l].sum()):
            raise ValueError(f"layer {l}: counts disagree with the mask")
    if cap["ids"].numel() != n + cap["cont"]:
        raise ValueError("ids must hold context + continuation")
    return cap


# ------------------------------------------------------------------ steps


def arm_steps(kind, capture, fitted=None):
    """The three arms' step definitions, in the precision they are serialized at.

    v10 double-tracks its steps: `_groups` divides by the float64 python scalar, `_quantize` by
    a float32 tensor.  Both are carried here (`values` float64 for the column drop/table ids,
    `matrix` float32 for rounding) and both derive from the serialized form: A's int64 1e4
    header, H/B's fp16 tables.  Encode and decode consume exactly these, never a surrogate.
    """
    L, H, d = len(capture["X_sel"]), capture["heads"], capture["dim"]
    header = torch.tensor([round(capture["step_k"] * STEP_SCALE), round(capture["step_v"] * STEP_SCALE),
                           round(capture["tailstep"] * STEP_SCALE)], dtype=torch.int64)
    ratio = float(header[2]) / STEP_SCALE
    out = dict(kind=kind, header=header)
    if kind == "A":
        kb = torch.full((L, H, d), float(header[0]) / STEP_SCALE, dtype=torch.float64)
        vb = torch.full((L, H, d), float(header[1]) / STEP_SCALE, dtype=torch.float64)
    elif kind == "H":
        if fitted is None or tuple(fitted.shape) != (L, H):
            raise ValueError("H needs fitted steps [layers, heads]")
        out["h_steps"] = fitted.detach().to(torch.float16)
        kb = out["h_steps"].double().unsqueeze(-1).expand(L, H, d)
        vb = torch.full((L, H, d), float(header[1]) / STEP_SCALE, dtype=torch.float64)
    elif kind == "B":
        if fitted is None or tuple(fitted.shape) != (L, H, d):
            raise ValueError("B needs fitted steps [layers, heads, dim]")
        out["b_steps"] = fitted.detach().to(torch.float16)
        kb = out["b_steps"].double()
        vb = torch.full((L, H, d), float(header[1]) / STEP_SCALE, dtype=torch.float64)
    else:
        raise ValueError(f"unknown arm {kind!r}")
    out.update(values=kb.contiguous(), values_tail=(kb * ratio).contiguous(),
               v_values=vb.contiguous(), v_values_tail=(vb * ratio).contiguous(),
               matrix=kb.float().contiguous(), matrix_tail=(kb * ratio).float().contiguous(),
               v_matrix=vb.float().contiguous(), v_matrix_tail=(vb * ratio).float().contiguous())
    return out


def steps_from_archive(archive, capture):
    """Decode-side twin of arm_steps: rebuild both step forms from the serialized fields."""
    L, H, d = len(capture["X_sel"]), capture["heads"], capture["dim"]
    header = archive["steps"]
    ratio = float(header[2]) / STEP_SCALE
    if "b_steps" in archive:
        kind, kb = "B", archive["b_steps"].double()
        if tuple(kb.shape) != (L, H, d):
            raise ValueError("b_steps shape does not match the capture")
    elif "h_steps" in archive:
        kind, kb = "H", archive["h_steps"].double().unsqueeze(-1).expand(L, H, d)
        if tuple(archive["h_steps"].shape) != (L, H):
            raise ValueError("h_steps shape does not match the capture")
    else:
        kind, kb = "A", torch.full((L, H, d), float(header[0]) / STEP_SCALE, dtype=torch.float64)
    vb = torch.full((L, H, d), float(header[1]) / STEP_SCALE, dtype=torch.float64)
    return dict(kind=kind, header=header,
                values=kb.contiguous(), values_tail=(kb * ratio).contiguous(),
                v_values=vb.contiguous(), v_values_tail=(vb * ratio).contiguous(),
                matrix=kb.float().contiguous(), matrix_tail=(kb * ratio).float().contiguous(),
                v_matrix=vb.float().contiguous(), v_matrix_tail=(vb * ratio).float().contiguous())


# ------------------------------------------------------------------ one (layer, kind) block


def _layer_stream(capture, assets, l, j, steps, want="encode"):
    """Per (layer, kind): coded-domain matrices + per-row-class coded masks and table ids.

    The coded domain starts from the capture's X fields - the parent-encoder normalized
    float32 coefficients BEFORE the KLT - so `y = X @ basis` is the mother's own `y`, not a
    re-normalization through the archival fp16 constants.  Returns per head h: dict(y [R, d]
    float32, q int16, cmask [R, d] bool, grp [R, d] uint8, step_mat [R, d] float32, pos [R]
    long).  `want='decode'` leaves q as None: the caller scatters decoded symbols into q
    before reconstruction.  The symbol order is v10's own: cmask.nonzero() row-major inside
    a head, heads in span order.
    """
    L = len(capture["X_sel"])
    body, tail = (steps["matrix"], steps["matrix_tail"]) if j == 0 else \
        (steps["v_matrix"], steps["v_matrix_tail"])
    body_v, tail_v = (steps["values"], steps["values_tail"]) if j == 0 else \
        (steps["v_values"], steps["v_values_tail"])
    dev = capture["mu"].device
    body, tail, body_v, tail_v = (x.to(dev) for x in (body, tail, body_v, tail_v))
    basis, var = assets["basis"][l, j].to(dev), assets["var"][l, j].to(dev)
    X = (capture["X_sel"] if j == 0 else capture["X_sel_v"])[l].to(dev)
    rows, head = capture["rows"][l].to(dev), capture["head"][l].to(dev)
    out = []
    off = 0
    for h in range(capture["heads"]):
        Rh = int(capture["counts"][l][h])
        a, m, b = off, off + Rh - min(capture["ntail"], Rh), off + Rh
        off = b
        if b <= a:
            out.append(dict(y=torch.zeros(0, capture["dim"], device=dev), q=None,
                            cmask=torch.zeros(0, capture["dim"], dtype=torch.bool, device=dev),
                            grp=torch.zeros(0, capture["dim"], dtype=torch.uint8, device=dev),
                            step_mat=torch.zeros(0, capture["dim"], device=dev),
                            pos=rows[a:b].long()))
            continue
        y = X[a:b] @ basis[h]
        spread = var[h].double().clamp_min(1e-24).sqrt()  # v10's _groups takes variances, ours spreads
        coded_b, grp_b = group_index(spread, body_v[l, h])
        coded_t, grp_t = group_index(spread, tail_v[l, h])
        R, d = y.shape
        cmask = torch.empty(R, d, dtype=torch.bool, device=dev)
        grp = torch.empty(R, d, dtype=torch.uint8, device=dev)
        cmask[:m - a] = coded_b
        cmask[m - a:] = coded_t
        grp[:m - a] = grp_b
        grp[m - a:] = grp_t
        step_mat = torch.empty(R, d, device=dev)
        step_mat[:m - a] = body[l, h]
        step_mat[m - a:] = tail[l, h]
        q = None
        if want == "encode":
            q = torch.round(y / step_mat).clamp_(-QCLAMP, QCLAMP)
        out.append(dict(y=y, q=q, cmask=cmask, grp=grp, step_mat=step_mat, pos=rows[a:b].long().to(dev)))
    return out


# ------------------------------------------------------------------ encode / decode


def encode_arm(capture, steps, kinds=("k",), assets=None):
    """Serialize one arm on one capture with the real tcoder; returns the archive and its bytes."""
    validate_capture(capture)
    assets = _assets_of(capture, assets)
    syms, grps = [], []
    for l in range(len(capture["X_sel"])):  # v10's stream order: layer-major, K then V per layer
        for j, kindname in enumerate(kinds):
            base = NGRP_PER_KIND * j
            for hb in _layer_stream(capture, assets, l, j, steps, want="encode"):
                if hb["q"] is None or not hb["cmask"].any():
                    continue
                syms.append(hb["q"][hb["cmask"]])
                grps.append(hb["grp"][hb["cmask"]] + base)
    rans = tcoder.encode(torch.cat(syms) if syms else torch.zeros(0, dtype=torch.int16),
                         torch.cat(grps) if grps else torch.zeros(0, dtype=torch.uint8),
                         NGRP_PER_KIND * len(kinds)) if syms else None
    L, H, d, n = len(capture["X_sel"]), capture["heads"], capture["dim"], capture["n"]
    common = dict(gate_schema=SCHEMA, arm=steps["kind"], rans=rans, steps=steps["header"],
                  mask=pack_mask(capture["mask"].reshape(L * H, n - capture["nsink"])),
                  layers=L, heads=H, dim=d, n=n, nsink=capture["nsink"], ntail=capture["ntail"],
                  unit=0)
    for key in ("h_steps", "b_steps"):
        if key in steps:
            common[key] = steps[key]
    if len(kinds) == 2:  # the v10-schema archive for the bit-exact equivalence check
        common.update(mu=capture["mu"], s=capture["s"], rn=None,
                      sink=dict(k=list(capture["sink_k"]), v=list(capture["sink_v"])))
    else:  # the gate's K-only archive: V is unchanged and comes from the parent's own stream
        common.update(mu=capture["mu"][:, 0], s=capture["s"][:, 0], sink_k=list(capture["sink_k"]))
    with io.BytesIO() as buf:
        torch.save(common, buf)
        common["bytes"] = buf.tell()
    return common


def decode_arm(archive, capture, assets=None, check=False):
    """Decode an arm archive back to the parent's cache layout: compacted rows, per-row RoPE.

    Returns dict(K=list per layer of [1, H, n, d] bfloat16, V=same or None, valid=[1, H, n] bool).
    Bit-exactly equal to `v10.KVCompressor.decompress` on the same v10-schema archive.
    """
    validate_capture(capture)
    dev = capture["mu"].device
    assets = _assets_of(capture, assets)
    steps = steps_from_archive(archive, capture)
    kinds = (0, 1) if "sink" in archive else (0,)
    streams = {}
    total_syms = 0
    for l in range(len(capture["X_sel"])):
        for j in kinds:
            streams[j, l] = _layer_stream(capture, assets, l, j, steps, want="decode")
            total_syms += int(sum(int(hb["cmask"].sum()) for hb in streams[j, l]))
    grps = [hb["grp"][hb["cmask"]] + NGRP_PER_KIND * j for l in range(len(capture["X_sel"]))
            for j in kinds for hb in streams[j, l]]
    grps = (torch.cat(grps) if grps else torch.zeros(0, dtype=torch.uint8)).to(dev)
    if archive["rans"] is None:
        sym = torch.zeros(0, dtype=torch.int16, device=dev)
    else:
        if check and int(archive["rans"]["n"]) != total_syms:
            raise ValueError("archive symbol count does not match the capture's coded columns")
        sym = tcoder.decode(archive["rans"], grps).to(dev)  # raises on a tampered step table
    at = 0
    n, d = capture["n"], capture["dim"]
    cos, sin = rope_cos_sin(n, d, dev)
    hm = hadamard(d).to(dev)
    nsink = capture["nsink"]
    out = dict(K=[], V=[] if len(kinds) == 2 else None, valid=[])
    for l in range(len(capture["X_sel"])):
        KV = {j: torch.zeros(capture["heads"], n, d, device=dev) for j in (0, 1)}
        for j in kinds:
            if len(kinds) == 2:
                sink = archive["sink"]["k" if j == 0 else "v"][l]
            elif j == 0 and "sink_k" in archive:
                sink = archive["sink_k"][l]  # the gate's K-only archive carries its own sink stream
            else:
                sink = None
            if sink is not None:
                KV[j][:, :nsink] = (sink_dequant(sink, d, dev) @ hm.T).view(nsink, capture["heads"], d) \
                    .permute(1, 0, 2)
            mu, s = capture["mu"][l, j].float(), capture["s"][l, j].float()
            for h, hb in enumerate(streams[j, l]):
                R = hb["cmask"].shape[0]
                if not R:
                    continue
                q = torch.zeros(R, d, device=dev)
                ns = int(hb["cmask"].sum())
                q[hb["cmask"]] = sym[at:at + ns].float()
                at += ns
                y = q * hb["step_mat"]
                raw = y @ assets["basis"][l, j, h].T * s[h] + mu[h]
                if j == 0:
                    pos = nsink + hb["pos"]  # rows are body-relative mask columns, like v10's rec["rows"]
                    raw = rope(raw, cos[pos, 0], sin[pos, 0])
                KV[j][h, nsink:nsink + R] = raw
        cnt = nsink + capture["counts"][l].to(dev)
        valid = torch.arange(n, device=dev)[None, :] < cnt[:, None]
        out["K"].append(KV[0][None].bfloat16())
        if len(kinds) == 2:
            out["V"].append(KV[1][None].bfloat16())
        out["valid"].append(valid[None])
    if check and at != total_syms:
        raise ValueError("symbol placement did not consume the stream")
    return out


def rebuild_v(capture, assets=None):
    """The parent-decoded V in the compacted cache layout (identical across arms, never coded).

    Per layer: zeros, the decoded sinks, then the capture's V rows compacted at nsink.. in the
    same head-major ascending order, and the prefix validity mask - v10's own V placement.
    """
    validate_capture(capture)
    n, d, dev = capture["n"], capture["dim"], capture["mu"].device
    nsink = capture["nsink"]
    hm = hadamard(d).to(dev)
    out = []
    for l in range(len(capture["X_sel"])):
        V = torch.zeros(capture["heads"], n, d, device=dev)
        V[:, :nsink] = (sink_dequant(capture["sink_v"][l], d, dev) @ hm.T) \
            .view(nsink, capture["heads"], d).permute(1, 0, 2)
        off = 0
        for h in range(capture["heads"]):
            R = int(capture["counts"][l][h])
            if R:
                V[h, nsink:nsink + R] = capture["V_dec"][l][off:off + R].to(dev).float()
            off += R
        out.append(V[None].bfloat16())
    return out


def extract_parent_v(decompressed, counts, nsink):
    """The parent-decoded V rows from v10.decompress's output, in the capture's row order.

    `decompressed` is `v10.KVCompressor.decompress`'s per-layer (K, V, valid) output.  The
    parent's V lives compacted at V[:, nsink:nsink+Rh] per head (head-major, ascending), the
    same order as mask[l].nonzero(); the per-head validity mask must equal nsink + counts at
    exactly those boundaries.  Returns per-layer [R, d] bf16 row blocks - the quantized V the
    parent actually decodes, never raw cache rows.
    """
    out = []
    for l, (V, valid) in enumerate(((d[1], d[2]) for d in decompressed)):
        per_head = valid[0].sum(-1).long().cpu()  # [H]: nsink + kept rows, prefix-shaped
        if not torch.equal(per_head, nsink + counts[l].to(per_head.device)):
            raise ValueError(f"layer {l}: the decompressed validity mask {per_head.tolist()} "
                             f"does not match nsink + counts {(nsink + counts[l]).tolist()}")
        rows = torch.cat([V[0, h, nsink:nsink + int(counts[l][h])]
                          for h in range(V.shape[1])], 0)
        out.append(rows.bfloat16() if rows.dtype != torch.bfloat16 else rows)
    return out


def freeze_capture_from_parent(kv, obj, decompressed, sigma_q, ids, digest, index, split,
                               cont=128, step_k=1.6, step_v=1.5, tailstep=0.5,
                               keep=0.20):
    """Build the schema-2 capture from the parent's real compress/decompress outputs.

    The normalized X fields are computed with v10's OWN ops, in the same order and dtype,
    on the same device as the mother's compression: `raw = K[0].float().transpose(0, 1)`,
    inverse rope with `rope_cos_sin(n, d, dev)`, then float32 `mu = raw[nsink:].mean(0)` and
    `s = (raw[nsink:] - mu).pow(2).mean((0, 2)).sqrt().clamp_min(1e-6)` over ALL non-sink
    rows - the encoder's full-precision constants, NOT the archival fp16 pair.  Because these
    are deterministic pure functions of the same tensors on the same device, X is bit-equal
    to the parent's internal normalized rows; the end-to-end regression test proves it by
    reproducing the real compress->decompress cache bit-exactly through the capture.
    `mu`/`s` stored here are the obj's fp16 ARCHIVAL constants (decoder-side only).
    `K_raw_diag` keeps the raw RoPE-removed selected rows, bf16, for diagnostics only.
    """
    import v10
    L, H = obj["layers"], obj["heads"]
    d, n, nsink, ntail = obj["dim"], obj["n"], obj["nsink"], obj["ntail"]
    nbody = n - nsink
    dev = kv[0][0].device
    mask = v10._decode_mask2(obj["mask"], L * H, nbody, ntail).view(L, H, nbody).cpu()
    counts = [mask[l].sum(1).long() for l in range(L)]
    V_dec = extract_parent_v(decompressed, counts, nsink)
    cos, sin = v10.rope_cos_sin(n, d, dev)
    X_sel, X_sel_v, K_raw_diag, rows_l, head_l = [], [], [], [], []
    for l in range(L):
        raw = [kv[l][0][0].float().transpose(0, 1), kv[l][1][0].float().transpose(0, 1)]
        raw[0] = v10.rope(raw[0], cos, sin, inverse=True)  # the mother's own de-rotation
        head, rows = mask[l].nonzero(as_tuple=True)  # nonzero of [H, nbody]: (head, position)
        Xl = []
        for j in (0, 1):
            mu = raw[j][nsink:].mean(0)  # float32, over ALL non-sink rows - encoder side
            s = (raw[j][nsink:] - mu).pow(2).mean((0, 2)).sqrt().clamp_min(1e-6)
            Xl.append(((raw[j][nsink:] - mu) / s[None, :, None]).cpu())
        X_sel.append(Xl[0][rows.long(), head.long()].contiguous())
        X_sel_v.append(Xl[1][rows.long(), head.long()].contiguous())
        K_raw_diag.append(raw[0][nsink:][rows.long(), head.long()].cpu().bfloat16())
        rows_l.append(rows.int().cpu())
        head_l.append(head.short().cpu())
    return dict(schema=SCHEMA, kind="r3b-capture", split=split, index=index,
                heads=H, dim=d, n=n, nsink=nsink, ntail=ntail, keep=keep,
                step_k=step_k, step_v=step_v, tailstep=tailstep,
                X_sel=X_sel, X_sel_v=X_sel_v, K_raw_diag=K_raw_diag, V_dec=V_dec,
                rows=rows_l, head=head_l, counts=[c.cpu() for c in counts],
                mask=mask.cpu(), mu=obj["mu"], s=obj["s"],
                sink_k=list(obj["sink"]["k"]), sink_v=list(obj["sink"]["v"]),
                sigma_q=sigma_q, ids=torch.tensor(list(ids), dtype=torch.long),
                cont=cont, ids_sha256=digest,
                source="built by freeze_capture_from_parent (parent compress/decompress outputs)")


def kl_per_position(lp_ref, lp_comp):
    """KL(reference || compressed) at each continuation position (pure, reusable, tested)."""
    p = lp_ref.softmax(-1)
    return (p * (lp_ref - lp_comp)).sum(-1)


def compare_arms(archives, capture):
    """Payload ratios of H and B against A.  H is not optional: the gate refuses without it."""
    missing = {"A", "H", "B"} - set(archives)
    if missing:
        raise ValueError(f"the gate compares A, H and B; missing {sorted(missing)}")
    a = archives["A"]["bytes"]
    return dict(payload_bytes={k: v["bytes"] for k, v in archives.items()},
                payload_ratios={k: v["bytes"] / a for k, v in archives.items()})


# ------------------------------------------------------------------ fitting (FIT captures only)


def _fit_tables(fits, assets, grid):
    """Per (capture, layer, head, column) separable-proxy distortion and surrogate rate tables.

    The distortion is the r3 logit second-moment proxy (Sigma_q from the FIT captures' own
    reference prefill, rotated to each selected row's position); the rate is a per-column order-0
    surrogate.  Both are heuristics for the grid choice only - the payload match that matters is
    always re-measured in real tcoder bytes by fit_arm's outer loop.
    """
    tables = []
    for cap in fits:
        L, H, d = len(cap["X_sel"]), cap["heads"], cap["dim"]
        dev = cap["mu"].device
        dist = torch.zeros(L, H, d, len(grid), device=dev)
        rate = torch.zeros(L, H, d, len(grid), device=dev)
        for l in range(L):
            for h in range(H):
                sel = cap["head"][l].to(dev) == h
                rows_h = cap["rows"][l][sel].long().to(dev)
                Rh = int(rows_h.numel())
                if not Rh:
                    continue
                t = min(cap["ntail"], Rh)
                body_n = Rh - t
                y = cap["X_sel"][l].to(dev)[sel] @ assets["basis"][l, 0, h].to(dev)
                v = assets["var"][l, 0, h].to(dev).double().clamp_min(1e-24).sqrt()
                # position-rotated proxy weight, exactly r3's construction on these rows;
                # rows are body-relative, RoPE angles need the absolute position
                ang = _angles(rows_h + cap["nsink"], d)
                cos, sin = ang.cos(), ang.sin()
                S = cap["sigma_q"][l, h].double()
                Sb = _pair_view(S, d)
                J = torch.tensor([[0.0, -1.0], [1.0, 0.0]], dtype=torch.float64, device=dev)
                A = cos.T @ cos
                Bc = cos.T @ sin
                C = sin.T @ cos
                Dm = sin.T @ sin
                SJ = Sb @ J
                JS = torch.einsum("ab,ibjc->iajc", J, Sb)
                Wb = (A[:, None, :, None] * Sb + Bc[:, None, :, None] * SJ
                      - C[:, None, :, None] * JS - Dm[:, None, :, None] * (JS @ J))
                W = _unpair_view(Wb, d)
                basis = assets["basis"][l, 0, h].to(dev).double()
                Gsum = torch.einsum("ic,ij,jc->c", basis, W, basis)
                s2 = float(cap["s"][l, 0, h]) ** 2
                for gi, delta in enumerate(grid):
                    st_b = torch.full((d,), float(delta), device=dev)
                    coded_b, _ = group_index(v, st_b)
                    coded_t, _ = group_index(v, st_b * (float(cap["tailstep"])))
                    q = torch.round(y / torch.cat([st_b.repeat(body_n, 1),
                                                   (st_b * cap["tailstep"]).repeat(t, 1)]))
                    dec = q * torch.cat([st_b.repeat(body_n, 1), (st_b * cap["tailstep"]).repeat(t, 1)])
                    err = torch.where(torch.cat([coded_b.repeat(body_n, 1), coded_t.repeat(t, 1)]),
                                      dec - y, -y)
                    dist[l, h, :, gi] = s2 * (Gsum.float() * (err * err).mean(0) * Rh)
                    qc = torch.where(torch.cat([coded_b.repeat(body_n, 1), coded_t.repeat(t, 1)]),
                                     q, torch.zeros_like(q))
                    rate[l, h, :, gi] = torch.where(coded_b, column_entropy_bits(qc[:body_n]) * body_n,
                                                    torch.zeros((), device=dev)) + \
                        torch.where(coded_t, column_entropy_bits(qc[body_n:]) * t,
                                    torch.zeros((), device=dev))
        tables.append((dist, rate))
    return tables


def _pair_view(S, d):
    """[d, d] -> [d/2, 2, d/2, 2] with block (i, a, j, b) = S[2a+d/2*? ...]: pair = (i, i+d/2)."""
    half = d // 2
    return S.view(2, half, 2, half).permute(1, 0, 3, 2)


def _unpair_view(Sb, d):
    half = d // 2
    return Sb.permute(1, 0, 3, 2).reshape(d, d)


def _angles(positions, d, theta=1_000_000.0):
    dev = torch.as_tensor(positions).device
    inv = theta ** (-torch.arange(0, d, 2, dtype=torch.float64, device=dev) / d)
    pos = torch.as_tensor(positions, dtype=torch.float64, device=dev)
    return pos[:, None] * inv[None, :]


def fit_arm(fits, assets, kind, grid=(0.25, 0.5, 1.0, 2.0, 4.0), tol=0.005, iters=10):
    """Fit H or B on the FIT captures only, matching A's real serialized bytes within `tol`.

    Grid-Lagrangian per column (B) or per (layer, head) (H) with the separable proxy as the
    internal heuristic; the global lambda is bisected on the actual torch.save bytes of the arm
    archives over all FIT captures against arm A's.  Returns dict(steps=..., matched=...,
    payload_bytes=..., target_bytes=..., lam=...): `matched` is False when no lambda in the
    bracket met the tolerance, and the caller must treat that as an explicit failure, never
    as a silent pass.  No KILL data is touched here.
    """
    if kind not in ("H", "B"):
        raise ValueError("fit_arm fits H or B")
    grid = torch.tensor(grid, dtype=torch.float64, device=fits[0]["mu"].device)
    tables = _fit_tables(fits, assets, grid)
    a_steps = arm_steps("A", fits[0], None)
    target = sum(encode_arm(cap, a_steps, kinds=("k",), assets=assets)["bytes"] for cap in fits)

    def steps_for(lam):
        L, H, d = tables[0][0].shape[:3]
        if kind == "B":
            obj = torch.stack([torch.stack([torch.stack([t[0][l, h] for h in range(H)])
                                            for l in range(L)]) for t in tables])
            rat = torch.stack([torch.stack([torch.stack([t[1][l, h] for h in range(H)])
                                            for l in range(L)]) for t in tables])
            idx = (obj.sum(0) + lam * rat.sum(0)).argmin(-1)  # [L, H, d] over captures-summed tables
            return arm_steps("B", fits[0], grid[idx].float())
        dist = sum(t[0] for t in tables).sum(2)  # [L, H, G] over columns
        rate = sum(t[1] for t in tables).sum(2)
        idx = (dist + lam * rate).argmin(-1)  # [L, H]
        st = grid[idx].float()
        return arm_steps("H", fits[0], st)

    def bytes_for(lam):
        return sum(encode_arm(cap, steps_for(lam), kinds=("k",), assets=assets)["bytes"] for cap in fits)

    lo, hi = 1e-9, 1e9
    best = None
    for _ in range(iters):
        lam = math.sqrt(lo * hi)
        got = bytes_for(lam)
        if best is None or abs(got - target) < abs(best[1] - target):
            best = (lam, got, steps_for(lam))
        if abs(got - target) <= tol * target:
            return dict(steps=steps_for(lam), matched=True, payload_bytes=got,
                        target_bytes=target, lam=lam)
        if got > target:
            lo = lam
        else:
            hi = lam
    return dict(steps=best[2], matched=False, payload_bytes=best[1],
                target_bytes=target, lam=best[0])


# ------------------------------------------------------------------ v10 equivalence


def v10_decompress_equivalence(archive, capture, assets=None):
    """Run the REAL unmodified v10.decompress on a v10-schema archive; returns its per-layer output.

    The bare instance carries exactly the attributes a real compress() would have set from the
    same assets; decompress itself is v10's own code, untouched.  Used by the unit test to prove
    decode_arm is bit-exact against the parent's decoder.
    """
    if "sink" not in archive:
        raise ValueError("equivalence needs the two-kind v10-schema archive")
    assets = _assets_of(capture, assets)
    dev = capture["mu"].device
    bare = object.__new__(v10.KVCompressor)
    bare.unit = "head"
    bare.mult = None
    bare.norm = ("0", "0")
    bare.tiers = None
    bare.pred = None
    bare.ctx_pred = False
    bare.int_pred = False
    bare.lossless_pred = False
    bare.ctx_freq = None
    bare.ctx_passes = 1
    bare.shrink = 0.0
    bare.rownorm = False
    bare.log = None
    bare.seen = {}
    bare.q = torch.zeros(len(capture["X_sel"]), 2, capture["heads"], capture["dim"], capture["dim"],
                         dtype=torch.int8)
    bare.var = assets["var"]
    bare._on = dev
    bare._B = assets["basis"]  # what orthonormal() would have produced for these assets
    bare._V = assets["var"].to(dev).float()
    c = {k: v for k, v in archive.items() if k not in ("gate_schema", "arm", "bytes")}
    return v10.KVCompressor.decompress(bare, c)
