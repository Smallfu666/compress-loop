"""r3 probe: K per-coordinate step allocation in v10's actual coded domain (CPU-only, analytic).

Question (see ../notes/r3_k_allocation_prereg.md, committed before this ran)
---------------------------------------------------------------------------
v10 codes K as: post-RoPE key -> inverse RoPE -> per-head center / RMS scale -> per-(layer,head)
orthogonal basis -> one uniform step per row class (body, tail = body x KVH_TAILSTEP) -> round ->
rANS with one frequency table per half-octave of (fitted column spread / step), columns whose
spread sits far below the step not coded at all.  Can a **per-coordinate step vector**
Delta[l, h, c], chosen from the K logit-weight proxy W(p) = R(p)' Sigma_q[l, h] R(p) and the
actual coded-domain statistics, beat that uniform step at equal *accounted* K payload
(symbol entropy + all new metadata)?

What is measured
----------------
- Ceiling: with per-coordinate distortion weight g_c = s^2 (Gsum_b + 0.25 Gsum_t) (Gsum = row-summed
  diag(B' Wbar B), Wbar = sum_p R(p)' Sigma_q R(p) over the class's row positions) the high-rate
  matched-rate distortion ratio of uniform vs optimal per-coordinate steps is AM(g)/GM(g), which
  decomposes into a between-layer factor (what per-layer multipliers already harvest) and a
  within-layer factor (only per-coordinate steps can harvest).  Gate: pooled AM/GM < 1.15 => stop.
- Realised measurement: v10's quantisation semantics (round-half-to-even, +-32767 clamp,
  spread-based column drop and half-octave table grouping from v10's _groups, separate body/tail
  streams), rate = order-0 empirical entropy pooled per (layer, class, group) over the 8 heads,
  distortion = the exact realised-error quadratic form sum_r delta_r' W(p_r) delta_r (no
  separability approximation; the separable search model is reported next to it).  Arms:
  A uniform (shipped 1.6/0.8 and code default 0.5/0.25), B per-coordinate (grid-Lagrangian
  allocation), C per-layer-uniform proxy-optimal.

What this is NOT
----------------
Sigma_q is a logit second-moment proxy, not output/task sensitivity: the attention probability on
the perturbed key, the value energy under p^2, softmax renormalisation and downstream layers are
all absent.  Queries are averaged over all tokens (generic attention).  One public WikiText train
capture, all rows kept (no KVzap mask), basis re-fitted on the capture (not the shipped assets).
No P95, no benchmark, no model forward.  gpu_su = 0, dev_eval_used = false.

Usage
-----
    python kvhack/solutions/r3_k_allocation_probe.py \
        --metric <controller>/r1c-metric/metric.pt \
        --manifest <controller>/r1c-metric/output.json \
        --capture <captured>/generic4k.pt --out r3_k_allocation.json
"""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import torch

# ---------------------------------------------------------------- pinned inputs

METRIC_SHA = "c6dacc4d6ecbec333485d144aface19c1b15cb2e27844f974bcd0fd9cfcf49e8"
MANIFEST_SHA = "eabcc8871dd395fec07c1d0443c4f11031669640af831eb2676cc3f2c05c55b7"
CAPTURE_SHA = "777f947bdb7cdb3745c79714ca14ec8edb2521e042ebd582bb1787993e6d00d0"

# v10's own constants (solutions/v10.py at the base commit); fidelity is pinned by the unit tests.
THETA = 1_000_000.0
SINK = 4
TAIL = 128
TAILSTEP = 0.5
BIN_LO, BIN_HI = -4, 20
QCLAMP = 32767

SHIPPED_STEP_K = 1.6  # the c2x pack line's KVH_STEP_K (tools/loop_c29.sh)
DEFAULT_STEP_K = 0.5  # solutions/v10.py code default

LAYERS, KV_HEADS, HEAD_DIM = 36, 8, 128
PAIRS = HEAD_DIM // 2

GRID_LO, GRID_HI, GRID_N = -3.0, 7.0, 40  # log2 step range, head-RMS units
SUBSAMPLE = 3  # the search quantises every 3rd body row
META_BYTES_B = LAYERS * KV_HEADS * HEAD_DIM * 2  # fp16 step table, K only
META_BYTES_C = LAYERS * 4  # 36 fp32 per-layer steps
MATCH_TOL = 0.005  # matched payload within 0.5 %


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ------------------------------------------------------------------ RoPE machinery


def inv_freq(dim=HEAD_DIM, theta=THETA):
    return theta ** (-torch.arange(0, dim, 2, dtype=torch.float64) / dim)


def angles(positions, dim=HEAD_DIM, theta=THETA):
    """[rows] int positions -> [rows, dim/2] rotation angles (rotate_half convention)."""
    pos = torch.as_tensor(positions, dtype=torch.float64)
    return pos[:, None] * inv_freq(dim, theta)[None, :]


def rope_rows(x, cos, sin, inverse=False):
    """rotate_half RoPE on x [rows, dim] with per-row cos/sin [rows, dim/2] (v10's convention)."""
    half = x.shape[-1] // 2
    a, b = x[..., :half], x[..., half:]
    if inverse:  # undo x -> x*cos + rotate_half(x)*sin
        return torch.cat([a * cos + b * sin, b * cos - a * sin], -1)
    return torch.cat([a * cos - b * sin, b * cos + a * sin], -1)


def pair_view(S):
    """[128, 128] -> [64, 2, 64, 2] with block (i, a, j, b) = S[64a + i, 64b + j]; pair = (i, i+64)."""
    return S.view(2, PAIRS, 2, PAIRS).permute(1, 0, 3, 2)


def unpair_view(Sb):
    return Sb.permute(1, 0, 3, 2).reshape(HEAD_DIM, HEAD_DIM)


def rotation_coeffs(positions):
    """The four [64, 64] sums over rows of cos/sin angle products, shared by every (layer, head).

    Wbar = sum_p R(p)' S R(p) has pair-block (i, j) = A*S + B*(S@J) + C*(J@S) + D*(J@S@J) with
    J = [[0, -1], [1, 0]]; verified against brute force by the unit tests and a probe self-check.
    """
    ang = angles(positions)
    c, s = ang.cos(), ang.sin()
    return c.T @ c, c.T @ s, s.T @ c, s.T @ s


_J2 = torch.tensor([[0.0, -1.0], [1.0, 0.0]], dtype=torch.float64)


def position_sum_weight(S, coeffs):
    """Wbar = sum_p R(p)' S R(p) for the position set that produced `coeffs`. S: [128, 128].

    Block (i, j) = A*S + B*(S@J) - C*(J@S) - D*(J@S@J): R_i' = c_i I - s_i J, R_j = c_j I + s_j J.
    """
    A, B, C, D = coeffs
    Sb = pair_view(S.double())
    SJ = Sb @ _J2
    JS = torch.einsum("ab,ibjc->iajc", _J2, Sb)
    JSJ = JS @ _J2
    Wb = (A[:, None, :, None] * Sb + B[:, None, :, None] * SJ
          - C[:, None, :, None] * JS - D[:, None, :, None] * JSJ)
    return unpair_view(Wb)


def brute_position_sum_weight(S, positions):
    """Direct sum_p R(p)' S R(p); rope_rows(I) is R(p)^T (it rotates rows), so a term is Rp @ S @ Rp.T."""
    ang = angles(positions)
    cos, sin = ang.cos(), ang.sin()
    out = torch.zeros(HEAD_DIM, HEAD_DIM, dtype=torch.float64)
    ident = torch.eye(HEAD_DIM, dtype=torch.float64)
    for r in range(len(positions)):
        Rp = rope_rows(ident, cos[r][None].expand(HEAD_DIM, -1), sin[r][None].expand(HEAD_DIM, -1))
        out += Rp @ S.double() @ Rp.T
    return out


# ------------------------------------------------------------------ v10 quantiser pieces


def group_index(v, step):
    """v10's _groups K-side rule for one head's column spreads `v` and a step (scalar or [cols]).

    Returns (coded [cols] bool, group [cols] int in [0, 24]).  A column is coded iff
    round(2*log2(v/step)) >= -4; its table id is that value clamped to [-4, 20] then shifted.
    """
    ratio = v.double() / torch.as_tensor(step, dtype=torch.float64)
    b = (2 * ratio.clamp_min(1e-24).log2()).round().long()
    return b >= BIN_LO, (b.clamp(BIN_LO, BIN_HI) - BIN_LO)


def quantize(y, step):
    """v10's KVH_RND=0.5 path: round-half-to-even at `step` (per column), clamp +-32767."""
    q = torch.round(y / step)
    return q.clamp_(-QCLAMP, QCLAMP)


def entropy_bits(symbols):
    """Order-0 empirical entropy in bits of an integer tensor (exact, via unique/counts)."""
    if symbols.numel() == 0:
        return 0.0
    counts = torch.unique(symbols, return_counts=True)[1].double()
    p = counts / counts.sum()
    return float(-(p * p.log2()).sum())


def column_entropy_bits(q, lo=-256, hi=256):
    """Fast per-column H0 of an integer matrix [rows, cols] for the grid search (clamped bins)."""
    rows, cols = q.shape
    qc = q.long().clamp_(lo, hi) - lo
    idx = (qc * cols + torch.arange(cols)).reshape(-1)
    hist = torch.bincount(idx, minlength=(hi - lo + 1) * cols).reshape(-1, cols).double()
    p = hist / rows
    return torch.where(hist > 0, -p * p.clamp_min(1e-300).log2(), torch.zeros_like(hist)).sum(0)


# ------------------------------------------------------------------ coded domain per unit


class Unit:
    """One (layer, kv-head) K block in v10's coded domain, plus its proxy weights.

    `cos_all`/`sin_all` are the shared [coded rows, 64] rotation tables for positions SINK..n-1
    (every unit sees the same positions: the capture keeps all rows).
    """

    def __init__(self, K_rows, sigma_q, coeff_b, coeff_t, cos_all, sin_all):
        n = K_rows.shape[0]  # tokens; row index = position
        ang = angles(torch.arange(n))
        base = rope_rows(K_rows.double(), ang.cos(), ang.sin(), inverse=True)  # RoPE removed
        body_rows = n - TAIL  # first body_rows tokens are body, rest tail (SINK rows already separate)
        x_all = base[SINK:]  # [4092, 128], positions SINK..n-1
        self.mu = x_all.mean(0)
        centred = x_all - self.mu
        self.s = float(centred.pow(2).mean().sqrt().clamp_min(1e-6))  # v10: one RMS per head
        x = centred / self.s
        cov = (x.T @ x) / x.shape[0]
        evals, evecs = torch.linalg.eigh(cov)
        order = torch.argsort(evals, descending=True)
        self.B = evecs[:, order].contiguous()  # KLT basis, descending variance
        self.lam = evals[order].clamp_min(0)
        self.v = self.lam.sqrt()  # column spreads (actual; the shipped assets fit theirs on other text)
        self.y = x @ self.B  # [4092, 128] coded domain, rows in position order
        self.y_b, self.y_t = self.y[:body_rows - SINK], self.y[body_rows - SINK:]
        self.n_b, self.n_t = self.y_b.shape[0], self.y_t.shape[0]
        Wb = position_sum_weight(sigma_q, coeff_b)  # sum over body positions
        Wt = position_sum_weight(sigma_q, coeff_t)  # sum over tail positions
        # diag(B' W B): the weight of coded coordinate c is (B' W B)_{cc}, with y = x @ B
        self.Gsum_b = torch.einsum("ic,ij,jc->c", self.B, Wb, self.B)
        self.Gsum_t = torch.einsum("ic,ij,jc->c", self.B, Wt, self.B)
        self.g = self.s ** 2 * (self.Gsum_b + 0.25 * self.Gsum_t)  # effective per-coordinate weight
        evals_q, evecs_q = torch.linalg.eigh(sigma_q.double())
        self.Mq = evecs_q * evals_q.clamp_min(0).sqrt()  # Sigma_q = Mq Mq'; contribution = |u @ Mq|^2
        self.cos_all, self.sin_all = cos_all, sin_all

    def exact_distortion(self, err):
        """err: [4092, 128] realised coded-domain error (decode - y). Returns sum_r delta' W(p_r) delta."""
        delta = err @ self.B.T * self.s  # base-domain error
        u = rope_rows(delta, self.cos_all, self.sin_all)  # post-RoPE error at each row's position
        v = u @ self.Mq
        return float((v * v).sum())


def realized_err(y, step_vec, v):
    """Quantise y at per-column steps; decode = q*step on coded columns, 0 on dropped ones.

    Returns (err [rows, cols], coded [cols], group [cols]).
    """
    coded, group = group_index(v, step_vec)
    q = quantize(y, step_vec)
    dec = q * step_vec
    err = torch.where(coded, dec - y, -y)
    return err, coded, group


# ------------------------------------------------------------------ search tables


def build_search_tables(unit, grid, sub_rows):
    """dist[c, g], rate[c, g] per column over the step grid, on the search row subsample.

    dist is the separable proxy model s^2 (Gsum_b * meanerr_b^2 + Gsum_t * meanerr_t^2), with
    Gsum already a sum over rows, so meanerr^2 is a per-row mean, NOT rescaled by row counts;
    rate is per-column order-0 entropy at full row counts (the subsample only shapes histograms).
    """
    yb, yt = unit.y_b[sub_rows], unit.y_t
    dist = torch.zeros(HEAD_DIM, len(grid))
    rate = torch.zeros(HEAD_DIM, len(grid))
    for gi, delta in enumerate(grid):
        st_b = torch.full((HEAD_DIM,), float(delta), dtype=torch.float64)
        err_b, coded_b, _ = realized_err(yb, st_b, unit.v)
        err_t, coded_t, _ = realized_err(yt, st_b * TAILSTEP, unit.v)
        mb = (err_b * err_b).mean(0)
        mt = (err_t * err_t).mean(0)
        dist[:, gi] = unit.s ** 2 * (unit.Gsum_b * mb + unit.Gsum_t * mt)
        q_b = torch.where(coded_b, quantize(yb, st_b), torch.zeros_like(yb))
        q_t = torch.where(coded_t, quantize(yt, st_b * TAILSTEP), torch.zeros_like(yt))
        rate[:, gi] = (coded_b * column_entropy_bits(q_b) * unit.n_b
                       + coded_t * column_entropy_bits(q_t) * unit.n_t)
    return dist, rate


def arm_a_search_dist(unit, step, sub_rows):
    """Arm A's separable search distortion at a fixed uniform step (matched-distortion bisection)."""
    yb, yt = unit.y_b[sub_rows], unit.y_t
    st_b = torch.full((HEAD_DIM,), float(step), dtype=torch.float64)
    err_b, _, _ = realized_err(yb, st_b, unit.v)
    err_t, _, _ = realized_err(yt, st_b * TAILSTEP, unit.v)
    return float((unit.s ** 2 * (unit.Gsum_b * (err_b * err_b).mean(0)
                                 + unit.Gsum_t * (err_t * err_t).mean(0))).sum())


# ------------------------------------------------------------------ final measurement


def measure(units, steps, parts=("payload", "distortion")):
    """Final accounting for one arm.  steps: [layers, heads, 128] body steps (tail = body*TAILSTEP).

    payload = order-0 entropy pooled per (layer, class, half-octave group) over the layer's 8
    heads, body and tail as separate streams (v10's table units).  distortion = the exact realised
    quadratic form.  Both computed on full rows; no subsampling, no separability approximation.
    """
    out = dict(payload_bits=0.0, distortion=0.0, distortion_separable=0.0, per_layer=[])
    for l in range(LAYERS):
        layer_bits, layer_dist, layer_sep = 0.0, 0.0, 0.0
        if "payload" in parts:
            for cls, tail in ((0, 1.0), (1, TAILSTEP)):
                groups = {}
                for h in range(KV_HEADS):
                    u = units[l][h]
                    step_vec = steps[l, h].double() * tail
                    y = u.y_b if cls == 0 else u.y_t
                    coded, group = group_index(u.v, step_vec)
                    q = quantize(y, step_vec).long()
                    for gid in group[coded].unique().tolist():
                        cols = (group == gid) & coded
                        groups.setdefault(int(gid), []).append(q[:, cols].reshape(-1))
                for parts_ in groups.values():
                    syms = torch.cat(parts_)
                    if syms.numel():
                        layer_bits += entropy_bits(syms) * syms.numel()
        if "distortion" in parts:
            for h in range(KV_HEADS):
                u = units[l][h]
                st_b = steps[l, h].double()
                err_b, _, _ = realized_err(u.y_b, st_b, u.v)
                err_t, _, _ = realized_err(u.y_t, st_b * TAILSTEP, u.v)
                err = torch.cat([err_b, err_t], 0)
                layer_dist += u.exact_distortion(err)
                layer_sep += float((u.s ** 2 * (u.Gsum_b * (err_b * err_b).mean(0)
                                                + u.Gsum_t * (err_t * err_t).mean(0))).sum())
        out["payload_bits"] += layer_bits
        out["distortion"] += layer_dist
        out["distortion_separable"] += layer_sep
        out["per_layer"].append(dict(layer=l, payload_bits=layer_bits, distortion=layer_dist))
    return out


def steps_from_grid(dist_all, rate_all, lam, grid):
    """Per-column argmin_g (dist + lam*rate) over the grid; returns the step matrix [L, H, 128]."""
    idx = (dist_all + lam * rate_all).argmin(-1)  # [units, 128]
    return grid[idx].view(LAYERS, KV_HEADS, HEAD_DIM)


def steps_layer_from_grid(dist_ll, rate_ll, lam, grid):
    """Per-layer uniform argmin_g over the grid (the per-layer control); returns [L, H, 128]."""
    idx = (dist_ll + lam * rate_ll).argmin(-1)  # [layers]
    st = grid[idx]  # [layers]
    return st[:, None, None].expand(LAYERS, KV_HEADS, HEAD_DIM).contiguous()


# ------------------------------------------------------------------ main


def load_inputs(metric_path, manifest_path, capture_path):
    for path, want in ((metric_path, METRIC_SHA), (manifest_path, MANIFEST_SHA),
                       (capture_path, CAPTURE_SHA)):
        got = file_sha256(path)
        if got != want:
            raise SystemExit(f"{path} is {got}, expected {want}: refusing to analyse")
    manifest = json.loads(Path(manifest_path).read_text())
    if manifest["sha256"]["metric_pt"] != METRIC_SHA:
        raise SystemExit("manifest's metric_pt hash does not match the pinned metric.pt")
    metric = torch.load(metric_path, map_location="cpu", weights_only=True)
    sq = metric["sigma_q"]
    if tuple(sq.shape) != (LAYERS, KV_HEADS, HEAD_DIM, HEAD_DIM):
        raise SystemExit(f"sigma_q has shape {tuple(sq.shape)}")
    if not torch.isfinite(sq).all():
        raise SystemExit("sigma_q is not finite")
    if float((sq - sq.transpose(-1, -2)).abs().max()) > 1e-4 * float(sq.diagonal(dim1=-2, dim2=-1).abs().mean()):
        raise SystemExit("sigma_q is not symmetric")
    cap = torch.load(capture_path, map_location="cpu", weights_only=True)
    if cap.get("kind") != "captured-bf16-kv" or len(cap["layers"]) != LAYERS:
        raise SystemExit("capture is not the pinned 36-layer captured-bf16-kv file")
    if cap["layers"][0][0].shape[-1] != HEAD_DIM or cap["layers"][0][0].shape[1] != KV_HEADS:
        raise SystemExit("capture geometry mismatch")
    return sq, cap, manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--metric", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--capture", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-ceiling-gate", action="store_true",
                    help="run the full measurement even if the AM/GM ceiling gate fails")
    a = ap.parse_args(argv)
    t0 = time.monotonic()

    sq, cap, manifest = load_inputs(a.metric, a.manifest, a.capture)
    n_tokens = cap["layers"][0][0].shape[2]
    body_rows = n_tokens - TAIL
    pos_b = torch.arange(SINK, body_rows)
    pos_t = torch.arange(body_rows, n_tokens)
    coeff_b = rotation_coeffs(pos_b)
    coeff_t = rotation_coeffs(pos_t)
    ang_all = angles(torch.arange(SINK, n_tokens))
    cos_all, sin_all = ang_all.cos(), ang_all.sin()

    # self-check: the coefficient assembly equals the brute-force rotation sum
    rng = torch.Generator().manual_seed(0)
    S_test = torch.randn(HEAD_DIM, HEAD_DIM, generator=rng)
    S_test = S_test @ S_test.T
    sub_pos = pos_b[torch.randperm(len(pos_b), generator=rng)[:37]]
    brute = brute_position_sum_weight(S_test, sub_pos)
    fast = position_sum_weight(S_test, rotation_coeffs(sub_pos))
    rel = float((brute - fast).norm() / brute.norm())
    if rel > 1e-10:
        raise SystemExit(f"rotation-coefficient assembly self-check failed: rel err {rel:.2e}")

    units = []
    for l in range(LAYERS):
        K = cap["layers"][l][0][0].float().transpose(0, 1)  # [tokens, heads, 128], post-RoPE
        units.append([Unit(K[:, h, :], sq[l, h], coeff_b, coeff_t, cos_all, sin_all)
                      for h in range(KV_HEADS)])
    t_units = time.monotonic()

    # ---------------- ceiling (the first cheap falsifier) ----------------
    g_all = torch.stack([torch.stack([u.g for u in layer]) for layer in units])  # [36, 8, 128]
    g_flat = g_all.reshape(-1).clamp_min(1e-300)
    am, gm = float(g_flat.mean()), float(g_flat.log().mean().exp())
    per_head_ratio = g_all.mean(-1) / g_all.clamp_min(1e-300).log().mean(-1).exp()
    layer_mean = g_all.mean((1, 2))  # [36]
    layer_gm = layer_mean.clamp_min(1e-300).log().mean().exp()
    between = float(layer_mean.mean() / layer_gm)
    within = float(layer_gm / gm)
    ceiling = dict(
        pooled_am_over_gm=am / gm,
        between_layer_factor=between,
        within_layer_factor=within,
        per_head_am_over_gm_median=float(per_head_ratio.median()),
        per_head_am_over_gm_p10=float(torch.quantile(per_head_ratio.flatten(), 0.1)),
        per_head_am_over_gm_p90=float(torch.quantile(per_head_ratio.flatten(), 0.9)),
        per_head_am_over_gm_max=float(per_head_ratio.max()),
        gate_15pct=am / gm >= 1.15,
        gate_within_15pct=within >= 1.15,
    )
    if not ceiling["gate_15pct"] and not a.skip_ceiling_gate:
        out = dict(probe="r3_k_allocation", status="stopped_at_ceiling_gate", ceiling=ceiling,
                   inputs=dict(metric_sha256=METRIC_SHA, manifest_sha256=MANIFEST_SHA,
                               capture_sha256=CAPTURE_SHA,
                               model_revision=manifest["input"]["model_revision"]),
                   meta_bytes=META_BYTES_B, gpu_su=0.0, dev_eval_used=False,
                   wall_s=round(time.monotonic() - t0, 1))
        Path(a.out).write_text(json.dumps(out, indent=2))
        print(json.dumps(out, indent=2))
        return 0

    # ---------------- grid search tables ----------------
    grid = torch.logspace(GRID_LO, GRID_HI, GRID_N, base=2.0)
    sub_rows = torch.arange(0, body_rows - SINK, SUBSAMPLE)
    dist_all = torch.zeros(LAYERS * KV_HEADS, HEAD_DIM, GRID_N)
    rate_all = torch.zeros(LAYERS * KV_HEADS, HEAD_DIM, GRID_N)
    dA_search = 0.0
    for l in range(LAYERS):
        for h in range(KV_HEADS):
            i = l * KV_HEADS + h
            dist_all[i], rate_all[i] = build_search_tables(units[l][h], grid, sub_rows)
            dA_search += arm_a_search_dist(units[l][h], SHIPPED_STEP_K, sub_rows)
    dist_ll = dist_all.view(LAYERS, KV_HEADS, HEAD_DIM, GRID_N).sum((1, 2))  # [36, G]
    rate_ll = rate_all.view(LAYERS, KV_HEADS, HEAD_DIM, GRID_N).sum((1, 2))
    t_search = time.monotonic()

    # ---------------- Arm A (uniform controls) ----------------
    steps_A = torch.full((LAYERS, KV_HEADS, HEAD_DIM), float(SHIPPED_STEP_K), dtype=torch.float64)
    mA = measure(units, steps_A)
    steps_A2 = torch.full((LAYERS, KV_HEADS, HEAD_DIM), float(DEFAULT_STEP_K), dtype=torch.float64)
    mA2 = measure(units, steps_A2)
    target_bits = mA["payload_bits"]
    t_armA = time.monotonic()

    # ---------------- Arm B: per-coordinate, matched accounted payload ----------------
    # seed lam on the search rate, then bisect on the final accounting (payload only)
    def search_rate(lam):
        idx = (dist_all + lam * rate_all).argmin(-1)
        return float(rate_all.gather(-1, idx[..., None]).squeeze(-1).sum())

    lo, hi = 1e-12, 1e12
    for _ in range(60):
        mid = math.sqrt(lo * hi)
        if search_rate(mid) > target_bits - META_BYTES_B * 8:
            lo = mid
        else:
            hi = mid
    lam_lo, lam_hi = math.sqrt(lo * hi) / 30, math.sqrt(lo * hi) * 30
    mB = None
    for _ in range(10):
        lam = math.sqrt(lam_lo * lam_hi)
        m = measure(units, steps_from_grid(dist_all, rate_all, lam, grid), parts=("payload",))
        bits = m["payload_bits"] + META_BYTES_B * 8
        if abs(bits - target_bits) <= 0.003 * target_bits:
            mB = (lam, m, bits)
            break
        if bits > target_bits:
            lam_lo = lam
        else:
            lam_hi = lam
    if mB is None:  # land on the closest side and record the residual
        lam = math.sqrt(lam_lo * lam_hi)
        m = measure(units, steps_from_grid(dist_all, rate_all, lam, grid), parts=("payload",))
        mB = (lam, m, m["payload_bits"] + META_BYTES_B * 8)
    lam_B = mB[0]
    mB_full = measure(units, steps_from_grid(dist_all, rate_all, lam_B, grid))
    t_armB = time.monotonic()

    # ---------------- Arm B at matched distortion: payload at D_B ~ D_A ----------------
    def search_dist(lam):
        idx = (dist_all + lam * rate_all).argmin(-1)
        return float(dist_all.gather(-1, idx[..., None]).squeeze(-1).sum())

    lo, hi = 1e-12, 1e12
    for _ in range(60):
        mid = math.sqrt(lo * hi)
        if search_dist(mid) < dA_search:  # too fine: coarsen -> larger lam
            lo = mid
        else:
            hi = mid
    lam_d = math.sqrt(lo * hi)
    # small bisection on the exact realised distortion: land D_B in [0.99, 1.01] D_A
    dlo, dhi = lam_d / 10, lam_d * 10
    mBd = None
    for _ in range(6):
        lam_d = math.sqrt(dlo * dhi)
        m = measure(units, steps_from_grid(dist_all, rate_all, lam_d, grid), parts=("distortion",))
        if m["distortion"] > 1.01 * mA["distortion"]:
            dhi = lam_d  # too much distortion: finer steps
        elif m["distortion"] < 0.99 * mA["distortion"]:
            dlo = lam_d  # too little distortion: coarser steps
        else:
            mBd = (lam_d, m)
            break
    if mBd is None:
        mBd = (lam_d, m)
    mBd_full = measure(units, steps_from_grid(dist_all, rate_all, mBd[0], grid), parts=("payload",))
    t_armBd = time.monotonic()

    # ---------------- Arm C: per-layer uniform, proxy-optimal, matched payload ----------------
    def search_rate_l(lam):
        idx = (dist_ll + lam * rate_ll).argmin(-1)
        return float(rate_ll.gather(-1, idx[:, None]).squeeze(-1).sum())

    lo, hi = 1e-12, 1e12
    for _ in range(60):
        mid = math.sqrt(lo * hi)
        if search_rate_l(mid) > target_bits - META_BYTES_C * 8:
            lo = mid
        else:
            hi = mid
    lam_lo, lam_hi = math.sqrt(lo * hi) / 50, math.sqrt(lo * hi) * 50
    mC = None
    for _ in range(14):
        lam_c = math.sqrt(lam_lo * lam_hi)
        m = measure(units, steps_layer_from_grid(dist_ll, rate_ll, lam_c, grid), parts=("payload",))
        bits = m["payload_bits"] + META_BYTES_C * 8
        if abs(bits - target_bits) <= 0.003 * target_bits:
            mC = (lam_c, m, bits)
            break
        if bits > target_bits:
            lam_lo = lam_c
        else:
            lam_hi = lam_c
    if mC is None:
        lam_c = math.sqrt(lam_lo * lam_hi)
        m = measure(units, steps_layer_from_grid(dist_ll, rate_ll, lam_c, grid), parts=("payload",))
        mC = (lam_c, m, m["payload_bits"] + META_BYTES_C * 8)
    mC_full = measure(units, steps_layer_from_grid(dist_ll, rate_ll, mC[0], grid))
    t_armC = time.monotonic()

    per_layer_B, per_layer_C = [], []
    for eA, eB, eC in zip(mA["per_layer"], mB_full["per_layer"], mC_full["per_layer"]):
        per_layer_B.append(dict(layer=eA["layer"],
                                payload_ratio=eB["payload_bits"] / eA["payload_bits"],
                                distortion_ratio=eB["distortion"] / eA["distortion"]))
        per_layer_C.append(dict(layer=eA["layer"],
                                distortion_ratio=eC["distortion"] / eA["distortion"]))

    dist_ratio = mB_full["distortion"] / mA["distortion"]
    payload_ratio = mB[2] / target_bits
    dist_ratio_d = mBd[1]["distortion"] / mA["distortion"]
    payload_ratio_d = (mBd_full["payload_bits"] + META_BYTES_B * 8) / target_bits
    ratios_B = [e["distortion_ratio"] for e in per_layer_B]
    out = dict(
        probe="r3_k_allocation",
        status="complete",
        inputs=dict(metric_sha256=METRIC_SHA, manifest_sha256=MANIFEST_SHA,
                    capture_sha256=CAPTURE_SHA,
                    model_revision=manifest["input"]["model_revision"],
                    tokens=n_tokens, rows_body=int(body_rows - SINK), rows_tail=TAIL,
                    keep="all captured rows (no KVzap mask in a CPU-only probe)"),
        ceiling=ceiling,
        arms=dict(
            A_shipped=dict(step=SHIPPED_STEP_K, tail_step=SHIPPED_STEP_K * TAILSTEP,
                           payload_bytes=mA["payload_bits"] / 8, distortion=mA["distortion"],
                           distortion_separable=mA["distortion_separable"]),
            A_default=dict(step=DEFAULT_STEP_K, tail_step=DEFAULT_STEP_K * TAILSTEP,
                           payload_bytes=mA2["payload_bits"] / 8, distortion=mA2["distortion"]),
            B_matched_payload=dict(
                lambda_lagrangian=lam_B, payload_bytes_incl_meta=mB[2] / 8,
                payload_ratio=payload_ratio, distortion=mB_full["distortion"],
                distortion_ratio_pooled=dist_ratio,
                distortion_separable=mB_full["distortion_separable"],
                per_layer=per_layer_B,
                per_layer_distortion_ratio_median=sorted(ratios_B)[len(ratios_B) // 2],
                per_layer_distortion_ratio_min=min(ratios_B), per_layer_distortion_ratio_max=max(ratios_B),
                layers_with_ratio_le_085=sum(r <= 0.85 for r in ratios_B),
                layers_with_ratio_le_1_0=sum(r <= 1.0 for r in ratios_B)),
            B_matched_distortion=dict(
                lambda_lagrangian=mBd[0], payload_ratio=payload_ratio_d,
                distortion_ratio_pooled=dist_ratio_d),
            C_perlayer_proxy_optimal=dict(
                lambda_lagrangian=mC[0], payload_bytes_incl_meta=mC[2] / 8,
                payload_ratio=mC[2] / target_bits,
                distortion_ratio_pooled=mC_full["distortion"] / mA["distortion"],
                per_layer=per_layer_C),
        ),
        thresholds=dict(
            fifteen_pct_proxy_reduction=bool(dist_ratio <= 0.85 and abs(payload_ratio - 1.0) <= MATCH_TOL + 0.005),
            ten_pct_payload_reduction=bool(payload_ratio_d <= 0.90 and dist_ratio_d <= 1.01),
        ),
        meta_bytes=dict(B_fp16_step_table=META_BYTES_B, C_per_layer=META_BYTES_C),
        separable_vs_exact=dict(
            A_sep_over_exact=mA["distortion_separable"] / mA["distortion"],
            B_sep_over_exact=mB_full["distortion_separable"] / mB_full["distortion"]),
        timings=dict(units_s=round(t_units - t0, 1), search_s=round(t_search - t_units, 1),
                     armA_s=round(t_armA - t_search, 1), armB_s=round(t_armB - t_armA, 1),
                     armBd_s=round(t_armBd - t_armB, 1), armC_s=round(t_armC - t_armBd, 1),
                     total_s=round(time.monotonic() - t0, 1)),
        gpu_su=0.0, dev_eval_used=False,
    )
    Path(a.out).write_text(json.dumps(out, indent=2))
    summary = dict(k for k in out.items() if k[0] != "arms")
    print(json.dumps(dict(summary, arms={k: {kk: vv for kk, vv in v.items() if kk != "per_layer"}
                                         for k, v in out["arms"].items()}), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
