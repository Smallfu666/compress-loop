"""Cross-layer conditional redundancy probe for the h20c KLT coefficients.

Question: after h20c has quantized layer l's K/V into KLT coefficients, how much of layer l+1's original
KLT coefficients can one fixed linear map recover?  For every (transition l -> l+1, kind K/V, head) fit
``Y ~= X @ W`` by ridge, where

* ``Y`` is layer l+1's coefficient the codec would have quantized: ``((x - mu) / s) @ B`` with layer l+1's
  stored per-head mean/scale and its fixed 128x128 basis, at the target layer's selected token positions;
* ``X`` is layer l's coefficient *as the decoder will have it*: the rANS symbols reconstructed at the stored
  step, the column mask applied and the shrink applied, then projected back into the KLT domain.  The probe
  also fits and scores a ``clean`` variant that uses layer l's unquantized coefficient, as an upper bound.

R^2 is the energy-weighted ``1 - sum(E) / sum(Y^2)`` on disjoint held-out contexts, i.e. the reference
predictor is zero, which is the codec's per-head mean because the coefficients are centered per head.
Lambda is chosen on an inner split of the fit segments only; held-out data never fits W, lambda or a rank
(full 128x128, no rank truncation).

This is a probe, not a codec.  It stores no residual, drops no coefficient and changes no archive byte: a
high R^2 is a necessary condition for a future conditional coder and never a measured saving.

Only the plan's sampled token positions are fitted and scored; the codec's mu/s and the KLT domain keep
their full-body meaning.  R^2 is conditional on the positions selected in both layers, so it is an upper
bound for a future coder, not a whole-codec number.

CPU core: coefficients -> statistics -> ridge -> R^2 -> bytes.  ``main`` is the GPU entry (generic public
text only, never RULER/LongBench/MRCR/official data) and is not run by this probe's unit tests.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

import torch

KINDS = ("K", "V")
ITEMSIZE = {"float16": 2, "float32": 4, "int8": 1}
# Relative ridge strength: lambda = rho * trace(X^T X) / dim, so the grid does not depend on the corpus size.
DEFAULT_RHO = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
BUDGET_BYTES = 100 * 2**20  # the head-unit asset budget in the task
# Documented in kvhack/notes/v10_handover.md: KVzap-Linear head 4.7 MB, per-head int8 basis about 14 MiB.
EXISTING_BYTES = {"kvzap": 4_700_000, "head_basis": 14 * 2**20}
R2_SEMANTICS = {
    "primary": "1 - sum(E) / sum(Y^2): the reference prediction is zero, the codec's per-head mean",
    "centered": "1 - sum(E) / sum((Y - mean(Y))^2), secondary: a nonzero selected-row mean cannot inflate it",
    "weighting": "E and Y^2 are pooled over held-out rows and pairs, so high-energy pairs count more",
    "storage": "W is rounded to the stored dtype before scoring, so the number includes the asset rounding",
}


# ----------------------------------------------------------------------------------------------------------------
# coefficients and alignment


def _matrix(name, x, dim):
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"{name} must be a tensor, got {type(x).__name__}")
    if x.dim() != 2 or x.shape[1] != dim:
        raise ValueError(f"{name} must be [rows, {dim}], got {tuple(x.shape)}")
    if not torch.isfinite(x).all():
        raise ValueError(f"{name} has a non-finite value")
    return x


def kl_coeffs(raw, mu, scale, basis, name="raw"):
    """``((raw - mu) / scale) @ basis``: exactly the quantity v10 quantizes, in the KLT domain.

    ``raw`` is [rows, dim] already de-rotated for K.  ``mu`` is [dim] (or a scalar), ``scale`` a positive
    scalar or [dim], ``basis`` [dim, dim].  A decoded row gives the coefficient the decoder actually holds.
    """
    if not isinstance(raw, torch.Tensor) or raw.dim() != 2:
        raise ValueError(f"{name} must be a 2-D tensor, got {tuple(getattr(raw, 'shape', ()))}")
    dim = raw.shape[1]
    raw = _matrix(name, raw, dim)
    mu = torch.as_tensor(mu, dtype=torch.float32).reshape(-1)
    scale = torch.as_tensor(scale, dtype=torch.float32).reshape(-1)
    if mu.numel() not in (1, dim) or scale.numel() not in (1, dim):
        raise ValueError(f"{name}: mu/scale must be scalar or {dim}-wide, got {mu.numel()}/{scale.numel()}")
    if not torch.isfinite(mu).all() or not torch.isfinite(scale).all():
        raise ValueError(f"{name}: non-finite mu or scale")
    if not bool((scale > 0).all()):
        raise ValueError(f"{name}: scale must be positive")
    if not isinstance(basis, torch.Tensor) or basis.dim() != 2 or basis.shape != (dim, dim):
        raise ValueError(f"{name}: basis must be [{dim}, {dim}], got {tuple(getattr(basis, 'shape', ()))}")
    if not torch.isfinite(basis).all():
        raise ValueError(f"{name}: basis has a non-finite value")
    return ((raw.float() - mu.float()) / scale.float()) @ basis.float()


def _rowset(name, rows):
    rows = torch.as_tensor(rows, dtype=torch.long).reshape(-1)
    if rows.numel() and int(rows.min()) < 0:
        raise ValueError(f"{name}: negative token position")
    if rows.numel() > 1 and not bool((rows[1:] > rows[:-1]).all()):
        raise ValueError(f"{name}: token positions must be strictly ascending")
    return rows


def rows_common(prev_rows, next_rows):
    """(common positions, index into prev, index into next) for two ascending position sets.

    X and Y are only compared at token positions selected in both layers: the previous layer has no decoded
    coefficient for a target row it never kept.  The missing fraction is reported, not hidden.
    """
    a, b = _rowset("prev_rows", prev_rows), _rowset("next_rows", next_rows)
    if a.numel() == 0 or b.numel() == 0:
        z = torch.zeros(0, dtype=torch.long, device=a.device)
        return z, z, z
    common = torch.tensor(sorted(set(a.tolist()).intersection(b.tolist())), dtype=torch.long, device=a.device)
    if common.numel() == 0:
        z = torch.zeros(0, dtype=torch.long, device=a.device)
        return common, z, z
    ia, ib = torch.searchsorted(a, common), torch.searchsorted(b, common)
    if not bool((a[ia] == common).all()) or not bool((b[ib] == common).all()):
        raise RuntimeError("row intersection lost a position")
    return common, ia, ib


def sample_rows(kept_rows, sampled_positions, nsink):
    """Filter a head's selected body rows to the plan's sampled token positions.

    ``tools.fit_basis.plan`` returns absolute token positions in the prefilled context (its HEAD offset
    included), while a layer's selected rows are body-relative: absolute = nsink + row.  Returns
    ``(rows, picks)``: the kept body rows whose absolute position was sampled, and their indices into
    ``kept_rows``.  ``picks`` is how the packed decoded block is addressed, because decompress stores the
    kept rows in ``kept_rows`` order, not in sample order.
    """
    kept = _rowset("kept_rows", kept_rows)
    sampled = torch.unique(torch.as_tensor(sampled_positions, dtype=torch.long).reshape(-1), sorted=True)
    sampled = _rowset("sampled_positions", sampled).to(kept.device)
    if nsink < 0:
        raise ValueError(f"nsink must be non-negative, got {nsink}")
    if kept.numel() == 0 or sampled.numel() == 0:
        return kept[:0], torch.zeros(0, dtype=torch.long, device=kept.device)
    absolute = nsink + kept
    at = torch.searchsorted(sampled, absolute).clamp(max=sampled.numel() - 1)
    hit = (sampled[at] == absolute) & (absolute <= sampled[-1])
    picks = hit.nonzero().squeeze(1)
    return kept[picks], picks


def align_transition(prev_clean, prev_decoded, next_clean, prev_rows, next_rows):
    """One layer transition's (X, Y) pairs at shared token positions.

    ``prev_clean``/``prev_decoded``/``next_clean`` are ``[kind][head] -> [rows, dim]`` in that kind/head's
    own row order.  Returns ``{(kind, head): {variant: (X, Y), 'n_common', 'n_target'}}``.  A wrong row
    count, a non-finite coefficient or a mismatched kind/head count fails closed.
    """
    if len(prev_clean) != len(KINDS) or len(prev_decoded) != len(KINDS) or len(next_clean) != len(KINDS):
        raise ValueError(f"expected one coefficient list per kind {KINDS}")
    heads = len(prev_rows)
    if len(next_rows) != heads:
        raise ValueError(f"prev has {heads} heads, next has {len(next_rows)}")
    out = {}
    for j in range(len(KINDS)):
        if len(prev_clean[j]) != heads or len(prev_decoded[j]) != heads or len(next_clean[j]) != heads:
            raise ValueError(f"kind {KINDS[j]}: head count differs between rows and coefficients")
        for h in range(heads):
            rp, rn = _rowset("prev_rows", prev_rows[h]), _rowset("next_rows", next_rows[h])
            dim = prev_clean[j][h].shape[1]
            pc = _matrix(f"prev_clean[{j}][{h}]", prev_clean[j][h], dim)
            pd = _matrix(f"prev_decoded[{j}][{h}]", prev_decoded[j][h], dim)
            nc = _matrix(f"next_clean[{j}][{h}]", next_clean[j][h], dim)
            if pc.shape[0] != rp.numel() or pd.shape[0] != rp.numel() or nc.shape[0] != rn.numel():
                raise ValueError(f"kind {KINDS[j]} head {h}: rows {rp.numel()}/{rn.numel()} do not match "
                                 f"coefficient rows {pc.shape[0]}/{pd.shape[0]}/{nc.shape[0]}")
            _, ia, ib = rows_common(rp, rn)
            out[(j, h)] = {"clean": (pc[ia], nc[ib]), "decoded": (pd[ia], nc[ib]),
                           "n_common": int(ia.numel()), "n_target": int(rn.numel())}
    return out


# ----------------------------------------------------------------------------------------------------------------
# sufficient statistics, ridge and R^2


@dataclass
class Stats:
    """X^T X, X^T Y, Y^T Y, sum(Y) and row counts: enough for ridge and both R^2 references.

    The accumulators are CPU float64 and own their storage.  ``add`` accepts coefficients on any device
    (the GPU collector hands it CUDA tensors) and detaches/casts at this boundary, so the fit and any
    serialized table are device-independent.
    """
    dim: int
    g_xx: torch.Tensor = field(init=False)
    g_xy: torch.Tensor = field(init=False)
    g_yy: torch.Tensor = field(init=False)
    sum_y: torch.Tensor = field(init=False)
    n: int = 0

    def __post_init__(self):
        z = lambda: torch.zeros(self.dim, self.dim, dtype=torch.float64)  # noqa: E731
        self.g_xx, self.g_xy, self.g_yy = z(), z(), z()
        self.sum_y = torch.zeros(self.dim, dtype=torch.float64)

    def add(self, x, y):
        x, y = _matrix("X", x, self.dim), _matrix("Y", y, self.dim)
        if x.shape[0] != y.shape[0]:
            raise ValueError(f"X has {x.shape[0]} rows, Y has {y.shape[0]}")
        xd = x.detach().to(device="cpu", dtype=torch.float64)
        yd = y.detach().to(device="cpu", dtype=torch.float64)
        self.g_xx += xd.T @ xd
        self.g_xy += xd.T @ yd
        self.g_yy += yd.T @ yd
        self.sum_y += yd.sum(0)
        self.n += int(x.shape[0])
        return self

    def merge(self, other):
        if other.dim != self.dim:
            raise ValueError(f"cannot merge dim {other.dim} into {self.dim}")
        if other.g_xx.device.type != "cpu" or other.g_xx.dtype != torch.float64:
            raise ValueError("stats accumulators must be CPU float64")
        self.g_xx += other.g_xx
        self.g_xy += other.g_xy
        self.g_yy += other.g_yy
        self.sum_y += other.sum_y
        self.n += other.n
        return self


def variant_stats(stats, variant):
    """``{(l, kind, head): Stats}`` for one variant, from the per-variant mapping ``accumulate`` builds."""
    return {k: st[variant] for k, st in stats.items() if variant in st}


def merge_stats(*dicts):
    out = {}
    for d in dicts:
        for k, st in d.items():
            out.setdefault(k, Stats(st.dim)).merge(st)
    return out


def merge_coverage(*dicts):
    out = {}
    for d in dicts:
        for k, v in d.items():
            a, b = out.get(k, (0, 0))
            out[k] = (a + v[0], b + v[1])
    return out


def accumulate(stats, coverage, transition, pairs, variants=("clean", "decoded")):
    """Add one segment's aligned pairs to ``stats[(l, kind, head)][variant]``; coverage once per (l, head)."""
    for (j, h), p in pairs.items():
        if j == 0:  # K and V share the target rows, so count the pair once
            coverage.setdefault((transition, h), [0, 0])
            coverage[(transition, h)][0] += p["n_common"]
            coverage[(transition, h)][1] += p["n_target"]
        for variant in variants:
            x, y = p[variant]
            stats.setdefault((transition, j, h), {}).setdefault(variant, Stats(x.shape[1])).add(x, y)
    return stats


def ridge_solve(g_xx, g_xy, lam):
    """``W = (X^T X + lambda I)^-1 X^T Y`` in float64.  ``lam`` must be finite and positive."""
    if not math.isfinite(lam) or lam <= 0:
        raise ValueError(f"ridge lambda must be finite and positive, got {lam!r}")
    d = g_xx.shape[0]
    if g_xx.shape != (d, d) or g_xy.shape != (d, d):
        raise ValueError(f"expected square statistics, got {tuple(g_xx.shape)} and {tuple(g_xy.shape)}")
    if not torch.isfinite(g_xx).all() or not torch.isfinite(g_xy).all():
        raise ValueError("non-finite sufficient statistics")
    eye = torch.eye(d, dtype=torch.float64, device=g_xx.device)
    try:
        chol = torch.linalg.cholesky(g_xx.double() + lam * eye)
    except RuntimeError as exc:  # pragma: no cover - only a broken caller reaches this
        raise ValueError(f"ridge system is not positive definite: {exc}") from None
    return torch.cholesky_solve(g_xy.double(), chol)


def _lambda_for(st, rho):
    return max(float(rho) * float(torch.diagonal(st.g_xx).sum()) / st.dim, 1e-12)


def r2_stats(st, w):
    """Energy-weighted R^2 of ``W`` on ``st`` and the centered variant; E and denom are returned too."""
    w = _matrix("W", w, st.dim)
    if w.shape[0] != st.dim:
        raise ValueError(f"W must be [{st.dim}, {st.dim}], got {tuple(w.shape)}")
    wd = w.double()
    e = float(torch.trace(st.g_yy) - 2 * (wd * st.g_xy).sum() + (wd * (st.g_xx @ wd)).sum())
    denom = float(torch.trace(st.g_yy))
    denom_c = denom - float(st.sum_y.square().sum()) / max(st.n, 1)
    return {"n": st.n, "e": e, "denom": denom, "denom_centered": denom_c,
            "r2": None if denom <= 0 else 1 - e / denom,
            "r2_centered": None if denom_c <= 0 else 1 - e / denom_c}


def r2_direct(y, yhat):
    """The same primary R^2 from the rows themselves, for cross-checking ``r2_stats``."""
    y, yhat = _matrix("Y", y, y.shape[1]), _matrix("Yhat", yhat, y.shape[1])
    if y.shape != yhat.shape:
        raise ValueError(f"Y {tuple(y.shape)} and Yhat {tuple(yhat.shape)} differ")
    e = float((y.double() - yhat.double()).square().sum())
    denom = float(y.double().square().sum())
    return {"n": int(y.shape[0]), "e": e, "denom": denom,
            "r2": None if denom <= 0 else 1 - e / denom}


# ----------------------------------------------------------------------------------------------------------------
# fixed table, its stored bytes and the predictor helper


def _quantize_w(w, dtype):
    """[d, d] float64 -> stored weight and, for int8, one fp16 scale per output column."""
    if dtype == "float16":
        return w.to(torch.float16), None
    if dtype != "int8":
        raise ValueError(f"dtype must be float16 or int8, got {dtype!r}")
    scale = (w.abs().amax(0) / 127).clamp_min(1e-12)
    q = torch.round(w / scale).clamp(-127, 127).to(torch.int8)
    return q, scale.to(torch.float16)


def _dequant(table):
    w = table["w"]
    if table["dtype"] == "int8":
        return w.float() * table["scale"].float()[:, None, :]
    return w.float()


def table_weights(table):
    """The float32 matrices the decoder multiplies with, after the stored dtype's rounding."""
    check_table(table)
    return _dequant(table)


def check_table(table):
    if not isinstance(table, dict) or table.get("format") != 1:
        raise ValueError("not a layerpredict table (format 1)")
    dtype, dim = table.get("dtype"), table.get("dim")
    if dtype not in ITEMSIZE or dtype == "float32":
        raise ValueError(f"table dtype must be float16 or int8, got {dtype!r}")
    if not isinstance(dim, int) or dim <= 0:
        raise ValueError(f"table dim must be positive, got {dim!r}")
    keys = table.get("keys", [])
    try:
        keys = [tuple(k) for k in keys]
    except TypeError:
        raise ValueError("table keys must be (transition, kind, head) triples") from None
    if not keys:
        raise ValueError("table holds no matrix")
    if len(set(keys)) != len(keys):
        raise ValueError("table keys repeat")
    for k in keys:
        if len(k) != 3 or not all(isinstance(v, int) for v in k) or k[0] < 0 or k[1] not in (0, 1) or k[2] < 0:
            raise ValueError(f"table key {k!r} is not (transition, kind, head)")
    w = table.get("w")
    if not isinstance(w, torch.Tensor) or w.shape != (len(keys), dim, dim):
        raise ValueError(f"w must be a tensor [{len(keys)}, {dim}, {dim}], got "
                         f"{tuple(getattr(w, 'shape', ()))}")
    if dtype == "int8":
        if table.get("scale") is None or table["scale"].shape != (len(keys), dim):
            raise ValueError("an int8 table needs one scale per matrix and output column")
        if not bool((table["scale"].float() > 0).all()):
            raise ValueError("int8 scales must be positive")
    if not torch.isfinite(_dequant(table)).all():
        raise ValueError("table holds a non-finite weight")
    return table


def table_index(table):
    check_table(table)
    return {tuple(k): i for i, k in enumerate(table["keys"])}


def fit_table(stats, rho_by_kind, dtype="float16"):
    """Ridge per (transition, kind, head); lambda comes from the fit-only rho, stored per matrix."""
    if dtype not in ITEMSIZE or dtype == "float32":
        raise ValueError(f"dtype must be float16 or int8, got {dtype!r}")
    keys = [k for k in sorted(stats) if stats[k].n > 0]
    if not keys:
        raise ValueError("no fitted pair has rows")
    ws, lams, scales = [], [], []
    for k in keys:
        if k[1] not in (0, 1):
            raise ValueError(f"kind index {k[1]} is not 0 (K) or 1 (V)")
        rho = rho_by_kind[KINDS[k[1]]]
        lam = _lambda_for(stats[k], rho)
        w = ridge_solve(stats[k].g_xx, stats[k].g_xy, lam)
        q, scale = _quantize_w(w, dtype)
        ws.append(q)
        lams.append(lam)
        if scale is not None:
            scales.append(scale)
    dim = stats[keys[0]].dim
    table = {"format": 1, "dtype": dtype, "dim": dim, "keys": [list(k) for k in keys],
             "w": torch.stack(ws), "lambda": [float(x) for x in lams]}
    if scales:
        table["scale"] = torch.stack(scales)
    check_table(table)
    per = dim * dim * ITEMSIZE[dtype] + (dim * ITEMSIZE["float16"] if dtype == "int8" else 0)
    table["bytes"] = {"per_matrix": per, "total": per * len(keys), "dtype": dtype}
    return table


def predict_coeffs(prev_coeff, w):
    """The only helper a future decompressor needs: previous decoded coefficients times the fixed table.

    It reads two tensors and nothing else: no model, no query, no network, no unquantized cache.
    """
    if not isinstance(w, torch.Tensor) or w.dim() != 2:
        raise ValueError("W must be a 2-D tensor")
    w = _matrix("W", w, w.shape[1])
    if not isinstance(prev_coeff, torch.Tensor) or prev_coeff.dim() != 2:
        raise ValueError("prev_coeff must be [rows, dim]")
    if prev_coeff.shape[1] != w.shape[0] or w.shape[0] != w.shape[1]:
        raise ValueError(f"prev_coeff {tuple(prev_coeff.shape)} and W {tuple(w.shape)} do not compose")
    _matrix("prev_coeff", prev_coeff, prev_coeff.shape[1])
    return prev_coeff.float() @ w.float()


def asset_bytes(dtype="float16", layers=36, heads=8, dim=128):  # Qwen3-8B defaults
    """Arithmetic bound of the fixed table, not a measured archive.

    One matrix per (transition, kind, head), no per-item selected-map pack, no rANS bytes, no P or timing.
    """
    if dtype not in ITEMSIZE or dtype == "float32":
        raise ValueError(f"dtype must be float16 or int8, got {dtype!r}")
    if layers < 2 or heads < 1 or dim < 1:
        raise ValueError("layers >= 2, heads >= 1, dim >= 1")
    transitions, matrices = layers - 1, (layers - 1) * len(KINDS) * heads
    per = dim * dim * ITEMSIZE[dtype] + (dim * ITEMSIZE["float16"] if dtype == "int8" else 0)
    total = matrices * per
    existing = sum(EXISTING_BYTES.values())
    return {"dtype": dtype, "layers": layers, "heads": heads, "dim": dim, "transitions": transitions,
            "matrices": matrices, "bytes_per_matrix": per, "total_bytes": total,
            "total_mib": total / 2**20, "per_item_bytes": 0, "budget_bytes": BUDGET_BYTES,
            "existing_bytes": existing, "headroom_bytes": BUDGET_BYTES - existing - total}


# ----------------------------------------------------------------------------------------------------------------
# fitting on the fit split, scoring on the held-out split


def select_lambda(fit_a, fit_b, rho_grid=DEFAULT_RHO):
    """Pick one relative ridge strength per kind on an inner split of the fit segments.

    ``fit_a`` fits, ``fit_b`` scores: no held-out row, W, lambda or rank is touched.  Full rank throughout.
    """
    out = {}
    for j, kind in enumerate(KINDS):
        keys = [k for k in fit_a if k[1] == j and fit_a[k].n > 0 and fit_b.get(k) is not None and fit_b[k].n > 0]
        grid = []
        for rho in rho_grid:
            e = denom = 0.0
            for k in keys:
                w = ridge_solve(fit_a[k].g_xx, fit_a[k].g_xy, _lambda_for(fit_a[k], rho))
                s = r2_stats(fit_b[k], w)
                e += s["e"]
                denom += s["denom"]
            grid.append({"rho": float(rho), "e": e, "denom": denom,
                         "inner_r2": None if denom <= 0 else 1 - e / denom})
        scored = [g for g in grid if g["inner_r2"] is not None]
        if not scored:
            raise ValueError(f"kind {kind}: no fit pair has rows on both inner splits")
        best = max(scored, key=lambda g: g["inner_r2"])
        out[kind] = {"rho": best["rho"], "inner_r2": best["inner_r2"], "pairs": len(keys), "grid": grid}
    return out


def _quantiles(values):
    vals = sorted(float(v) for v in values if v is not None)
    if not vals:
        return None

    def at(q):
        pos = q * (len(vals) - 1)
        lo, hi = int(math.floor(pos)), int(math.ceil(pos))
        return vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)

    return {"count": len(vals), "min": vals[0], "p10": at(0.1), "p50": at(0.5), "p90": at(0.9),
            "max": vals[-1], "mean": sum(vals) / len(vals)}


def _coverage_fields(coverage, transitions=None):
    """Shared-row counts over every held-out pair in scope, including pairs with no common rows.

    A pair with an empty held-out row set still owns target rows.  Leaving it out would shrink the
    denominator and make a group's coverage look better than the run's.  K and V share the selected rows,
    so a kind's denominator is the same as the overall one; the per-pair row keeps its own coverage.
    """
    if not coverage:
        return {"n_common": 0, "n_target": 0, "coverage": None, "unscored_rows": 0, "unscored_fraction": None}
    keys = [k for k in coverage if transitions is None or k[0] in transitions]
    common = sum(coverage[k][0] for k in keys)
    target = sum(coverage[k][1] for k in keys)
    return {"n_common": common, "n_target": target,
            "coverage": None if target == 0 else common / target,
            "unscored_rows": target - common,
            "unscored_fraction": None if target == 0 else 1 - common / target}


def _pool(rows, coverage=None, transitions=None):
    e = sum(r["e"] for r in rows)
    denom = sum(r["denom"] for r in rows)
    denom_c = sum(r["denom_centered"] for r in rows)
    out = {"pairs": len(rows), "n": sum(r["n"] for r in rows), "e": e, "denom": denom,
           "denom_centered": denom_c,
           "r2": None if denom <= 0 else 1 - e / denom,
           "r2_centered": None if denom_c <= 0 else 1 - e / denom_c}
    if coverage is not None:
        out.update(_coverage_fields(coverage, transitions))
    return out


def summarise(rows, coverage=None):
    """Energy-weighted totals per kind and per transition plus the per-pair R^2 quantiles.

    Every group carries ``n`` and the shared-row coverage, so a conditional R^2 cannot be read as a
    whole-codec number.  The quantiles show the layer/head spread; they are not a mean of R^2.
    """
    out = {"overall": _pool(rows, coverage), "by_kind": {}, "by_transition": {}, "quantiles": {}}
    for j, kind in enumerate(KINDS):
        sub = [r for r in rows if r["kind"] == kind]
        out["by_kind"][kind] = _pool(sub, coverage)  # same shared-row denominator as the overall group
        out["quantiles"][kind] = _quantiles([r["r2"] for r in sub])
    transitions = {r["transition"] for r in rows} | {k[0] for k in (coverage or {})}
    for t in sorted(transitions):
        sub = [r for r in rows if r["transition"] == t]
        out["by_transition"][str(t)] = {kind: _pool([r for r in sub if r["kind"] == kind], coverage, {t})
                                        for kind in KINDS}
        out["by_transition"][str(t)]["coverage"] = _coverage_fields(coverage, {t})
    return out


def evaluate(table, hold, coverage=None):
    """Score every held-out pair with the stored table; pairs without a matrix are counted, not dropped."""
    idx = table_index(table)
    weights = table_weights(table)
    rows, missing = [], 0
    for k in sorted(hold):
        st = hold[k]
        if st.n == 0:
            continue
        if k not in idx:
            missing += 1
            continue
        s = r2_stats(st, weights[idx[k]])
        row = {"transition": int(k[0]), "kind": KINDS[k[1]], "head": int(k[2]), "n": s["n"],
               "e": s["e"], "denom": s["denom"], "denom_centered": s["denom_centered"],
               "r2": s["r2"], "r2_centered": s["r2_centered"],
               "lambda": table["lambda"][idx[k]]}
        if coverage is not None:
            c = coverage.get((int(k[0]), int(k[2])))
            row["n_target"] = None if c is None else c[1]
            row["coverage"] = None if not c or c[1] == 0 else c[0] / c[1]
        rows.append(row)
    return rows, missing


def coverage_summary(coverage):
    """Shared-row fraction: |selected in both layers| / |selected in the target layer|."""
    if not coverage:
        return {"overall": {"n_common": 0, "n_target": 0, "fraction": None,
                            "unscored_rows": 0, "unscored_fraction": None}, "by_transition": {}}
    common = sum(v[0] for v in coverage.values())
    target = sum(v[1] for v in coverage.values())
    by_t = {}
    for (l, _h), (c, t) in coverage.items():
        a, b = by_t.get(l, (0, 0))
        by_t[l] = (a + c, b + t)
    return {"overall": {"n_common": common, "n_target": target,
                        "fraction": None if target == 0 else common / target,
                        "unscored_rows": target - common,
                        "unscored_fraction": None if target == 0 else 1 - common / target},
            "by_transition": {str(l): {"n_common": c, "n_target": t,
                                       "fraction": None if t == 0 else c / t,
                                       "unscored_rows": t - c,
                                       "unscored_fraction": None if t == 0 else 1 - c / t}
                              for l, (c, t) in sorted(by_t.items())}}


def run_probe(fit_a, fit_b, hold, *, dim, layers, heads, dtype="float16", coverage=None,
              protocol=None, rho_grid=DEFAULT_RHO, variants=("clean", "decoded")):
    """Whole CPU scoring path: lambda on the inner fit split, W on all fit segments, R^2 on held-out only.

    ``coverage`` is the held-out ``{(transition, head): (n_common, n_target)}`` map; the fit coverage would
    describe a different population.  A held-out pair with rows but no fitted matrix is a hard error.
    """
    fit_all = {v: merge_stats(variant_stats(fit_a, v), variant_stats(fit_b, v)) for v in variants}

    lam, tables, sections, missing = {}, {}, {}, {}
    for variant in variants:
        lam[variant] = select_lambda(variant_stats(fit_a, variant), variant_stats(fit_b, variant), rho_grid)
        rho = {kind: lam[variant][kind]["rho"] for kind in KINDS}
        tables[variant] = fit_table(fit_all[variant], rho, dtype)
        rows, miss = evaluate(tables[variant], variant_stats(hold, variant), coverage)
        if miss:
            raise ValueError(f"{variant}: {miss} held-out pairs have rows but no fitted matrix; fit and "
                             "held-out selected maps differ, and an overall R2 would silently drop them")
        sections[variant] = {"summary": summarise(rows, coverage), "pairs": rows}
        missing[variant] = miss
    cross = {}
    if len(variants) > 1:
        for fit_v in variants:
            for eval_v in variants:
                if fit_v == eval_v:
                    continue
                rows, _ = evaluate(tables[fit_v], variant_stats(hold, eval_v), coverage)
                cross[f"fit_{fit_v}_eval_{eval_v}"] = summarise(rows, coverage)
    cov = coverage_summary(coverage or {})
    report = {
        "criteria": "CPU only; no GPU preregistered",
        "claim": "conditional redundancy on shared selected positions only: no residual is stored, no "
                 "coefficient is dropped and no whole-codec saving is measured",
        "data": protocol or "none (CPU core, synthetic statistics)",
        "r2_measured": protocol is not None,
        "conditional": True,
        "r2_scope": "shared selected positions only: a conditional upper bound for a future coder, never a "
                    "whole-codec saving",
        "r2_semantics": dict(R2_SEMANTICS),
        "lambda": lam,
        "coverage": cov,
        "unscored": {"rows": cov["overall"]["unscored_rows"],
                     "fraction": cov["overall"]["unscored_fraction"], "y_energy": None,
                     "note": "missing-row Y energy is not measured: the probe never computes those coefficients"},
        "variants": sections,
        "cross_variant": cross,
        "pairs_without_matrix": missing,
        "assets": {dt: asset_bytes(dt, layers, heads, dim) for dt in ("float16", "int8")},
        "unresolved": [
            "selected maps differ per layer: X exists only on the shared token positions (coverage above)",
            "the probe is oracle-free in W but the future coder still has to carry or predict the target map",
            "sparse selected maps and the missing-row fallback still need their own byte budget",
            "no per-item map pack, rANS payload, P or timing was measured",
        ],
        "unmeasured": ["per-item selected-map pack", "rANS payload bytes", "P", "timing",
                       "Qwen3-8B R2 until a GPU run"],
    }
    return report


# ----------------------------------------------------------------------------------------------------------------
# GPU entry (reviewed, not run by the CPU tests): generic public text only, one pass, clean and decoded variants


def _import_v10():
    import solutions.v10 as v10  # local import: the CPU core must not need the codec's rANS module
    return v10


def _load_model(model_id, revision):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    kw = dict(revision=revision, device_map="cuda", attn_implementation="sdpa")
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, **kw)
    except TypeError:  # transformers before 4.56 names the kwarg torch_dtype
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, **kw)
    model.eval()
    return model, tok


def _layer_coeffs(v10, raw, decoded, mu, scale, basis, rows, packed, nsink, cos, sin):
    """Per kind/head clean and decoded KLT coefficients for the chosen rows.

    ``rows[h]`` are body-relative selected positions; ``packed[h]`` are their indices into the layer's full
    kept-row list, the order ``v10.decompress`` packs after the sinks.  Sampling therefore changes which
    rows are scored without changing the codec's mu/s or the KLT domain.
    """
    out = {"clean": [[None] * len(rows) for _ in KINDS], "decoded": [[None] * len(rows) for _ in KINDS]}
    for j in range(len(KINDS)):
        for h, (r, p) in enumerate(zip(rows, packed)):
            r, p = _rowset("rows", r), _rowset("packed", p)
            if r.numel() != p.numel():
                raise ValueError(f"kind {KINDS[j]} head {h}: {r.numel()} rows but {p.numel()} packed picks")
            if p.numel() and int(p.max()) >= decoded[j].shape[1] - nsink:
                raise ValueError(f"kind {KINDS[j]} head {h}: packed pick beyond the decoded block")
            pos = nsink + r
            clean = raw[j][pos, h]  # absolute token position: r is body-relative, raw is the full cache
            packed_rows = decoded[j][h, nsink + p]  # decompress packs kept rows after the sinks
            if j == 0:
                clean = v10.rope(clean, cos[pos, 0], sin[pos, 0], inverse=True)
                packed_rows = v10.rope(packed_rows, cos[pos, 0], sin[pos, 0], inverse=True)
            out["clean"][j][h] = kl_coeffs(clean, mu[j, h], scale[j, h], basis[j, h], "clean")
            out["decoded"][j][h] = kl_coeffs(packed_rows, mu[j, h], scale[j, h], basis[j, h], "decoded")
    return out


@torch.no_grad()
def collect(model, comp, segments, assets_path, layer_step=1, hold_every=5, head=4,
            variants=("clean", "decoded")):
    """One pass over generic contexts: prefill, h20c compress/decompress, aligned coefficient statistics.

    ``segments`` are ``(ids, sampled_positions)`` as ``tools.fit_basis.plan`` returns them.  The second
    element is a set of absolute token positions, not a shortened context: the prefill still uses every
    token, and only the selected body rows at ``nsink + row in sampled_positions`` are fitted/scored.  The
    codec's mu/s and the KLT domain keep their full-body meaning, so sampling restricts the sample, not the
    transform.  Returns ``(fit_a, fit_b, hold, coverage_a, coverage_b, coverage_hold, meta)``.  Fit
    segments alternate between the inner-fit and inner-validation halves; every ``hold_every``-th segment
    is held out whole.
    """
    from transformers import DynamicCache
    v10 = _import_v10()
    a = v10.load_assets(assets_path)
    dev = next(model.parameters()).device
    basis = v10.orthonormal(a["q"], a["scale"], dev)
    layers, heads, dim = basis.shape[0], basis.shape[2], basis.shape[3]
    fit_a, fit_b, hold = {}, {}, {}
    cov_a, cov_b, cov_h = {}, {}, {}
    for seg, (ids, sampled) in enumerate(segments):
        # Score each slot in the pre-hook, as the judge does in the attention forward: no 36-layer copy of
        # the hidden states has to stay alive until the prefill ends.
        hooks = [layer.self_attn.register_forward_pre_hook(
            lambda mod, args, kw, li=li: comp.observe_prefill(
                li, kw.get("hidden_states", args[0] if args else None), None, None, None), with_kwargs=True)
            for li, layer in enumerate(model.model.layers)]
        cache = DynamicCache()
        try:
            model(input_ids=torch.tensor([ids], device=dev), past_key_values=cache, use_cache=True,
                  logits_to_keep=1)
        finally:
            for h in hooks:
                h.remove()
        kv = [(layer.keys, layer.values) for layer in cache.layers]
        c = comp.compress(kv, [], {"input_ids": torch.tensor([ids], device=dev), "context_length": len(ids)})
        if bool(c["unit"]):
            raise ValueError("the probe targets the head-unit h20c basis; this object is layer-unit")
        decoded = comp.decompress(c)
        n, nsink = c["n"], c["nsink"]
        if head != nsink:
            raise ValueError(f"the plan samples from token {head}, but this codec's sinks are {nsink}; "
                             "the sampled positions would not line up with body-relative rows")
        nbody = n - nsink
        mask = v10.unpack_mask(c["mask"], layers * heads, nbody).view(layers, heads, nbody)
        kept = [[mask[l, h].nonzero().squeeze(1) for h in range(heads)] for l in range(layers)]
        rows, packed = [], []
        for l in range(layers):
            picked = [sample_rows(kept[l][h], sampled, nsink) for h in range(heads)]
            rows.append([r for r, _ in picked])
            packed.append([p for _, p in picked])
        cos, sin = v10.rope_cos_sin(n, dim, dev)
        raw = [(layer[0][0].transpose(0, 1), layer[1][0].transpose(0, 1)) for layer in kv]  # bf16, [n, H, d]
        dec = [(layer[0][0], layer[1][0]) for layer in decoded]
        coeffs = {}

        def at(l):
            if l not in coeffs:
                coeffs[l] = _layer_coeffs(v10, raw[l], dec[l], c["mu"][l].float(), c["s"][l].float(),
                                          basis[l], rows[l], packed[l], nsink, cos, sin)
            return coeffs[l]

        transitions = list(range(0, layers - 1, layer_step))
        is_hold = (seg + 1) % hold_every == 0
        stats = hold if is_hold else (fit_a if seg % 2 == 0 else fit_b)
        cov = cov_h if is_hold else (cov_a if seg % 2 == 0 else cov_b)
        for t, l in enumerate(transitions):
            prev, nxt = at(l), at(l + 1)
            pairs = align_transition(prev["clean"], prev["decoded"], nxt["clean"], rows[l], rows[l + 1])
            accumulate(stats, cov, l, pairs, variants)
            keep = set()
            if t + 1 < len(transitions):
                keep = {transitions[t + 1], transitions[t + 1] + 1}
            for k in [k for k in coeffs if k not in keep]:
                del coeffs[k]
        del cache, kv, decoded, raw, dec, coeffs, mask
    meta = {"layers": layers, "heads": heads, "dim": dim, "segments": len(segments),
            "layer_step": layer_step, "head": head,
            "sampled_per_segment": int(torch.as_tensor(segments[0][1]).numel()) if segments else 0,
            "keep": comp.keep, "step": list(comp.step), "tailstep": comp.tailstep,
            "assets": os.path.basename(assets_path)}
    return fit_a, fit_b, hold, cov_a, cov_b, cov_h, meta


def main(argv=None):
    ap = argparse.ArgumentParser(description="Cross-layer ridge probe on h20c KLT coefficients (GPU entry).")
    ap.add_argument("--assets", default=os.environ.get("KVH_ASSETS", ""),
                    help="v10 assets.pt with the per-head basis and the KVzap scorer")
    ap.add_argument("--out", default="layerpredict.json")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--revision", default="b968826d9c46dd6066d109eabc6255188de91218")
    ap.add_argument("--segments", type=int, default=40)
    ap.add_argument("--per-segment", type=int, default=1024,
                    help="sampled token positions per segment, not a shortened prefill length")
    ap.add_argument("--layer-step", type=int, default=4)
    ap.add_argument("--hold-every", type=int, default=5)
    ap.add_argument("--dtype", default="float16", choices=("float16", "int8"))
    ap.add_argument("--mode", default="both", choices=("clean", "decoded", "both"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if not args.assets:
        raise SystemExit("--assets or KVH_ASSETS must name the v10 assets.pt")
    os.environ["KVH_ASSETS"] = args.assets
    from solutions.v10 import KVCompressor
    from tools.fit_basis import HEAD, plan

    model, tok = _load_model(args.model, args.revision)
    segs = plan(tok, args.segments, args.per_segment, args.seed)
    if args.hold_every < 2:
        raise SystemExit("--hold-every must be >= 2")
    variants = ("clean", "decoded") if args.mode == "both" else (args.mode,)
    comp = KVCompressor(model, tok)
    fit_a, fit_b, hold, cov_a, cov_b, cov_h, meta = collect(
        model, comp, segs, args.assets, args.layer_step, args.hold_every, HEAD, variants)
    protocol = dict(meta, model=args.model, revision=args.revision, hold_every=args.hold_every,
                    mode=args.mode, seed=args.seed,
                    corpus="Salesforce/wikitext + fineweb-edu + ultrachat-200k via tools/fit_basis.plan",
                    env={k: os.environ.get(k) for k in ("KVH_KEEP", "KVH_STEP_K", "KVH_STEP_V")})
    # Only the held-out coverage describes the scored rows; fit coverage would mix two populations.
    report = run_probe(fit_a, fit_b, hold, dim=meta["dim"], layers=meta["layers"], heads=meta["heads"],
                       dtype=args.dtype, coverage=cov_h, protocol=protocol, variants=variants)
    Path(args.out).write_text(json.dumps(report, indent=1))
    r2 = {v: report["variants"][v]["summary"]["overall"]["r2"] for v in variants}
    held = report["coverage"]["overall"]
    print(f"wrote {args.out}: held-out coverage {held['fraction']} "
          f"({held['n_common']}/{held['n_target']} shared rows, {held['unscored_rows']} unscored), "
          + ", ".join(f"{v} conditional R2 {r2[v] if r2[v] is None else round(r2[v], 4)}" for v in variants))
    return report


if __name__ == "__main__":
    main()
