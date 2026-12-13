"""Per-request, per-layer decoding order on c24's joint predictor: a CPU probe, not a codec.

c24 fixes one order for every request: every head of one kind, then every head of the other.  This asks whether the
encoder can pick, per layer and per request, between c24's two fitted orders, and what that choice costs in metadata.
It reuses v10.PredState, v10.pred_sources and tools.dpcm_probe's fit_joint, Grid, Totals and pred_digest, so a layer's
prediction, quantisation and entropy accounting are exactly c24's.  Only the order handed to v10.pred_sources is per
layer; nothing here re-implements the predictor, the quantiser or the bit estimate.

Rate: native residual bits per v10 group plus 16 bits per escape, pooled per (layer, kind) as in c24.
Distortion: SSE over every kept coefficient on the reconstructed path, as in c24.
Objective: SSE + lambda * bits with lambda = 2 ln 2 * step^2 / 12, the high-rate exchange rate at the quantiser's own
granular distortion.  The selection reads only the cache the encoder is about to write; no answer, question or held-out
label enters it.  The per-head arm is the finer-metadata ceiling, not a deployable interface yet.
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solutions import v10
from tools import dpcm_probe as probe


ORDERS = ("VK", "KV")
LAMBDA_SCALE = 2 * math.log(2)
MIN_SAVING = 0.01          # pre-declared kill threshold on pooled coefficient bits
MSE_ALLOWANCE = 1e-6       # fp accumulation only; the paired MSE must not rise
MAGIC = 1
MODE_LAYER, MODE_HEAD = 1, 2
DIGEST = 8


def step_lambda(j, steps=probe.STEPS):
    """Coefficient^2 per bit at the granular distortion of that kind's step."""
    return LAMBDA_SCALE * steps[j] ** 2 / 12.0


def _order_at(orders, l, h):
    """One order for (layer, head) from a layer list, a per-head layer list, or a choice dict."""
    if isinstance(orders, dict):
        return orders[(l, h)] if (l, h) in orders else orders[l]
    entry = orders[l]
    return entry[h] if isinstance(entry, (list, tuple)) else entry


def _schedule(orders, l, h):
    return _order_at(orders, l, h)


class LayerOrderState(v10.PredState):
    """v10.PredState with one decoding order per layer (or per layer and head).

    Only the order passed to v10.pred_sources changes; features, presence bits, columns, weights and feedback stay
    v10's, so a layer's prediction is exactly the one c24 fitted for that order.  A source is visible only when the
    chosen order has already decoded it, which is what makes the choice causal.
    """

    def __init__(self, length, pred, orders):
        super().__init__(length, pred)
        self.orders = orders

    def features(self, key, pos):
        saved, self.pred = self.pred, {**self.pred, "order": _order_at(self.orders, key[0], key[2])}
        try:
            return super().features(key, pos)
        finally:
            self.pred = saved


def _totals(segment, var, pred, orders, steps):
    if len(orders) != len(segment.layers):
        raise ValueError(f"{len(orders)} order entries for {len(segment.layers)} layers")
    state = LayerOrderState(segment.length, pred, orders)
    layers, heads = {}, {}
    # v10 codes one histogram per kind for the whole request, so the c24-comparable rate pools every layer and head.
    whole = {0: probe.Totals(var.device), 1: probe.Totals(var.device)}
    for l, layer in enumerate(segment.layers):
        state.layer(l)
        for h, row in enumerate(layer):
            for kind in _schedule(orders, l, h):
                j = "KV".index(kind)
                key = (l, j, h)
                grid = probe.Grid(row.y[j], row.pos, segment.length, var[key], j, steps[j])
                p = state.predict(key, state.features(key, row.pos), grid.y)
                sym, decoded = grid.native(p)
                state.remember(key, row.pos, decoded)
                whole[j].add(grid, sym, decoded)
                for unit, book in ((l, layers), ((l, h), heads)):
                    pair = book.setdefault(unit, {0: probe.Totals(var.device), 1: probe.Totals(var.device)})
                    pair[j].add(grid, sym, decoded)
    return layers, heads, whole


def _row(pair):
    reps = [pair[j].report(j) for j in (0, 1)]
    scalars = sum(r["scalars"] for r in reps)
    sse = [r["mse"] * r["scalars"] for r in reps]
    return dict(bits=[r["bits"] for r in reps], sse=sse, scalars=scalars, mse=[r["mse"] for r in reps])


def measure(segment, var, pred, orders, *, steps=probe.STEPS):
    """Bits, SSE and symbol histograms per (layer, kind) and per (layer, head, kind)."""
    layers, heads, whole = _totals(segment, var, pred, orders, steps)
    return dict(layers={k: _row(v) for k, v in layers.items()},
                heads={k: _row(v) for k, v in heads.items()}, whole=_row(whole),
                counts={k: [pair[j].counts for j in (0, 1)] for k, pair in layers.items()},
                head_counts={k: [pair[j].counts for j in (0, 1)] for k, pair in heads.items()})


def total(rows):
    keys = list(rows)
    scalars = sum(rows[k]["scalars"] for k in keys)
    bits = [sum(rows[k]["bits"][j] for k in keys) for j in (0, 1)]
    sse = [sum(rows[k]["sse"][j] for k in keys) for j in (0, 1)]
    return dict(bits=bits, sse=sse, scalars=scalars, mse=[s / scalars if scalars else 0. for s in sse])


def objective(row, lam):
    return sum(row["sse"][j] + lam[j] * row["bits"][j] for j in (0, 1))


def choose_one(rows, lam):
    """Per-layer SSE + lambda*bits, the rejected proxy arm: it ignores that the codec pools layers in one histogram."""
    return min(ORDERS, key=lambda order: (objective(rows[order], lam), ORDERS.index(order)))


def histogram_bits(counts):
    """A v10 group histogram's ideal bits plus 16 per escape, exactly as probe.Totals.report sums them."""
    return probe.vq.entropy_bits(counts).sum().item() + 16 * counts[:, 255].sum().item()


def choose_pooled(counts, sse, lam, units, default="VK"):
    """Coordinate descent on the rate the codec actually pays: one pooled histogram per kind.

    v10 codes every layer of a kind into one group histogram, so per-layer bits are not additive: mixing a cheap and
    an expensive layer in one histogram costs more than the sum of their own entropies.  Selection therefore adds the
    candidate layer histograms to the others and scores the pooled entropy.  counts[order][unit] is [K, V] histograms
    and sse[order][unit] is [K, V] squared error.
    """
    choice = {unit: default for unit in units}
    for _ in range(2):
        for unit in units:
            best = None
            for order in ORDERS:
                trial = {**choice, unit: order}
                bits = [histogram_bits(sum(counts[trial[u]][u][j] for u in units)) for j in (0, 1)]
                error = sum(sse[trial[u]][u][j] for u in units for j in (0, 1))
                value = (error + lam[0] * bits[0] + lam[1] * bits[1], ORDERS.index(order))
                best = value if best is None or value < best else best
            choice[unit] = ORDERS[best[1]]
    return choice


def merge(preds, choice):
    """One predictor for a per-layer (or per-head) policy: each key's weights come from its layer's fitted order."""
    base = preds[ORDERS[0]]
    for order, pred in preds.items():
        if pred["previous"] != base["previous"]:
            raise ValueError(f"{order} fits previous={pred['previous']}, {ORDERS[0]} fits {base['previous']}")
        if sorted(pred["cols"]) != sorted(base["cols"]):
            raise ValueError(f"{order} and {ORDERS[0]} disagree on the coded columns")
        for key, cols in base["cols"].items():
            if not torch.equal(pred["cols"][key], cols):
                raise ValueError(f"{order} and {ORDERS[0]} disagree on columns at {key}")
    weights = {}
    for order, pred in preds.items():
        for key, w in pred["weights"].items():
            if _order_at(choice, key[0], key[2]) == order:
                weights[key] = w
    return dict(order=None, previous=base["previous"], cols=dict(base["cols"]), weights=weights)


def weight_bytes(pred):
    return sum(w.numel() * w.element_size() for w in pred["weights"].values())


def pack_orders(orders, previous, layers, heads, anchor, default="VK"):
    """Per-request order metadata, or None when it is the archive's fixed order (adds no bytes).

    Layout: 1 byte magic(4b)|previous(1b)|mode(2b), uint16 layers, uint8 heads, order bitmask
    (bit set = KV, layer-major then head), then 8 bytes of sha256 over the header, mask and the anchor digest.
    """
    per_head = isinstance(orders[0], (list, tuple))
    if len(orders) != layers:
        raise ValueError(f"{len(orders)} order entries for {layers} layers")
    if per_head and any(len(entry) != heads for entry in orders):
        raise ValueError(f"per-head orders need {heads} entries per layer")
    flat = [o for entry in orders for o in (entry if per_head else [entry])]
    if any(order not in ORDERS for order in flat):
        raise ValueError(f"orders must be one of {ORDERS}")
    if all(order == default for order in flat):
        return None
    mode = MODE_HEAD if per_head else MODE_LAYER
    mask = bytearray((len(flat) + 7) // 8)
    for i, order in enumerate(flat):
        if order == "KV":
            mask[i >> 3] |= 1 << (i & 7)
    header = bytes([MAGIC | (int(bool(previous)) << 4) | (mode << 5)]) + layers.to_bytes(2, "little") \
        + bytes([heads])
    body = header + bytes(mask)
    return body + hashlib.sha256(body + anchor.encode()).digest()[:DIGEST]


def unpack_orders(meta, layers, heads, anchor, default="VK"):
    """Fresh decoder: metadata + asset anchor -> orders.  Any mismatch raises instead of guessing."""
    if meta is None:
        return [default] * layers
    if len(meta) < 4 + DIGEST:
        raise ValueError("order metadata is truncated")
    b0 = meta[0]
    if b0 & 0xF != MAGIC:
        raise ValueError(f"unknown order metadata version {b0 & 0xF}")
    mode = (b0 >> 5) & 0x3
    if mode not in (MODE_LAYER, MODE_HEAD):
        raise ValueError(f"unknown order metadata mode {mode}")
    if int.from_bytes(meta[1:3], "little") != layers or meta[3] != heads:
        raise ValueError("order metadata was written for a different layer/head count")
    nbits = layers * heads if mode == MODE_HEAD else layers
    n = (nbits + 7) // 8
    if len(meta) != 4 + n + DIGEST:
        raise ValueError("order metadata has trailing bytes")
    body = meta[:4 + n]
    if hashlib.sha256(body + anchor.encode()).digest()[:DIGEST] != meta[4 + n:]:
        raise ValueError("order metadata does not match these predictor assets")
    flat = ["KV" if meta[4 + (i >> 3)] >> (i & 7) & 1 else "VK" for i in range(nbits)]
    return [flat[l * heads:(l + 1) * heads] for l in range(layers)] if mode == MODE_HEAD else flat


def reconstruct(segment, var, pred, orders, *, steps=probe.STEPS):
    """Encoder side: the symbols v10 would code and the coefficients they reconstruct, for every key."""
    state = LayerOrderState(segment.length, pred, orders)
    symbols, decoded = {}, {}
    for l, layer in enumerate(segment.layers):
        state.layer(l)
        for h, row in enumerate(layer):
            for kind in _schedule(orders, l, h):
                j = "KV".index(kind)
                key = (l, j, h)
                grid = probe.Grid(row.y[j], row.pos, segment.length, var[key], j, steps[j])
                p = state.predict(key, state.features(key, row.pos), grid.y)
                sym, out = grid.native(p)
                state.remember(key, row.pos, out)
                symbols[key] = sym.masked_fill(~grid.live, 0)
                decoded[key] = out
    return symbols, decoded


def decode(symbols, pos, var, pred, orders, length, heads, *, steps=probe.STEPS):
    """Fresh decoder: metadata, assets, kept positions and symbols only.  No original coefficients."""
    state = LayerOrderState(length, pred, orders)
    out = {}
    for l in range(len(orders)):
        state.layer(l)
        for h in range(heads):
            for kind in _schedule(orders, l, h):
                j = "KV".index(kind)
                key = (l, j, h)
                rows = pos[key]
                grid = probe.Grid(torch.zeros(len(rows), var[key].numel()), rows, length, var[key], j, steps[j])
                p = state.predict(key, state.features(key, rows), grid.y)
                decoded = (p + symbols[key].float() * grid.width).masked_fill_(~grid.live, 0)
                state.remember(key, rows, decoded)
                out[key] = decoded
    return out


def probe_segments(segments, var, preds, sizes=None, *, lam=None, steps=probe.STEPS, default="VK",
                   min_saving=MIN_SAVING):
    """Paired rate-distortion: both fixed orders and the per-request selection on the same segments."""
    previous = preds[ORDERS[0]]["previous"]
    lam = lam or [step_lambda(j, steps) for j in (0, 1)]
    rows = []
    for seg in segments:
        L, H = len(seg.layers), len(seg.layers[0])
        fixed = {order: measure(seg, var, preds[order], [order] * L, steps=steps) for order in ORDERS}
        layer_sse = {o: {l: fixed[o]["layers"][l]["sse"] for l in range(L)} for o in ORDERS}
        choice = choose_pooled({o: fixed[o]["counts"] for o in ORDERS}, layer_sse, lam, list(range(L)), default)
        orders = [choice[l] for l in range(L)]
        proxy = [choose_one({o: fixed[o]["layers"][l] for o in ORDERS}, lam) for l in range(L)]
        chosen_pred = merge(preds, choice)
        realized = measure(seg, var, chosen_pred, orders, steps=steps)
        meta = pack_orders(orders, previous, L, H, probe.pred_digest(chosen_pred), default)
        units = [(l, h) for l in range(L) for h in range(H)]
        head_sse = {o: {u: fixed[o]["heads"][u]["sse"] for u in units} for o in ORDERS}
        head_choice = choose_pooled({o: fixed[o]["head_counts"] for o in ORDERS}, head_sse, lam, units, default)
        head_orders = [[head_choice[(l, h)] for h in range(H)] for l in range(L)]
        head_pred = merge(preds, head_choice)
        head_realized = measure(seg, var, head_pred, head_orders, steps=steps)
        head_meta = pack_orders(head_orders, previous, L, H, probe.pred_digest(head_pred), default)
        rows.append(dict(
            length=seg.length, layers=L, heads=H,
            fixed={o: dict(total=fixed[o]["whole"], per_layer=[fixed[o]["layers"][l] for l in range(L)])
                   for o in ORDERS},
            layer=dict(orders=orders, proxy_orders=proxy,
                       changed={o: sum(order != o for order in orders) for o in ORDERS},
                       meta_bytes=len(meta or b""), meta_bits=8 * len(meta or b""),
                       weight_bytes=weight_bytes(chosen_pred), total=realized["whole"],
                       proxy_bits=total(realized["layers"])["bits"]),
            head=dict(orders=head_orders, meta_bytes=len(head_meta or b""), meta_bits=8 * len(head_meta or b""),
                      weight_bytes=weight_bytes(head_pred), total=head_realized["whole"],
                      proxy_bits=total(head_realized["layers"])["bits"])))
    pooled = {}
    for arm in ("layer", "head"):
        scalars = sum(r[arm]["total"]["scalars"] for r in rows)
        bits = [sum(r[arm]["total"]["bits"][j] for r in rows) for j in (0, 1)]
        sse = [sum(r[arm]["total"]["sse"][j] for r in rows) for j in (0, 1)]
        meta_bits = sum(r[arm]["meta_bits"] for r in rows)
        start = {o: sum(sum(r["fixed"][o]["total"]["bits"]) for r in rows) for o in ORDERS}
        fixed_sse = {o: [sum(r["fixed"][o]["total"]["sse"][j] for r in rows) for j in (0, 1)] for o in ORDERS}
        pooled[arm] = dict(bits=bits, sse=sse, scalars=scalars, mse=[s / scalars if scalars else 0. for s in sse],
                           meta_bits=meta_bits, meta_bytes=sum(r[arm]["meta_bytes"] for r in rows),
                           weight_bytes=sum(r[arm]["weight_bytes"] for r in rows),
                           fixed_bits=start,
                           saving={o: 1 - (sum(bits) + meta_bits) / start[o] if start[o] else 0. for o in ORDERS},
                           mse_ratio={o: (sum(sse) / sum(fixed_sse[o])) if sum(fixed_sse[o]) else 0.
                                      for o in ORDERS})
        pooled[arm]["matched_mse"] = {o: pooled[arm]["mse_ratio"][o] <= 1 + MSE_ALLOWANCE for o in ORDERS}
    rule = dict(min_saving=min_saving, mse_allowance=MSE_ALLOWANCE, lambda_per_kind=lam, steps=list(steps),
                default_order=default, previous=previous, fixed_order_meta_bytes=0)
    deploy = pooled["layer"]
    deploy["qualifies"] = all(deploy["matched_mse"][o] and deploy["saving"][o] >= min_saving for o in ORDERS)
    deploy["reason"] = ("selection saves at least %.1f%% of pooled bits against both fixed orders at no MSE cost"
                        % (100 * min_saving)) if deploy["qualifies"] else \
        "kill: selection must beat both fixed orders by %.1f%% of pooled bits with paired MSE not above them" \
        % (100 * min_saving)
    return dict(rule=rule, weight_bytes=sizes, pooled=pooled, segments=rows)


def synthetic(seed=0, *, length=384, layers=2, heads=2, dim=3, scale=((0.1, 1.0), (10.0, 1.0)), noise=0.005):
    """Deterministic segments where the cheaper order is the one that codes the smaller kind first.

    Both kinds are a near-exact multiple of one smooth latent, so whichever is decoded second is nearly free and the
    layer's cost is the first kind's rate.  The layers swap which kind is smaller, so no single fixed order is cheap
    everywhere and a per-layer choice is the only way to code the small kind first in both.  Mechanics only: these are
    not Qwen3 coefficients and the bits here are not a quality estimate.
    """
    g = torch.Generator().manual_seed(seed)
    pos = torch.arange(2, 2 + length)
    rows = []
    for l in range(layers):
        layer = []
        for h in range(heads):
            z = torch.randn(dim, generator=g).expand(length, dim).clone()
            for i in range(1, length):
                z[i] += 0.85 * z[i - 1]
            y = torch.stack([scale[l][0] * z + noise * torch.randn(length, dim, generator=g),
                             scale[l][1] * z + noise * torch.randn(length, dim, generator=g)])
            keep = torch.randperm(length, generator=g)[: max(4, length * 3 // 4)].sort().values
            layer.append(probe.Head(pos[keep], y[:, keep]))
        rows.append(layer)
    return probe.Segment(length + 2, rows), torch.ones(layers, 2, heads, dim)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--segments", type=Path, help="torch file: dict(calibration=[Segment], held=[Segment], var)")
    parser.add_argument("--previous", action="store_true", help="c24 previous-layer variant")
    parser.add_argument("--synthetic", type=int, metavar="SEED", help="run the mechanics on generated segments")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.synthetic is not None:
        made = [synthetic(args.synthetic + i) for i in range(4)]
        calibration, held, var = [s for s, _ in made[:3]], [s for s, _ in made[3:]], made[0][1]
    elif args.segments:
        bundle = torch.load(args.segments, map_location="cpu", weights_only=False)
        calibration, held, var = bundle["calibration"], bundle["held"], bundle["var"]
    else:
        parser.error("pass --segments or --synthetic")
    preds, sizes = {}, {}
    for order in ORDERS:
        preds[order], sizes[order] = probe.fit_joint(calibration, var, order, args.previous)
    report = probe_segments(held, var, preds, sizes)
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)
    return report


if __name__ == "__main__":
    main()
