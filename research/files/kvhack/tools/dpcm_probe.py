"""Measure causal prediction on v10's kept WikiText coefficient stream."""
import argparse
import gc
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import vq_probe as vq
from solutions import v10
from tools.pack_v10 import sha256


STEPS = (1.6, 1.5)
ARMS = ("ar", "temporal_ridge", "cross_kind", "previous_layer", "earlier_heads")
TEMPORAL = ARMS[:2]
BAND = 16
RIDGE = 0.001
CAP = 80 * (1 << 20)


class KVzapSelection(v10.KVCompressor):
    """Only the scorer and head selection state from a head_all KVzap compressor."""
    def __init__(self, scorer):
        self.w, self.b = scorer["w"].float(), scorer["b"].float()
        self.keep, self.unit, self.score = 0.20, "head", "kvzap"
        self.seen = {}


@dataclass
class Head:
    pos: torch.Tensor
    y: torch.Tensor  # [kind, kept position, coefficient]


@dataclass
class Segment:
    length: int
    layers: list[list[Head]]


def selected_coefficients(kv, selector, basis):
    n, dim = kv[0][0].shape[-2:]
    nsink = min(v10.SINK, n)
    nbody = n - nsink
    mask = selector._select(selector._scores(kv), nsink, nbody, min(v10.TAIL, nbody))
    trig = v10.rope_cos_sin(n, dim, basis.device)
    layers = []
    for l, pair in enumerate(kv):
        positions = [m.nonzero().flatten() for m in mask[l]]
        kinds = []
        for j, cache in enumerate(pair):
            raw = cache[0].float().transpose(0, 1)
            if j == 0:
                raw = v10.rope(raw, *trig, inverse=True)
            body = raw[nsink:]
            centered = body - body.mean(0)
            x = centered / centered.square().mean((0, 2)).sqrt().clamp_min(1e-6)[None, :, None]
            # v10 projects the selected matrix of each head in a separate GEMM.
            kinds.append([x[pos, h] @ basis[l, j, h] for h, pos in enumerate(positions)])
        layers.append([Head(pos + nsink, torch.stack([kinds[0][h], kinds[1][h]]))
                       for h, pos in enumerate(positions)])
    return Segment(n, layers)


def collect(model, ids, selector, basis):
    def observe(attn, args, kwargs):
        selector.observe_prefill(attn.layer_idx, kwargs["hidden_states"], None, None, None)

    hooks = []
    try:
        for layer in model.model.layers:
            hooks.append(layer.self_attn.register_forward_pre_hook(observe, with_kwargs=True))
        kv, _ = vq.prefill(model, torch.tensor([ids], device=basis.device), None)
        return selected_coefficients(kv, selector, basis)
    finally:
        for hook in hooks:
            hook.remove()
        selector.seen.clear()


def align(source_pos, target_pos):
    # The forced tail supplies at least one source row in every probed head.
    idx = torch.searchsorted(source_pos, target_pos).clamp_max(len(source_pos) - 1)
    return idx, source_pos[idx] == target_pos


def features(segment, l, h, j, arm, read):
    target = segment.layers[l][h]

    def partner(layer, head):
        idx, present = align(segment.layers[layer][head].pos, target.pos)
        return read(layer, head, j)[idx].masked_fill(~present[:, None], 0)

    if arm in TEMPORAL:
        source = read(l, h, j)
        return torch.cat((torch.zeros_like(source[:1]), source[:-1]))
    if arm == "cross_kind":
        return read(l, h, 1 - j)
    if arm == "previous_layer":
        return partner(l - 1, h) if l else None
    if arm == "earlier_heads":
        return torch.cat([partner(l, earlier) for earlier in range(h)], dim=1) if h else None
    raise ValueError(f"unknown predictor {arm}")


def raw_features(segment, l, h, j, arm):
    return features(segment, l, h, j, arm, lambda a, b, c: segment.layers[a][b].y[c])


def fit(calibration):
    weights = {}
    sizes = {arm: [0, 0] for arm in ARMS}
    for l, layer in enumerate(calibration[0].layers):
        for h in range(len(layer)):
            for j in (0, 1):
                for arm in ARMS[1:]:
                    gram = cross = None
                    for seg in calibration:
                        x = raw_features(seg, l, h, j, arm)
                        if x is None:
                            break
                        y = seg.layers[l][h].y[j]
                        if gram is None:
                            gram, cross = x.T @ x, x.T @ y
                        else:
                            gram.addmm_(x.T, x)
                            cross.addmm_(x.T, y)
                    if gram is None:
                        continue
                    penalty = gram.diagonal().mean().clamp_min(1e-12) * RIDGE
                    gram.diagonal().add_(penalty)
                    if arm == "temporal_ridge":
                        ar = (cross.diagonal() / gram.diagonal()).half()
                        weights[l, h, j, "ar"] = ar
                        sizes["ar"][j] += 2 * ar.numel()
                    w = torch.linalg.solve(gram, cross).half()
                    weights[l, h, j, arm] = w
                    sizes[arm][j] += 2 * w.numel()
        print(f"fit layer {l + 1}/{len(calibration[0].layers)}", flush=True)
    return weights, sizes


class Grid:
    def __init__(self, y, pos, n, var, j, step):
        scalar = vq.UniformScalar()
        body = pos < n - v10.TAIL
        self.width = torch.where(body, step, step / 2)[:, None]
        cb, gb, ct, gt = scalar.groups(var, step, step / 2, 25 * j)
        self.live = torch.where(body[:, None], cb, ct)
        self.group = (torch.where(body[:, None], gb, gt).int() - 25 * j) * 256
        self.y, self.body = y, body
        self.q = scalar.quantize(y / self.width, body).masked_fill_(~self.live, 0)
        self.base = self.q * self.width

    def native(self, prediction):
        q = vq.UniformScalar().quantize((self.y - prediction) / self.width, self.body)
        decoded = (prediction + q * self.width).masked_fill_(~self.live, 0)
        return q, decoded

    def integer(self, prediction):
        shift = vq.UniformScalar().quantize(prediction / self.width, self.body).int()
        # Modular addition keeps even clipped values encodable by a signed v10 literal.
        q = (self.q.int() - shift + 32767).remainder_(65535) - 32767
        recovered = ((q + shift + 32767).remainder_(65535) - 32767) * self.width
        return q, recovered.masked_fill_(~self.live, 0)

    def counts(self, q):
        symbol = torch.where(q.abs() <= 127, q.int() + 127, 255)
        idx = torch.where(self.live, self.group + symbol, 25 * 256).flatten().long()
        counts = torch.zeros(25 * 256 + 1, device=q.device, dtype=torch.int32)
        counts.scatter_add_(0, idx, torch.ones_like(idx, dtype=torch.int32))
        return counts[:-1].view(25, 256)


def temporal_native(grid, weight):
    # A single-threaded CPU matvec avoids a GPU launch for each dependent row.
    y, widths, live, w = (t.cpu().numpy() for t in (grid.y, grid.width, grid.live, weight.float()))
    q, decoded = np.empty_like(y), np.empty_like(y)
    prev = np.zeros(y.shape[1], dtype=np.float32)
    predict = np.multiply if w.ndim == 1 else np.matmul
    for i in range(len(y)):
        p = predict(prev, w)
        np.rint((y[i] - p) / widths[i], out=q[i])
        np.clip(q[i], -32767, 32767, out=q[i])
        decoded[i] = np.where(live[i], p + widths[i] * q[i], 0)
        prev = decoded[i]
    return tuple(torch.from_numpy(a).to(grid.y.device) for a in (q, decoded))


def predict(x, weight):
    return x * weight if weight.ndim == 1 else x @ weight


def band_variation(y):
    # Center each coefficient before pooling within a band or across units.
    ss = y.var(dim=0, correction=0).double() * len(y)
    return torch.stack([b.sum() for b in ss.split(BAND)])


class Totals:
    def __init__(self, device):
        self.counts = torch.zeros(25, 256, dtype=torch.int64, device=device)
        self.sse = torch.zeros((), dtype=torch.float64, device=device)
        self.scalars = 0

    def add(self, grid, q, decoded):
        self.counts += grid.counts(q)
        self.sse += (grid.y - decoded).square().sum(dtype=torch.float64)
        self.scalars += grid.y.numel()

    def report(self, j):
        counts = self.counts.cpu()
        entropy = vq.entropy_bits(counts)
        escapes = counts[:, 255]
        groups = [dict(group=i + j * 25, symbols=n, entropy_bits=e,
                       entropy_per_symbol=e / n if n else None, escapes=esc)
                  for i, (n, e, esc) in enumerate(zip(counts.sum(1).tolist(), entropy.tolist(), escapes.tolist()))]
        return dict(scalars=self.scalars, mse=self.sse.item() / self.scalars, groups=groups,
                    bits=(entropy + 16 * escapes).sum().item())


def geometry(segment):
    gaps = np.zeros(segment.length, dtype=np.int64)
    kept = eligible = matched = body = body_matched = 0
    for l, layer in enumerate(segment.layers):
        for h, row in enumerate(layer):
            pos = row.pos.cpu().numpy()
            np.add.at(gaps, np.diff(pos), 1)
            kept += len(pos)
            in_body = pos < segment.length - v10.TAIL
            body += int(in_body.sum())
            if l:
                prior = segment.layers[l - 1][h].pos.cpu().numpy()
                shared = np.isin(pos, prior, assume_unique=True)
                matched += int(shared.sum())
                body_matched += int((shared & in_body).sum())
                eligible += len(pos)
    return dict(kept=kept, with_previous_layer=matched, eligible=eligible,
                share_all=matched / kept, share_eligible=matched / eligible if eligible else None,
                body=body, body_with_previous_layer=body_matched, body_share_all=body_matched / body if body else None,
                gap_counts={int(i): int(gaps[i]) for i in gaps.nonzero()[0]})


def measure(segment, var, weights):
    methods = ["baseline", *(f"{arm}/{mode}" for arm in ARMS for mode in ("native", "integer"))]
    totals = {name: [Totals(var.device), Totals(var.device)] for name in methods}
    variation = {arm: [0, 0] for arm in ("baseline", *ARMS)}
    # Only two adjacent layers of decoded values are ever needed.
    base, native = {}, {arm: {} for arm in ("previous_layer", "earlier_heads")}
    for l, layer in enumerate(segment.layers):
        for h, row in enumerate(layer):
            grids = [Grid(row.y[j], row.pos, segment.length, var[l, j, h], j, STEPS[j]) for j in (0, 1)]
            for j, grid in enumerate(grids):
                base[l, h, j] = grid.base
            for j, grid in enumerate(grids):
                totals["baseline"][j].add(grid, grid.q, grid.base)
                raw_ss = band_variation(grid.y)
                variation["baseline"][j] += raw_ss
                for arm in ARMS:
                    if (arm == "previous_layer" and l == 0) or (arm == "earlier_heads" and h == 0):
                        for mode in ("native", "integer"):
                            totals[f"{arm}/{mode}"][j].add(grid, grid.q, grid.base)
                        variation[arm][j] += raw_ss
                        native[arm][l, h, j] = grid.base
                        continue
                    w = weights[l, h, j, arm].float()
                    open_p = predict(raw_features(segment, l, h, j, arm), w)
                    variation[arm][j] += band_variation(grid.y - open_p)
                    x = features(segment, l, h, j, arm, lambda a, b, c: base[a, b, c])
                    grid_p = predict(x, w)
                    q, decoded = grid.integer(grid_p)
                    if not torch.equal(decoded, grid.base):
                        raise RuntimeError("integer residual changed a v10 coefficient")
                    totals[f"{arm}/integer"][j].add(grid, q, decoded)
                    if arm in TEMPORAL:
                        q, decoded = temporal_native(grid, w)
                    elif arm == "cross_kind":
                        q, decoded = grid.native(grid_p)
                    else:
                        history = native[arm]
                        x = features(segment, l, h, j, arm, lambda a, b, c: history[a, b, c])
                        q, decoded = grid.native(predict(x, w))
                        history[l, h, j] = decoded
                    totals[f"{arm}/native"][j].add(grid, q, decoded)
        for state in (base, *native.values()):
            for key in [key for key in state if key[0] < l]:
                del state[key]
    sums = {arm: {kind: pair[j].tolist() for j, kind in enumerate("KV")} for arm, pair in variation.items()}
    return dict(length=segment.length, selection=geometry(segment), open_band_ss=sums,
                open_variance_ratio=variance_ratios([sums]),
                methods={name: {k: pair[j].report(j) for j, k in enumerate("KV")} for name, pair in totals.items()})


def joint_name(order, previous):
    return order + ("_previous" if previous else "_independent")


def pred_digest(pred):
    digest = hashlib.sha256()
    for group in ("cols", "weights"):
        for key, tensor in sorted(pred[group].items()):
            digest.update(str((group, key, tuple(tensor.shape))).encode())
            digest.update(tensor.cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def fit_joint(calibration, var, order, previous):
    layers, _, heads, _ = var.shape
    pred = dict(order=order, previous=previous, cols={}, weights={})
    states = [v10.PredState(seg.length, pred) for seg in calibration]
    sizes = [0, 0]
    for l in range(layers):
        for state in states:
            state.layer(l)
        for kind in order:
            j = "KV".index(kind)
            for h in range(heads):
                key = (l, j, h)
                cb, _, ct, _ = vq.UniformScalar().groups(var[key], STEPS[j], STEPS[j] / 2, 25 * j)
                cols = (cb | ct).nonzero().flatten()
                pred["cols"][key] = cols
                rows = [seg.layers[l][h] for seg in calibration]
                inputs = [state.features(key, row.pos) for row, state in zip(rows, states)]
                if inputs[0] is not None:
                    x = torch.cat(inputs)
                    y = torch.cat([row.y[j].index_select(1, cols) for row in rows])
                    gram, cross = x.T @ x, x.T @ y
                    penalty = gram.diagonal().mean().clamp_min(1e-12) * RIDGE
                    gram.diagonal().add_(penalty)
                    w = torch.linalg.solve(gram, cross).half().contiguous()
                    pred["weights"][key] = w
                    sizes[j] += w.numel() * w.element_size()
                for seg, state, row, x in zip(calibration, states, rows, inputs):
                    grid = Grid(row.y[j], row.pos, seg.length, var[key], j, STEPS[j])
                    _, decoded = grid.native(state.predict(key, x, grid.y))
                    state.remember(key, row.pos, decoded)
        print(f"fit {joint_name(order, previous)} layer {l + 1}/{layers}", flush=True)
    return pred, sizes


def measure_joint(segment, var, predictors):
    totals = {name: [Totals(var.device), Totals(var.device)] for name in ("baseline", *predictors)}
    for name, pair in totals.items():
        pred = predictors.get(name)
        state = v10.PredState(segment.length, pred) if pred else None
        for l, layer in enumerate(segment.layers):
            if state:
                state.layer(l)
            for kind in (pred["order"] if pred else "KV"):
                j = "KV".index(kind)
                for h, row in enumerate(layer):
                    key = (l, j, h)
                    grid = Grid(row.y[j], row.pos, segment.length, var[key], j, STEPS[j])
                    if state:
                        x = state.features(key, row.pos)
                        q, decoded = grid.native(state.predict(key, x, grid.y))
                        state.remember(key, row.pos, decoded)
                    else:
                        q, decoded = grid.q, grid.base
                    pair[j].add(grid, q, decoded)
    return dict(length=segment.length, selection=geometry(segment),
                methods={name: {k: pair[j].report(j) for j, k in enumerate("KV")} for name, pair in totals.items()})


def variance_ratios(segments_ss):
    sums = {arm: {kind: np.sum([s[arm][kind] for s in segments_ss], axis=0) for kind in "KV"}
            for arm in ("baseline", *ARMS)}
    return {arm: {kind: [r / y if y else None for r, y in zip(sums[arm][kind], sums["baseline"][kind])]
                  for kind in "KV"} for arm in ARMS}


def compatible(k, v):
    for target, source in ((k, v), (v, k)):
        if target.startswith("cross_kind/"):
            if source.startswith("cross_kind/"):
                return False
            if source != "baseline" and not source.endswith("/integer"):
                return False
    return True


def summarize(segments, sizes, *, joint=False):
    methods = {}
    for name in segments[0]["methods"]:
        arm = name.split("/")[0]
        methods[name] = {}
        for j, kind in enumerate("KV"):
            rows = [s["methods"][name][kind] for s in segments]
            n = sum(r["scalars"] for r in rows)
            bits = sum(r["bits"] for r in rows)
            methods[name][kind] = dict(bits=bits, bits_per_scalar=bits / n,
                                       mse=sum(r["mse"] * r["scalars"] for r in rows) / n,
                                       weight_bytes=0 if name == "baseline" else sizes[arm][j])
    baseline = methods["baseline"]
    start_bits = sum(r["bits"] for r in baseline.values())
    candidates = []
    for k, km in methods.items():
        for v, vm in methods.items():
            if joint and (k != v or k == "baseline"):
                continue
            if not joint and not compatible(k, v):
                continue
            pair = (km["K"], vm["V"])
            bits = sum(p["bits"] for p in pair)
            saving = (start_bits - bits) / start_bits if start_bits else 0.
            size = sum(p["weight_bytes"] for p in pair)
            allowance = 1.0 if joint else 1 + 1e-6
            matched = all(p["mse"] <= baseline[kind]["mse"] * allowance for kind, p in zip("KV", pair))
            candidates.append(dict(K=k, V=v, bits=bits, saving=saving, weight_bytes=size, matched_mse=matched,
                                   qualifies=matched and saving >= 0.10 and size < CAP))
    candidates.sort(key=lambda row: row["saving"], reverse=True)
    best = next((row for row in candidates if row["qualifies"]), None)
    return dict(methods=methods, baseline_bits=start_bits, candidates=candidates, qualifying_pair=best)


def results(reports, sizes, *, joint=False):
    summary = summarize(reports, sizes, joint=joint)
    if not joint:
        summary["open_variance_ratio"] = variance_ratios([s["open_band_ss"] for s in reports])
    for name, kinds in summary["methods"].items():
        for kind, metrics in kinds.items():
            base = summary["methods"]["baseline"][kind]
            metrics["saving_vs_baseline"] = 1 - metrics["bits"] / base["bits"] if base["bits"] else None
            segment_groups = [r["methods"][name][kind]["groups"] for r in reports]
            groups = []
            for entries in zip(*segment_groups):
                count = sum(g["symbols"] for g in entries)
                entropy = sum(g["entropy_bits"] for g in entries)
                groups.append(dict(group=entries[0]["group"], symbols=count, entropy_bits=entropy,
                                   entropy_per_symbol=entropy / count if count else None,
                                   escapes=sum(g["escapes"] for g in entries)))
            metrics["groups"] = groups
    gaps = {}
    for report in reports:
        for gap, count in report["selection"]["gap_counts"].items():
            gaps[gap] = gaps.get(gap, 0) + count
    kept, matched, eligible = (sum(s["selection"][k] for s in reports)
                               for k in ("kept", "with_previous_layer", "eligible"))
    summary["selection"] = dict(kept=kept, with_previous_layer=matched, eligible=eligible,
                                share_all=matched / kept, share_eligible=matched / eligible if eligible else None,
                                gap_counts=dict(sorted(gaps.items())))
    return summary


def collect_wikitext(klt, kvzap, count, include_long, start):
    if not torch.cuda.is_available() or v10.TAIL != 128:
        raise ValueError("requires CUDA and v10 tail 128")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    from transformers import AutoModelForCausalLM, AutoTokenizer, __version__ as hf_version

    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.enable_cudnn_sdp(False)
    tok = AutoTokenizer.from_pretrained(vq.MODEL, revision=vq.MREV, local_files_only=True)
    short = vq.wikitext_segments(tok, count, 4096)
    # Two complete 16k bodies cover at least the eight short bodies, including prefix accounting.
    long = vq.wikitext_segments(tok, 4, 16384)[2:] if include_long else []
    options = dict(revision=vq.MREV, device_map="cuda:0", attn_implementation="sdpa", local_files_only=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(vq.MODEL, dtype=torch.bfloat16, **options).eval()
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(vq.MODEL, torch_dtype=torch.bfloat16, **options).eval()
    basis, var = vq.basis_from_store(klt, "cuda:0")
    selector = KVzapSelection(torch.load(kvzap, map_location="cpu", weights_only=True))
    cfg = model.config
    shape = (cfg.num_hidden_layers, 2, cfg.num_key_value_heads, cfg.head_dim)
    if var.shape != shape or basis.shape != (*shape, cfg.head_dim) or cfg.head_dim != 128:
        raise ValueError("head_all asset does not match model dimensions")
    segments = []
    for i, ids in enumerate(short):
        segments.append(collect(model, ids, selector, basis))
        print(f"collected 4k {i + 1}/{count} at {time.monotonic() - start:.1f}s", flush=True)
    long_status = "both collected"
    try:
        for ids in long:
            segments.append(collect(model, ids, selector, basis))
    except torch.cuda.OutOfMemoryError:
        del segments[count:]
        long_status = "both omitted after CUDA prefill or transform OOM"
    if include_long:
        print(f"16k collection: {long_status}", flush=True)
    del model, selector, basis
    gc.collect()
    torch.cuda.empty_cache()
    return segments, var, long_status, hf_version


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--klt", type=Path, required=True)
    parser.add_argument("--kvzap", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--joint", action="store_true", help="score c24's four complete joint decoding orders")
    args = parser.parse_args()
    if not torch.cuda.is_available() or v10.TAIL != 128:
        parser.error("requires CUDA and v10 tail 128")
    start = time.monotonic()
    segments, var, long_status, hf_version = collect_wikitext(args.klt, args.kvzap, 8, True, start)
    if args.joint:
        weights, sizes = {}, {}
        for order in ("VK", "KV"):
            for previous in (False, True):
                name = joint_name(order, previous)
                weights[name], sizes[name] = fit_joint(segments[:6], var, order, previous)
    else:
        weights, sizes = fit(segments[:6])
    held = segments[6:]
    del segments
    reports = []
    for i, segment in enumerate(held):
        try:
            score = measure_joint if args.joint else measure
            reports.append(score(segment, var, weights))
        except torch.cuda.OutOfMemoryError:
            if segment.length != 16384:
                raise
            del reports[2:]
            long_status = "both omitted after CUDA scoring OOM"
            break
        print(f"scored held-out segment {i + 1}/{len(held)} at {time.monotonic() - start:.1f}s", flush=True)
    if len(reports) == 4:
        long_status = "both measured"
    pooled = results(reports, sizes, joint=args.joint)
    strata = {str(n): results([s for s in reports if s["length"] == n], sizes, joint=args.joint)
              for n in sorted({s["length"] for s in reports})}
    repo, shard, _ = vq.FILES[0]
    report = dict(model=vq.MODEL, model_revision=vq.MREV, corpus=repo, corpus_revision=vq.REV[repo], shard=shard,
                  calibration_lengths=[4096] * 6, optional_16k=long_status, keep=0.20, steps=STEPS,
                  tail=v10.TAIL, basis="head_all/int8+QR", ridge=RIDGE, weight_dtype="float16",
                  klt_sha256=sha256(args.klt), kvzap_sha256=sha256(args.kvzap),
                  open_variance_band_width=BAND, weight_bytes_by_kind=sizes,
                  elapsed_seconds=time.monotonic() - start, gpu=torch.cuda.get_device_name(0),
                  torch_version=str(torch.__version__), transformers=hf_version,
                  segments=reports, by_length=strata, pooled=pooled, build=pooled["qualifying_pair"] is not None)
    if args.joint:
        del report["open_variance_band_width"]
        report["joint"] = True
        report["predictor_sha256"] = {name: pred_digest(p) for name, p in weights.items()}
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("method                 K bits       V bits       K MSE       V MSE"
          + ("     K weight B   V weight B   K+V saved" if args.joint else ""))
    for name, m in pooled["methods"].items():
        detail = ""
        if args.joint:
            bits = m["K"]["bits"] + m["V"]["bits"]
            saving = 1 - bits / pooled["baseline_bits"] if pooled["baseline_bits"] else 0
            detail = f" {m['K']['weight_bytes']:12d} {m['V']['weight_bytes']:12d} {saving:11.2%}"
        print(f"{name:22} {m['K']['bits']:12.0f} {m['V']['bits']:12.0f} {m['K']['mse']:11.6f} {m['V']['mse']:11.6f}{detail}")
    if not args.joint:
        print("The cross_kind columns measure V-to-K and K-to-V in separate decoding orders.")
    print("Qualifying pair:", pooled["qualifying_pair"], flush=True)


if __name__ == "__main__":
    main()
