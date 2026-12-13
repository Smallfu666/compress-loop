"""Measure held-out rate and distortion for fixed Qwen3 KV codebooks on WikiText."""
import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solutions import v10
from tools.fit_basis import FILES, MODEL, MREV, REV, cache_kv
from tools.pack_v10 import quantise
from tools.sens import wikitext_segments


NOISE = (0.80, 0.48, 0.32, 0.24, 0.18, 0.13, 0.09, 0.06)
STEPS = ((1.6, 1.5), (2.0, 2.0))
MIB = 1 << 20


class UniformScalar:
    # v10's plain body/tail quantizer needs only rnd and its fixed spread tables.
    rnd = 0.5
    quantize = v10.KVCompressor._quantize
    groups = v10.KVCompressor._groups


def basis_from_store(path, device):
    basis, var = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["head_all"]
    q, scale = quantise(basis)
    return v10.orthonormal(q, scale, device), var.to(device).float()


def transform(cache, basis, kind, trig):
    """Same all-kept head-major y as compress. Center/scale and projection are inline there."""
    raw = cache[0].float().transpose(0, 1)
    if kind == 0:
        raw = v10.rope(raw, *trig, inverse=True)
    raw = raw[v10.SINK:]
    mu = raw.mean(0)
    centered = raw - mu
    scale = centered.square().mean((0, 2)).sqrt().clamp_min(1e-6)
    x = centered / scale[None, :, None]
    y = torch.stack([x[:, h].contiguous() @ b for h, b in enumerate(basis)])
    return y, mu.half(), scale.half()


def entropy_bits(counts):
    """Total ideal bits for each histogram on the last axis (also handles empty groups)."""
    c = counts.double()
    return (c * (c.sum(-1, keepdim=True).clamp_min(1).log2() - c.clamp_min(1).log2())).sum(-1)


def uniform(y, var, step, kind, tail):
    """Return decoded coefficients and signed-symbol histograms for one layer of one segment."""
    scalar = UniformScalar()
    cb, gb, ct, gt = scalar.groups(var, step, step / 2, 25 * kind)
    body = torch.arange(y.shape[1], device=y.device) < y.shape[1] - tail
    width = torch.where(body, step, step / 2)
    q = scalar.quantize(y / width[None, :, None], body)
    coded = torch.where(body[:, None], cb[:, None], ct[:, None])
    group = torch.where(body[:, None], gb[:, None], gt[:, None]).int() - 25 * kind
    # Offset signed symbols by 127. Slot 255 is tcoder's escape plus a literal int16.
    symbol = torch.where(q.abs() <= 127, q.int() + 127, 255)
    # The extra bin discards all masked coefficients without a variable-length GPU gather.
    idx = torch.where(coded, group * 256 + symbol, 25 * 256).flatten().long()
    counts = torch.zeros(25 * 256 + 1, dtype=torch.int32, device=y.device)
    counts.scatter_add_(0, idx, torch.ones_like(symbol, dtype=torch.int32).flatten())
    return q.masked_fill(~coded, 0) * width[None, :, None], counts[:-1].view(25, 256)


def nearest(x, centers):
    # [books, rows, width] against an independent alphabet for each book.
    cost = torch.baddbmm(centers.square().sum(-1)[:, None], x, centers.transpose(1, 2), alpha=-2)
    return cost.argmin(-1)


def lookup(centers, ids):
    return centers.gather(1, ids[..., None].expand(-1, -1, centers.shape[-1]))


def kmeans(x, k, iterations):
    """Batched Lloyd updates. Input rows have been shuffled across calibration segments."""
    if not 1 <= k <= x.shape[1]:
        raise ValueError("need at least one calibration row per centroid")
    if k == 1:
        return x.mean(1, keepdim=True)
    if x.shape[-1] == 1:
        ranks = ((torch.arange(k, device=x.device) + 0.5) * (x.shape[1] / k)).long()
        centers = x.sort(dim=1).values[:, ranks]
    else:
        centers = x[:, :k].contiguous()
    for _ in range(iterations):
        ids = nearest(x, centers)
        sums = torch.zeros_like(centers).scatter_add_(1, ids[..., None].expand_as(x), x)
        counts = torch.zeros_like(centers[..., 0]).scatter_add_(1, ids, torch.ones_like(x[..., 0]))
        centers = torch.where(counts[..., None] > 0, sums / counts[..., None].clamp_min(1), centers)
    return centers


def coordinate_order(var, width, interleave):
    heads, dim = var.shape
    if interleave:
        return var.argsort(-1, descending=True).reshape(heads, width, dim // width).transpose(1, 2).reshape(heads, dim)
    return torch.arange(dim, device=var.device).expand(heads, -1)


def group_rows(x, order, width):
    h, n, d = x.shape
    ordered = x.gather(2, order[:, None].expand_as(x))
    return ordered.reshape(h, n, d // width, width).transpose(1, 2).reshape(-1, n, width)


def ungroup_rows(x, inverse):
    h, d = inverse.shape
    y = x.reshape(h, -1, x.shape[1], x.shape[2]).transpose(1, 2).reshape(h, x.shape[1], d)
    return y.gather(2, inverse[:, None].expand_as(y))


def index_bits(ids, k, segments):
    counts = torch.zeros(ids.shape[0], segments, k, device=ids.device, dtype=torch.int32)
    ids = ids.reshape(ids.shape[0], segments, -1)
    counts.scatter_add_(2, ids, torch.ones_like(ids, dtype=torch.int32))
    return entropy_bits(counts).sum(-1)


def fit_codes(train, test, bits, residual, iterations, segments):
    first = (bits + 1) // 2 if residual else bits
    sizes = [1 << first]
    if residual:
        sizes.append(1 << (bits - first))
    decoded = torch.zeros_like(test)
    rate = test.new_zeros(test.shape[0], dtype=torch.float64)
    for stage, k in enumerate(sizes):
        # Measure with precisely the centroids whose fp16 payload is charged.
        centers = kmeans(train, k, iterations).half().float()
        if k == 1:
            part = centers
        else:
            ids = nearest(test, centers)
            part = lookup(centers, ids)
            rate += index_bits(ids, k, segments)
        decoded += part
        if stage + 1 < len(sizes):
            fitted = centers if k == 1 else lookup(centers, nearest(train, centers))
            train = train - fitted
            test = test - part
    return decoded, rate, 2 * train.shape[-1] * sum(sizes)


def candidates(train, test, var, width, interleave, residual, iterations, segments, noise=NOISE):
    order = coordinate_order(var, width, interleave)
    inverse = order.argsort(-1)
    fit = group_rows(train, order, width)
    held = group_rows(test, order, width)
    # Gaussian reverse water filling supplies a book-size grid, not a distortion estimate.
    power = var.gather(1, order).reshape(-1, width).clamp_min(1e-12)
    max_bits = min(10, int(math.log2(fit.shape[1])))
    cap = min(16, 2 * max_bits) if residual else max_bits
    sizes = torch.stack([(0.5 * (power / target).log2().clamp_min(0).sum(-1)).round().clamp(0, cap)
                         for target in noise]).int().cpu()
    rec = held.new_empty(len(noise), *held.shape)
    rates = held.new_zeros(len(noise), dtype=torch.float64)
    assets = [0] * len(noise)
    for bits in sizes.unique().tolist():
        used = sizes == bits
        books = used.any(0).nonzero().flatten()
        k = 1 << ((bits + 1) // 2 if residual else bits)
        rows = min(fit.shape[1], max(384, 12 * k))
        # Bound the largest distance matrix to roughly 96 MiB.
        batch = max(1, min(128, (24 << 20) // (k * max(held.shape[1], rows))))
        for chunk in books.split(batch):
            gpu = chunk.to(test.device, non_blocking=True)
            decoded, rate, nbytes = fit_codes(fit[gpu, :rows], held[gpu], bits, residual, iterations, segments)
            for i, needed in enumerate(used[:, chunk]):
                local = needed.nonzero().flatten()
                if len(local):
                    take = local.to(test.device, non_blocking=True)
                    dst = gpu[take]
                    rec[i, dst] = decoded[take]
                    rates[i] += rate[take].sum()
                    assets[i] += len(local) * (nbytes + 1)  # one size byte per subvector
    for y, rate, size in zip(rec, rates, assets):
        yield ungroup_rows(y, inverse), rate, size


@dataclass
class Logits:
    basis: torch.Tensor
    mu: torch.Tensor
    scale: torch.Tensor
    trig: tuple
    query: torch.Tensor
    visible: torch.Tensor
    reference: torch.Tensor

    @classmethod
    def from_cache(cls, basis, mu, scale, trig, q, qpos, key):
        heads, n, d = key.shape
        # The cache groups consecutive query heads under the same KV head.
        query = q.reshape(heads, -1, d).float()
        positions = torch.arange(v10.SINK, v10.SINK + n, device=q.device)
        visible = qpos.repeat(q.shape[0] // heads)[:, None] >= positions
        reference = (query @ key.float().transpose(1, 2)).masked_fill(~visible, 0)
        return cls(basis, mu.float(), scale.float(), tuple(t[v10.SINK:] for t in trig), query, visible, reference)

    def squared_error(self, y):
        raw = (y @ self.basis.transpose(1, 2)) * self.scale[:, None, None] + self.mu[:, None]
        key = v10.rope(raw.transpose(0, 1), *self.trig).transpose(0, 1).bfloat16().float()
        diff = (self.query @ key.transpose(1, 2) - self.reference).masked_fill(~self.visible, 0)
        return diff.square().sum(dtype=torch.float64)


def prefill(model, ids, qpos):
    from transformers import DynamicCache
    from transformers.models.qwen3.modeling_qwen3 import rotate_half

    cache = DynamicCache()
    queries, hooks = {}, []
    if qpos is not None:
        # Tap the actual q_norm output. The enclosing attention provides the actual RoPE tensors.
        trig = {}
        for i, layer in enumerate(model.model.layers):
            def rotations(mod, args, kwargs, i=i):
                trig[i] = tuple(t[:, qpos, None] for t in kwargs["position_embeddings"])

            def capture(mod, args, out, i=i):
                cos, sin = trig.pop(i)
                q = out[:, qpos]
                queries[i] = (q * cos + rotate_half(q) * sin)[0].transpose(0, 1).contiguous()

            hooks.append(layer.self_attn.register_forward_pre_hook(rotations, with_kwargs=True))
            hooks.append(layer.self_attn.q_norm.register_forward_hook(capture))
    try:
        model.model(input_ids=ids, past_key_values=cache, use_cache=True)
    finally:
        for hook in hooks:
            hook.remove()
    return cache_kv(cache), queries


def collect(model, segments, basis, args, gen):
    layers = basis.shape[0]
    blocks = [[([], [], []) for _ in range(2)] for _ in range(layers)]
    device = basis.device
    n = len(segments[0])
    trig = v10.rope_cos_sin(n, basis.shape[-1], device)
    qpos = torch.linspace(v10.SINK, n - 1, args.queries, device=device).round().long()
    for i, ids in enumerate(segments):
        calibration = i < args.cal_segments
        kv, queries = prefill(model, torch.tensor([ids], device=device), None if calibration else qpos)
        if calibration:
            sample = torch.randperm(n - v10.SINK, generator=gen)[:args.fit_per_segment].to(device)
        for l, pair in enumerate(kv):
            for j, cache in enumerate(pair):
                fit, held, logits = blocks[l][j]
                y, mu, scale = transform(cache, basis[l, j], j, trig)
                if calibration:
                    fit.append(y[:, sample])
                else:
                    held.append(y)
                    if j == 0:
                        logits.append(Logits.from_cache(basis[l, j], mu, scale, trig, queries[l], qpos,
                                                        cache[0, :, v10.SINK:]))
        del kv, queries
        print(f"prefill {i + 1}/{len(segments)}", flush=True)
    return blocks


def measure(blocks, var, iterations, gen, noise=NOISE):
    layers, _, heads, dim = var.shape
    segments = len(blocks[0][0][1])
    n = blocks[0][0][1][0].shape[1]
    count = layers * segments * n * heads * dim
    hist = torch.zeros(2, 2, segments, 25, 256, dtype=torch.int64, device=var.device)
    ref_energy = sum(log.reference.square().sum(dtype=torch.float64)
                     for layer in blocks for log in layer[0][2])
    totals = {}

    def record(arm, kind, setting, test, decoded, logits, rate, size):
        key = arm, kind, setting
        if key not in totals:
            totals[key] = [test.new_zeros(dim + 2, dtype=torch.float64), 0]
        sums = totals[key][0]
        sums[:dim] += (decoded - test).square().sum((0, 1), dtype=torch.float64)
        for log, segment in zip(logits, decoded.split(n, dim=1)):
            sums[dim] += log.squared_error(segment)
        sums[-1] += rate
        totals[key][1] += size

    start = time.monotonic()
    for l, layer in enumerate(blocks):
        for j, (fit, held, logits) in enumerate(layer):
            train = torch.cat(fit, dim=1)
            train = train[:, torch.randperm(train.shape[1], generator=gen).to(train.device)]
            test = torch.cat(held, dim=1)
            for b, steps in enumerate(STEPS):
                decoded = []
                for s, y in enumerate(held):
                    rec, counts = uniform(y, var[l, j], steps[j], j, min(v10.TAIL, n))
                    hist[b, j, s] += counts
                    decoded.append(rec)
                record("uniform", j, steps[j], test, torch.cat(decoded, 1), logits, 0, 0)
            for width, residual in ((1, False), (2, False), (4, False), (8, False), (8, True)):
                for interleave in ((False,) if width == 1 else (False, True)):
                    arm = "Lloyd-Max" if width == 1 else (
                        f"{'RVQ' if residual else 'PQ'}{width}-{'interleaved' if interleave else 'adjacent'}")
                    points = candidates(train, test, var[l, j], width, interleave, residual, iterations, segments, noise)
                    for target, (rec, rate, size) in zip(noise, points, strict=True):
                        record(arm, j, target, test, rec, logits, rate, size)
        if var.is_cuda:
            torch.cuda.synchronize()
        print(f"scored layer {l + 1}/{layers} in {time.monotonic() - start:.1f}s cumulative", flush=True)

    groups = {}
    for b, steps in enumerate(STEPS):
        for j, step in enumerate(steps):
            c = hist[b, j]
            h = entropy_bits(c)
            escapes = c[..., -1]
            totals["uniform", j, step][0][-1] = (h + 16 * escapes).sum()
            nsym = c.sum(-1)
            groups[f"{'KV'[j]}-{step}"] = dict(group_ids=list(range(25 * j, 25 * j + 25)),
                                                symbol_counts=nsym.tolist(), entropy_bits=h.tolist(),
                                                bits_per_symbol=(h / nsym.clamp_min(1)).tolist(),
                                                escapes=escapes.tolist())
    energy = float(ref_energy)
    if not math.isfinite(energy) or energy <= 0:
        raise ValueError("no finite positive reference logit energy")
    curves = {}
    for (arm, j, setting), (sums, size) in totals.items():
        sse, logit_sse, bits = sums[:dim], float(sums[dim]), float(sums[-1])
        point = dict(setting=setting, bits=bits / count, mse=float(sse.sum()) / count,
                     mse_by_coefficient=(sse / (count // dim)).tolist(),
                     logit=math.sqrt(logit_sse / energy) if j == 0 else None, asset_bytes=size)
        curves.setdefault(arm, {}).setdefault("KV"[j], []).append(point)
    return curves, groups, count


def matched_rate(points, metric, target):
    # Interpolate the measured nondominated RD points, without extrapolating.
    ordered = sorted(points, key=lambda p: (p[metric], p["bits"]))
    frontier = []
    for p in ordered:
        if not frontier or p["bits"] < frontier[-1]["bits"]:
            frontier.append(p)
    if target < frontier[0][metric]:
        return None
    for a, b in zip(frontier, frontier[1:]):
        if target <= b[metric]:
            power = 2 if metric == "logit" else 1
            lo, hi = a[metric] ** power, b[metric] ** power
            w = (target ** power - lo) / (hi - lo)
            return (1 - w) * a["bits"] + w * b["bits"]
    return frontier[-1]["bits"]  # already beats the target at the cheapest measured point


def comparisons(curves):
    summaries = []
    for index, steps in enumerate(STEPS):
        base = {kind: next(p for p in curves["uniform"][kind] if p["setting"] == step)
                for kind, step in zip("KV", steps)}
        for arm, kinds in curves.items():
            row = dict(reference=steps, arm=arm, kinds={}, qualifying_pair=None)
            eligible = {}
            for kind, points in kinds.items():
                target = base[kind]
                grid = [target] if arm == "uniform" else points
                feasible = [p for p in grid if p["mse"] <= target["mse"] and
                            (kind == "V" or p["logit"] <= target["logit"])]
                best = min(feasible, key=lambda p: (p["bits"], p["asset_bytes"]), default=None)
                eligible[kind] = [p for p in feasible if target["bits"] > 0 and p["bits"] <= 0.85 * target["bits"]]
                row["kinds"][kind] = dict(
                    mse_bits=matched_rate(grid, "mse", target["mse"]),
                    logit_bits=matched_rate(grid, "logit", target["logit"]) if kind == "K" else None,
                    measured={k: best[k] for k in ("setting", "mse", "logit", "bits", "asset_bytes")} if best else None,
                    saving=1 - best["bits"] / target["bits"] if best and target["bits"] else None,
                    scanned_asset_bytes=[min(p["asset_bytes"] for p in grid), max(p["asset_bytes"] for p in grid)])
            measured = [r["measured"] for r in row["kinds"].values()]
            row["combined_asset_bytes"] = sum(p["asset_bytes"] for p in measured) if all(measured) else None
            if index == 0 and arm.startswith(("PQ", "RVQ")):
                pairs = [(k, v) for k in eligible["K"] for v in eligible["V"]
                         if k["asset_bytes"] + v["asset_bytes"] < 80 * MIB]
                if pairs:
                    k, v = min(pairs, key=lambda pair: sum(p["bits"] for p in pair))
                    row["qualifying_pair"] = dict(k_setting=k["setting"], v_setting=v["setting"],
                                                  k_bits=k["bits"], v_bits=v["bits"],
                                                  asset_bytes=k["asset_bytes"] + v["asset_bytes"])
            summaries.append(row)
    return summaries


def print_table(rows):
    def fmt(x):
        return "   --" if x is None else f"{x:5.3f}"

    print("base K/V   method           kind  bits@MSE bits@logit  actual bits    MSE  logit  save%  book MiB  K+V MiB")
    for row in rows:
        for kind, r in row["kinds"].items():
            p = r["measured"] or {}
            size = p.get("asset_bytes")
            mib = f"{size / MIB:.2f}" if size is not None else "scan %.2f-%.2f" % tuple(
                v / MIB for v in r["scanned_asset_bytes"])
            save = r["saving"]
            total = row["combined_asset_bytes"]
            a, b = row["reference"]
            print(f"{a:.1f}/{b:.1f}    {row['arm']:16} {kind:4}  {fmt(r['mse_bits']):>8} {fmt(r['logit_bits']):>10}"
                  f"  {fmt(p.get('bits')):>11}  {fmt(p.get('mse'))}  {fmt(p.get('logit'))}  "
                  f"{'   --' if save is None else f'{100 * save:5.1f}'}  {mib:>8}  "
                  f"{'--' if total is None else f'{total / MIB:.2f}'}")
    print("Available new assets 86 MiB. Primary gate requires combined K+V books below 80 MiB.")
    winners = [row for row in rows if row["qualifying_pair"]]
    if not winners:
        print("Decision: no measured pair qualifies.")
    for row in winners:
        print(f"Decision: build candidate {row['arm']} {row['qualifying_pair']}")


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--klt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--corpus", choices=("wikitext",), default="wikitext")
    ap.add_argument("--segments", type=int, default=8)
    ap.add_argument("--cal-segments", type=int, default=6)
    ap.add_argument("--length", type=int, default=4096)
    ap.add_argument("--fit-per-segment", type=int, default=1024)
    ap.add_argument("--queries", type=int, default=32)
    ap.add_argument("--iterations", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20)
    args = ap.parse_args()
    if not (0 < args.cal_segments < args.segments and args.iterations > 0 and
            0 < args.queries <= args.length - v10.SINK and 0 < args.fit_per_segment <= args.length - v10.SINK):
        ap.error("need disjoint calibration/test segments and positive sizes fitting the non-sink rows")
    if not torch.cuda.is_available():
        ap.error("run in a CUDA allocation")
    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import AutoModelForCausalLM, AutoTokenizer, __version__ as hf_version

    start = time.monotonic()
    gen = torch.Generator().manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=MREV, local_files_only=True)
    segments = wikitext_segments(tok, args.segments, args.length)
    options = dict(revision=MREV, device_map="cuda", attn_implementation="sdpa", local_files_only=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, **options)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, **options)
    model.eval()
    basis, var = basis_from_store(args.klt, "cuda")
    cfg = model.config
    shape = (cfg.num_hidden_layers, 2, cfg.num_key_value_heads, cfg.head_dim)
    if var.shape != shape or basis.shape != (*shape, cfg.head_dim) or cfg.head_dim != 128:
        raise ValueError(f"unexpected head_all shape for Qwen3-8B: {basis.shape}, {var.shape}")
    blocks = collect(model, segments, basis, args, gen)
    del model
    torch.cuda.empty_cache()
    curves, groups, count = measure(blocks, var, args.iterations, gen)
    summary = comparisons(curves)
    repo, shard, _ = FILES[0]
    report = dict(model=MODEL, revision=MREV, corpus=repo, shard=shard, corpus_revision=REV[repo],
                  basis="head_all/int8+QR", selection="all non-sink rows", tail=v10.TAIL,
                  config={k: v for k, v in vars(args).items() if k not in ("klt", "out")},
                  shape=shape, noise_grid=NOISE, scalars_per_kind=count, centroid_dtype="float16",
                  rate_unit="empirical bits per non-sink scalar", available_asset_bytes=86 * MIB,
                  build_asset_limit_exclusive_bytes=80 * MIB,
                  gpu=torch.cuda.get_device_name(), torch_version=str(torch.__version__), transformers=hf_version,
                  elapsed_seconds=time.monotonic() - start, uniform_groups_by_segment=groups, curves=curves,
                  comparisons=summary, build=any(r["qualifying_pair"] for r in summary))
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print_table(summary)


if __name__ == "__main__":
    main()
