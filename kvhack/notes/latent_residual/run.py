"""Paired, question-agnostic RULER evaluation for #247 and #249."""
import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path

import torch

import harness
from notes.closed_loop.diagnose import fingerprint
from notes.latent_residual import conditional
from notes.context_ar2.run import ASSET_SHA, panel, record
from solutions import identity, latent_residual as codec


def contract(encoder, decoder, name, spec, out):
    assert encoder is not decoder
    if spec.get("target") is not None:
        x = 9 * torch.randn(19, 64, device="cuda")
        packed = codec._band_encode(x, spec["step"], spec["target"], torch.int16)
        delta = packed[2]
        assert 3.0 <= delta <= 9.0
        decoded = codec._band_decode(*packed, 64, x.device)
        assert torch.equal(decoded, (x / delta).round() * delta)
    if spec.get("query_weight"):
        u = torch.linalg.qr(torch.randn(1024, 16, device="cuda")).Q
        scale = torch.ones(1024, device="cuda")
        q = torch.randn(1, 32, 17, 128, device="cuda")
        assert codec._analysis(u, scale, [q], 0) is u
        corrected = codec._analysis(u, scale, [q], 1.0)
        torch.testing.assert_close(corrected, codec._analysis(u, scale, [q.roll(64, -1)], 1.0))
        w = q.reshape(8, 4, 17, 2, 64).square().mean((1, 2, 3)).repeat(1, 2).flatten()
        w /= w.mean()
        x = torch.randn(7, 1024, device="cuda")
        z = x @ corrected
        assert (z - x @ u + ((z @ u.T - x) * w) @ u).abs().amax() < 1e-4
    if spec.get("haar"):
        x = torch.randn(17, 64, device="cuda")
        original = x.clone()
        sizes = [1, 7, 4, 5]
        roots, plan = codec._tree(list(range(16, -1, -1)), sizes, x.device)
        assert len(roots) + sum(len(level[0]) for level in plan) == len(x)
        codec._rotate(x, plan)
        torch.testing.assert_close(x.norm(), original.norm())
        means = [group.sum(0) / math.sqrt(len(group)) for group in original.flip(0).split(sizes)]
        torch.testing.assert_close(x[roots], torch.stack(means))
        codec._rotate(x, reversed(plan))
        torch.testing.assert_close(x, original)
        if spec.get("protect") is not None:
            flags = torch.arange(17) % 3 == 0
            (roots, plan), scale = codec._plan(list(range(17)), sizes, x.device, flags, spec["step"])
            scaled = original * scale
            codec._rotate(scaled, plan)
            means = [(a * s.square()).sum(0) / s.norm()
                     for a, s in zip(original.split(sizes), scale.split(sizes), strict=True)]
            torch.testing.assert_close(scaled[roots], torch.stack(means))
            codec._rotate(scaled, reversed(plan))
            torch.testing.assert_close(scaled / scale, original)
    cases = ((1, False), (17, False), (17, True))
    if "p82" in spec:
        cases = ((17, False), (4096, True))
        depth = conditional.DEPTH[name]
        if depth:
            order, sizes = conditional.layout(torch.tensor([7, 1, 7, 1, 7, 2, 1]), depth)
            assert sorted(sizes.tolist()) == ([1, 3, 3] if depth == 1 else [1, 1, 1, 2, 2])
            _, plan = codec._tree(order.tolist(), sizes.tolist(), "cuda")
            x = torch.randn(7, 11, device="cuda")
            original = x.clone()
            codec._rotate(x, plan)
            codec._rotate(x, reversed(plan))
            torch.testing.assert_close(x, original)
    for n, repeat in cases:
        kv = [tuple(torch.randn(1, 8, n, 128, device="cuda", dtype=torch.bfloat16)
                    for _ in range(2)) for _ in range(36)]
        ids = torch.arange(n, device="cuda")[None]
        if repeat:
            ids = ids % 3
        queries = None
        if spec.get("query_weight") and repeat:
            queries = [torch.randn(1, 32, n, 128, device="cuda", dtype=torch.bfloat16) for _ in kv]
        if "p82" in spec:
            queries = [torch.randn(1, 32, min(n, 128), 128, device="cuda", dtype=torch.bfloat16) for _ in kv]
        info = {"input_ids": ids, "context_length": n}
        buf = io.BytesIO()
        torch.save(encoder.compress(kv, queries, info), buf)
        buf.seek(0)
        restored = decoder.decompress(torch.load(buf, weights_only=True))
        if "p82" in spec and depth:
            assert not hasattr(encoder, "plan") and not hasattr(decoder, "plan")
            if not repeat:
                baseline = conditional.factory(Path(os.environ["AR_P82"]))(None, None, p82="p82")
                reference = baseline.decompress(baseline.compress(kv, queries, info))
                assert fingerprint(reference) == fingerprint(restored)
        for src, dst in zip(kv, restored, strict=True):
            for a, b in zip(src, dst, strict=True):
                assert b.shape == a.shape and b.dtype == a.dtype and torch.isfinite(b).all()
                assert torch.equal(a[:, :, 0].view(torch.int16), b[:, :, 0].view(torch.int16))
        if repeat and out is not None:
            with (out / "wire.pt").open("xb") as stream:
                stream.write(buf.getbuffer())
            with (out / "arm.json").open("x") as stream:
                json.dump(spec, stream)
            record("diagnostic", arm=name, n=n, payload=buf.getbuffer().nbytes, expected=fingerprint(restored))
    record("contract", arm=name, lengths=sorted({n for n, _ in cases}), repeated=True, unique=True)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--arms", help="step:boost:0|1, key_step:value_step_ratio:h[:weight], "
                        "coarse_step:fraction:w[:weight], bytes_per_token:fraction:a[:weight], fp32 "
                        "or P82 release arms p82,p82tree,p82pair")
    parser.add_argument("--lengths", default="4096")
    parser.add_argument("--skip", type=int, default=8)
    parser.add_argument("--decode", action="store_true")
    args = parser.parse_args()
    out = Path(os.environ["AR_OUT"])
    if any(v for k, v in os.environ.items() if k.startswith("KVH_PCA_") and k != "KVH_PCA_ASSETS"):
        parser.error("unset PCA overrides for the frozen v17 basis")
    use_p82 = "AR_P82" in os.environ
    if use_p82:
        root = Path(os.environ["AR_P82"])
        make = conditional.factory(root)
        size, digest = (root / "assets.pt").stat().st_size, conditional.ASSET
    else:
        make = codec.KVCompressor
        asset = Path(os.environ["KVH_PCA_ASSETS"])
        size, digest = asset.stat().st_size, ASSET_SHA
        if size != 90565941 or hashlib.sha256(asset.read_bytes()).hexdigest() != digest:
            parser.error("wrong v17 asset size or SHA256")
    if args.decode:
        decoder = make(None, None, **json.loads((out / "arm.json").read_text()))
        wire = torch.load(out / "wire.pt", map_location="cpu", weights_only=True)
        print(fingerprint(decoder.decompress(wire)))
        return

    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not args.arms:
        parser.error("--arms is required for evaluation")
    specs = {}
    try:
        lengths = [int(x) for x in args.lengths.split(",")]
        for name in args.arms.split(","):
            if use_p82:
                if name not in conditional.DEPTH or name in specs:
                    parser.error(f"invalid or duplicate P82 arm {name}")
                specs[name] = dict(p82=name)
                continue
            if name == "fp32":
                if name in specs:
                    parser.error(f"duplicate arm {name}")
                specs[name] = dict(step=1, boost=1, residual=False, haar=False, project_only=True)
                continue
            step, boost, residual, *weight = name.split(":")
            spec = dict(step=float(step), boost=float(boost), residual=residual != "0", haar=residual == "h")
            if weight:
                if len(weight) != 1 or residual not in ("w", "h", "a") or not 0 < float(weight[0]) < math.inf:
                    parser.error(f"invalid query weighting {name}")
                spec["query_weight"] = float(weight[0])
            if residual == "a":
                if not 0 <= spec["step"] < math.inf:
                    parser.error(f"invalid rate {name}")
                spec.update(target=spec["step"], step=6.3)
            if residual in ("w", "a"):
                spec.update(haar=True, boost=1.0, protect=float(boost))
                if not 0 <= spec["protect"] <= 1 or spec["step"] < codec.BASE_STEP:
                    parser.error(f"invalid priority fraction or coarse step {name}")
            if residual not in ("0", "1", "h", "w", "a") or not all(0 < spec[k] < math.inf for k in ("step", "boost")):
                parser.error(f"invalid arm {name}")
            if not spec["haar"] and spec["boost"] < 1:
                parser.error("dictionary boost must be at least one")
            if spec in specs.values():
                parser.error(f"duplicate arm {name}")
            specs[name] = spec
    except ValueError as exc:
        parser.error(str(exc))
    if args.skip < 0 or len(set(lengths)) != len(lengths) or not set(lengths) <= {4096, 8192, 16384}:
        parser.error("expected nonnegative skip and distinct RULER lengths")
    out.mkdir(exist_ok=True)
    if (out / "wire.pt").exists() or (out / "arm.json").exists():
        parser.error("use a fresh AR_OUT for each run")
    assert harness.PROTOCOL == "agnostic:mask=normal" and not os.environ.get("KVH_SDPA")
    assert os.environ["KVH_DATA"] == harness.DATA
    items, hashes = panel(lengths, 1, args.skip)
    if args.skip == 13:
        assert set(hashes).isdisjoint(panel([4096], 1, 8)[1])
    torch.manual_seed(247)
    path = os.environ["AR_MODEL"]
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda",
                                                local_files_only=True, attn_implementation="kvh").eval()
    record("setup", protocol=harness.PROTOCOL, arms=["identity", *specs], seed=247, panel_seed="kvh",
           lengths=lengths, skip=args.skip, per_task=1, count=len(items), asset=size, sha256=digest,
           gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
           transformers=transformers.__version__)
    arms = {"identity": (identity.KVCompressor(model, tok), identity.KVCompressor(model, tok))}
    diagnostic = next((name for name, spec in specs.items() if spec.get("residual", use_p82)), next(iter(specs)))
    for name, spec in specs.items():
        pair = tuple(make(model, tok, **spec) for _ in range(2))
        contract(*pair, name, spec, out if name == diagnostic else None)
        arms[name] = pair
    harness.check_hooks(model)
    scores = {name: [] for name in arms}
    for index, (item, digest) in enumerate(zip(items, hashes, strict=True)):
        for name, pair in arms.items():
            row = harness.run_item(model, tok, *pair, item)
            harness.check_hooks(model)
            assert row["kept_frac"] == 1 and not harness.ST["masks"] and harness.ST["observe"] is None
            assert row["id"] == item["id"] and row["nbytes"] > 0 and row["orig"] > 0
            result = {k: row[k] for k in ("id", "task", "length", "n", "orig", "nbytes", "score",
                                          "t_prefill", "t_compress", "t_decompress", "t_decode", "t_total")}
            scores[name].append(result)
            base = scores["identity"][index]
            assert (row["n"], row["orig"]) == (base["n"], base["orig"])
            record("item", arm=name, index=index, item_hash=digest, **result)

    assert all(len(rows) == len(items) for rows in scores.values())
    for scope in ("full", "actual_prefix"):
        indices = [i for i, r in enumerate(scores["identity"])
                   if scope == "full" or 4096 <= r["n"] <= 16384]
        full = sum(scores["identity"][i]["score"] for i in indices)
        for name, results in scores.items():
            rows = [results[i] for i in indices]
            orig = sum(r["orig"] for r in rows)
            paid = sum(r["nbytes"] for r in rows)
            total = sum(r["score"] for r in rows)
            fixed = 0 if name == "identity" else size
            record("result", scope=scope, arm=name, n=len(rows), score=total, full=full,
                   P=100 * total / full if full else None, orig=orig, payload=paid, asset=fixed,
                   ratio=orig / paid if paid else None, including_asset=orig / (paid + fixed) if paid else None,
                   worst=max((r["t_total"] for r in rows), default=None))
    record("complete", count=sum(map(len, scores.values())), peak_allocated=torch.cuda.max_memory_allocated())


if __name__ == "__main__":
    main()
