"""Paired, context-only RULER evaluation for experiment #239."""
import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

import harness
from solutions import context_ar2, identity

ASSET_SHA = "f1ced1ca0886e54a909253f11d1de82d54aafe2518c5919845caa88ffa485d86"


def record(event, **data):
    print(json.dumps(dict(event=event, **data), allow_nan=False), flush=True)


def arguments():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--arms", required=True, help="comma-separated window:step:rank[:weighted][:direct] arms")
    parser.add_argument("--lengths", default="4096")
    parser.add_argument("--skip", type=int, default=8)
    parser.add_argument("--per-task", type=int, default=1)
    args = parser.parse_args()
    if args.skip < 0 or args.per_task < 1:
        parser.error("skip must be nonnegative and per-task positive")
    arms = {}
    try:
        lengths = [int(x) for x in args.lengths.split(",")]
        for name in args.arms.split(","):
            anchor = name.removesuffix(":direct")
            w, s, r = anchor.removesuffix(":weighted").split(":")
            spec = int(w), float(s), int(r), anchor.endswith(":weighted"), anchor == name
            if spec[0] < 0 or spec[2] < 0 or not math.isfinite(spec[1]) or spec[1] <= 0:
                parser.error("window and rank must be nonnegative and step finite and positive")
            if not spec[-1] and not spec[2]:
                parser.error(":direct requires positive rank")
            if spec in arms.values():
                parser.error(f"duplicate arm {name}")
            arms[name] = spec
    except ValueError as exc:
        parser.error(str(exc))
    if len(set(lengths)) != len(lengths) or not set(lengths) <= {4096, 8192, 16384}:
        parser.error("lengths must be distinct RULER sizes (4096,8192,16384)")
    return args, lengths, arms


def panel(lengths, per_task, skip):
    items = harness.load_items(lengths, per_task, "kvh", skip)
    hashes = [harness.item_identity(item) for item in items]
    expected = len(lengths) * len(harness.TASKS) * per_task
    assert len(items) == len(set(hashes)) == len({it["id"] for it in items}) == expected
    return items, hashes


def contract(encoder, decoder):
    assert encoder is not decoder
    for n in (1, 17):
        kv = [tuple(torch.randn(1, 8, n, 128, device="cuda", dtype=torch.bfloat16)
                    for _ in range(2)) for _ in range(36)]
        ids = torch.arange(n, device="cuda")[None] % 3
        buf = io.BytesIO()
        torch.save(encoder.compress(kv, None, {"input_ids": ids, "context_length": n}), buf)
        buf.seek(0)
        wire = torch.load(buf, weights_only=True)
        if encoder.weighted and n > 1:
            mask = wire["weighted"]
            count = wire["anchors"]["n"] - 1
            assert mask.dtype == torch.bool and mask.shape == (count,)
            assert int(mask.sum()) == max(1, round(0.15 * count))
        recovered = decoder.decompress(wire)
        assert len(recovered) == len(kv)
        for pair, out in zip(kv, recovered):
            assert len(out) == 2
            for a, b in zip(pair, out):
                assert b.shape == a.shape and b.dtype == a.dtype and torch.isfinite(b).all()
                assert torch.equal(a[:, :, 0], b[:, :, 0])


@torch.no_grad()
def main():
    args, lengths, specs = arguments()
    assert harness.PROTOCOL == "agnostic:mask=normal" and not os.environ.get("KVH_SDPA")
    assert os.environ["KVH_DATA"] == harness.DATA
    if any(v for k, v in os.environ.items() if k.startswith("KVH_PCA_") and k != "KVH_PCA_ASSETS"):
        raise ValueError("unset PCA overrides for the frozen v17 basis")
    asset = Path(os.environ["KVH_PCA_ASSETS"])
    size = asset.stat().st_size
    if size != 90565941 or hashlib.sha256(asset.read_bytes()).hexdigest() != ASSET_SHA:
        raise ValueError("wrong v17 asset size or SHA256")
    items, hashes = panel(lengths, args.per_task, args.skip)
    if args.skip == 13:
        _, dev = panel([4096], 2, 8)
        assert set(hashes).isdisjoint(dev), "confirmation overlaps development"
        record("disjoint", dev=len(dev), confirmation=len(hashes), overlap=0)

    torch.manual_seed(239)
    path = os.environ["AR_MODEL"]
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda",
                                                local_files_only=True, attn_implementation="kvh").eval()
    record("setup", protocol=harness.PROTOCOL, arms=["identity", *specs], lengths=lengths,
           skip=args.skip, per_task=args.per_task, seed="kvh", items=len(items),
           asset=size, sha256=ASSET_SHA, torch=torch.__version__, transformers=transformers.__version__,
           cuda=torch.version.cuda, gpu=torch.cuda.get_device_name())

    arms = {"identity": (identity.KVCompressor(model, tok), identity.KVCompressor(model, tok))}
    checks = specs.copy()
    for rank in (0, 8):
        if not any(bool(spec[2]) == bool(rank) for spec in specs.values()):
            checks[f"3:3.2:{rank}"] = (3, 3.2, rank, False, True)
    for name, (window, step, rank, weighted, forecast) in checks.items():
        pair = tuple(context_ar2.KVCompressor(model, tok, window=window, step=step, rank=rank,
                                              weighted=weighted, forecast=forecast) for _ in range(2))
        contract(*pair)
        record("contract", arm=name, lengths=[1, 17])
        if name in specs:
            arms[name] = pair
        del pair
    harness.check_hooks(model)

    scores = {name: [] for name in arms}
    for index, (item, digest) in enumerate(zip(items, hashes)):
        sizes = {}
        for name, (encoder, decoder) in arms.items():
            row = harness.run_item(model, tok, encoder, decoder, item)
            assert row["id"] == item["id"] and row["nbytes"] > 0 and row["orig"] > 0
            assert row["kept_frac"] == 1 and not harness.ST["masks"]
            result = {k: row[k] for k in ("id", "task", "length", "n", "orig", "nbytes", "score",
                                          "t_prefill", "t_compress", "t_decompress", "t_decode", "t_total")}
            scores[name].append(result)
            base = scores["identity"][index]
            assert (row["n"], row["orig"]) == (base["n"], base["orig"])
            if name in specs and sizes.setdefault(specs[name][:-1], row["nbytes"]) != row["nbytes"]:
                raise ValueError(f"forecast/direct size mismatch for {name} on {item['id']}")
            record("item", arm=name, index=index, item_hash=digest, **result)

    full = sum(row["score"] for row in scores["identity"])
    assert full > 0
    for name, rows in scores.items():
        assert len(rows) == len(items)
        orig = sum(r["orig"] for r in rows)
        payload = sum(r["nbytes"] for r in rows)
        total = sum(r["score"] for r in rows)
        fixed = 0 if name == "identity" else size
        worst = max(rows, key=lambda r: r["t_total"])
        record("result", arm=name, n=len(rows), score=total, full=full, P=100 * total / full,
               orig=orig, payload=payload, ratio=orig / payload, asset=fixed,
               including_asset=orig / (payload + fixed), worst=worst["t_total"], worst_id=worst["id"],
               worst_codec=max(r["t_compress"] + r["t_decompress"] for r in rows))
    record("complete", count=sum(map(len, scores.values())), peak_allocated=torch.cuda.max_memory_allocated())


if __name__ == "__main__":
    main()
