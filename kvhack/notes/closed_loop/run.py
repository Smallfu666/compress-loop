import argparse
import hashlib
import io
import os
from pathlib import Path

import pyarrow.parquet as pq
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

import harness
from notes.context_ar2.run import panel, record
from solutions import closed_loop as codec, identity, palu_ar2


def calibration(model, tok):
    source = Path(harness.DATA) / "wikitext-2-raw-v1/train-00000-of-00001.parquet"
    text = "\n".join(pq.read_table(source, columns=["text"])["text"].to_pylist()[:4000])
    ids = tok(text, add_special_tokens=False, return_tensors="pt").input_ids[0, :16384].cuda()
    rows = []
    sensitivity = torch.zeros(36, 16, device="cuda")
    for i, seq in enumerate(ids.view(8, 2048)):
        harness.ST.update(mode="prefill", queries={}, masks={}, W=1)
        cache = DynamicCache()
        model(input_ids=seq[None, :1792], past_key_values=cache, use_cache=True, logits_to_keep=1)
        kv = [(layer.keys, layer.values) for layer in cache.layers]
        x = torch.cat([palu_ar2.stream(kv, j) for j in range(2)], dim=2)
        if i == 7:
            break
        rows.append(x)
        with torch.enable_grad():
            inputs = [v.requires_grad_(True) for pair in kv for v in pair]
            tail = seq[None, 1792:]
            loss = model(input_ids=tail, past_key_values=cache, use_cache=True, labels=tail).loss
            grads = torch.autograd.grad(loss, inputs)
        sensitivity += torch.stack([g[0, :, 1:].float().square().mean((1, 2))
                                    for g in grads]).view(36, 16)
        del grads, inputs, loss, cache, kv
    train = torch.cat(rows, 1)
    var = train.var(1).view(36, 16, 128).mean(2).clamp_min(1e-10)
    impact = (var * sensitivity).sqrt()
    assert torch.isfinite(impact).all() and impact.median() > 0
    weight = (impact / impact.median()).sqrt().clamp(.5, 2.)
    return train, x, (weight * var.rsqrt()).repeat_interleave(128, 1)


def check(encoder, decoder, bits, held):
    assert encoder is not decoder and sum(encoder.splits) == bits
    for n in (1, 17):
        kv = [tuple(torch.randn(1, 8, n, 128, device="cuda", dtype=torch.bfloat16)
                    for _ in range(2)) for _ in range(36)]
        buf, trace = io.BytesIO(), []
        torch.save(encoder.compress(kv, None, None, trace=trace), buf)
        buf.seek(0)
        wire = torch.load(buf, weights_only=True)
        if n > 1:
            assert wire[1].dtype == torch.uint8 and wire[1].shape == (n - 1, bits // 8)
            replay = []
            decoder._loop(n - 1, packed=wire[1], trace=replay)
            assert len(trace) == len(replay) == 36
            assert all(torch.equal(a, b) for a, b in zip(trace, replay))
        for src, dst in zip(kv, decoder.decompress(wire), strict=True):
            for a, b in zip(src, dst, strict=True):
                assert b.shape == a.shape and a.dtype == b.dtype and torch.isfinite(b).all()
                assert torch.equal(a[:, :, 0], b[:, :, 0])
    n = held.size(1)
    packed = encoder._loop(n, rows=iter(held))
    rec = torch.stack(decoder._loop(n, packed=packed))
    residual = (held - rec).square().mean(1).view(36, 2, -1).sum((0, 2))
    power = held.square().mean(1).view(36, 2, -1).sum((0, 2))
    return (residual / power).tolist()


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--confirm", action="store_true")
    p.add_argument("--bits", type=int, default=2432)
    p.add_argument("--assets", type=Path, required=True)
    args = p.parse_args()
    assert harness.PROTOCOL == "agnostic:mask=normal" and not os.environ.get("KVH_SDPA")
    lengths, skip = ([4096, 8192, 16384], 13) if args.confirm else ([4096], 8)
    items, hashes = panel(lengths, 1, skip)
    if args.confirm:
        assert set(hashes).isdisjoint(panel([4096], 2, 8)[1])
    else:
        args.assets.mkdir(exist_ok=False)
    path = os.environ["AR_MODEL"]
    torch.manual_seed(241)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda",
                                                local_files_only=True, attn_implementation="kvh").eval()
    model.requires_grad_(False)
    record("setup", protocol=harness.PROTOCOL, bits=args.bits, lengths=lengths, skip=skip,
           gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
           transformers=transformers.__version__, count=len(items))
    if not args.confirm:
        train, held, scale = calibration(model, tok)
        record("calibration", train=train.size(1), held=held.size(1))
    arms = {"identity": (identity.KVCompressor(model, tok), identity.KVCompressor(model, tok))}
    sizes = {"identity": 0}
    for lag in ([1, 2] if args.confirm else [0, 1, 2]):
        name = f"ar{lag}"
        asset = args.assets / (name + ".pt")
        if not args.confirm:
            torch.manual_seed(241)
            torch.save(codec.fit(train, lag, scale, args.bits), asset)
        sizes[name] = asset.stat().st_size
        assert sizes[name] <= 100 * 1024**2
        pair = codec.KVCompressor(asset), codec.KVCompressor(asset)
        assert sum(pair[1].splits) == args.bits
        nmse = None if args.confirm else check(*pair, args.bits, held)
        record("contract", arm=name, asset=sizes[name], nmse=nmse,
               sha256=hashlib.sha256(asset.read_bytes()).hexdigest())
        arms[name] = pair
    if not args.confirm:
        del train, held, scale
    harness.check_hooks(model)
    scores = {name: [] for name in arms}
    for index, (item, digest) in enumerate(zip(items, hashes)):
        for name, pair in arms.items():
            row = harness.run_item(model, tok, *pair, item)
            assert row["kept_frac"] == 1 and not harness.ST["masks"]
            assert row["id"] == item["id"] and row["nbytes"] > 0
            result = {k: row[k] for k in ("id", "task", "length", "n", "orig", "nbytes", "score",
                                          "t_prefill", "t_compress", "t_decompress", "t_decode", "t_total")}
            scores[name].append(result)
            assert row["orig"] == scores["identity"][index]["orig"]
            record("item", arm=name, index=index, item_hash=digest, **result)
        assert len({scores[a][index]["nbytes"] for a in arms if a != "identity"}) == 1
    full = sum(r["score"] for r in scores["identity"])
    assert full > 0
    for name, rows in scores.items():
        assert len(rows) == len(items)
        orig = sum(r["orig"] for r in rows)
        paid = sum(r["nbytes"] for r in rows)
        total = sum(r["score"] for r in rows)
        record("result", arm=name, n=len(rows), score=total, full=full, P=100 * total / full,
               orig=orig, payload=paid, ratio=orig / paid, including_asset=orig / (paid + sizes[name]),
               worst=max(r["t_total"] for r in rows))
    record("complete", count=sum(map(len, scores.values())), peak_allocated=torch.cuda.max_memory_allocated())


if __name__ == "__main__":
    main()
