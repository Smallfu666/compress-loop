import hashlib
import io
import json
import os
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

import harness
from solutions import identity, palu_ar2 as codec

OUT = Path(os.environ["AR_OUT"])


def record(event, **data):
    print(json.dumps(dict(event=event, **data), allow_nan=False), flush=True)


def calibration(model, tokenizer):
    source = Path(harness.DATA) / "wikitext-2-raw-v1/train-00000-of-00001.parquet"
    text = "\n".join(pq.read_table(source, columns=["text"])["text"].to_pylist()[:4000])
    ids = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids[0]
    assert ids.numel() >= 16384
    rows = [[], []]
    for chunk in ids[:16384].view(8, 2048):
        harness.ST.update(mode="prefill", queries={}, masks={}, W=1)
        cache = DynamicCache()
        model(input_ids=chunk[None].cuda(), past_key_values=cache, use_cache=True, logits_to_keep=1)
        kv = [(layer.keys, layer.values) for layer in cache.layers]
        assert len(kv) == 36
        for j in range(2):
            rows[j].append(codec.stream(kv, j))
    return [torch.cat(parts, dim=1) for parts in rows]


def contract(encoder, decoder):
    t = torch.randn(2, 37, 8, 128, device="cuda")
    torch.testing.assert_close(codec.rotate(codec.rotate(t, False), True), t, atol=2e-6, rtol=1e-5)
    words = torch.tensor([[-0.5, -1.5, 0.5, 1.5]], device="cuda")
    packed = codec.pack(words)
    assert packed[0].item() == 228
    assert torch.equal(codec.unpack(packed).sign(), words.sign())
    for n in (1, 17):
        kv = [tuple(torch.randn(1, 8, n, 128, device="cuda", dtype=torch.bfloat16)
                    for _ in range(2)) for _ in range(36)]
        buf = io.BytesIO()
        torch.save(encoder.compress(kv, None, None), buf)
        wire = torch.load(io.BytesIO(buf.getvalue()), weights_only=True)
        assert sum(code.numel() * code.element_size() for pair in wire[1]
                   for code in pair) == (n - 1) * 260
        recovered = decoder.decompress(wire)
        assert len(recovered) == 36 and decoder.analysis is None
        for pair, out in zip(kv, recovered):
            for a, b in zip(pair, out):
                assert b.shape == a.shape and b.dtype == a.dtype
                assert torch.isfinite(b).all() and torch.equal(a[:, :, 0], b[:, :, 0])
    for a in decoder.assets:
        if not a["pred"]:
            continue
        delta = codec.decode_basis(a)[:, :5]
        out = codec.synthesize(delta, a["pred"])
        assert not torch.allclose(out[2], delta[2])
        torch.testing.assert_close(out[2], codec.predict([out[0], out[1]], a["pred"][0]) + delta[2])


def diagnostic(assets, heldout):
    metrics = []
    for j, a in enumerate(assets):
        x = (heldout[j] - a["mu"]) / a["scale"]
        z = x.transpose(0, 1).flatten(1) @ codec.analysis_matrix(a)
        z = codec.unpack(codec.pack(z / a["std"])) * a["std"]
        dx = z @ codec.decode_basis(a)
        rec = codec.synthesize(dx, a["pred"])
        truth = x[2:]
        den = truth.square().mean()
        metrics.append(dict(before=float((truth - (rec - dx)[2:]).square().mean() / den),
                            after=float((truth - rec[2:]).square().mean() / den)))
    return metrics


@torch.no_grad()
def main():
    assert harness.PROTOCOL == "agnostic:mask=normal"
    OUT.mkdir(exist_ok=False)
    torch.manual_seed(237)
    model_path = os.environ["AR_MODEL"]
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, device_map="cuda",
                                                local_files_only=True, attn_implementation="kvh").eval()
    items = harness.load_items([4096], 2, "kvh", 8)
    ids = [harness.item_identity(x) for x in items]
    assert len(items) == len(set(ids)) == 26
    record("setup", torch=torch.__version__, transformers=transformers.__version__,
           gpu=torch.cuda.get_device_name(), protocol=harness.PROTOCOL,
           items=hashlib.sha256("".join(ids).encode()).hexdigest())
    samples = calibration(model, tok)
    train = [x[:, :-2047].contiguous() for x in samples]
    heldout = [x[:, -2047:].contiguous() for x in samples]
    del samples
    record("calibration", train=train[0].shape[1], heldout=heldout[0].shape[1])
    arms = {"identity": (identity.KVCompressor(model, tok), identity.KVCompressor(model, tok))}
    sizes = {}
    for lag in (0, 1, 2):
        torch.manual_seed(237)
        start = time.monotonic()
        name = f"ar{lag}"
        path = OUT / (name + ".pt")
        asset = [codec.fit(x, lag, r) for x, r in zip(train, (640, 384))]
        torch.save(asset, path)
        sizes[name] = path.stat().st_size
        assert sizes[name] < 100 * 1024**2
        del asset
        pair = tuple(codec.KVCompressor(model, tok, path) for _ in range(2))
        contract(*pair)
        arms[name] = pair
        diag = diagnostic(pair[1].assets, heldout)
        record("fit", arm=name, asset=sizes[name], seconds=time.monotonic() - start, nmse=diag,
               sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    del train, heldout
    scores = {name: [] for name in arms}
    for idx, item in enumerate(items):
        for name, (encoder, decoder) in arms.items():
            row = harness.run_item(model, tok, encoder, decoder, item)
            assert row["kept_frac"] == 1 and row["nbytes"] > 0
            scores[name].append(row)
            record("item", arm=name, index=idx, **{k: row[k] for k in
                   ("id", "n", "score", "orig", "nbytes", "t_total", "t_compress", "t_decompress")})
        assert len({scores[name][-1]["nbytes"] for name in sizes}) == 1
    base = sum(row["score"] for row in scores["identity"])
    assert base > 0
    for name, rows in scores.items():
        orig = sum(r["orig"] for r in rows)
        payload = sum(r["nbytes"] for r in rows)
        total = sum(r["score"] for r in rows)
        record("result", arm=name, n=len(rows), score=total, full=base, P=100 * total / base,
               orig=orig, payload=payload, ratio=orig / payload, including_asset=orig / (payload + sizes.get(name, 0)),
               worst=max(r["t_total"] for r in rows),
               worst_codec=max(r["t_compress"] + r["t_decompress"] for r in rows))
    for name in ("ar0", "ar1"):
        delta = [a["score"] - b["score"] for a, b in zip(scores["ar2"], scores[name])]
        record("paired", control=name, wins=sum(d > 0 for d in delta), losses=sum(d < 0 for d in delta),
               ties=sum(d == 0 for d in delta))
    record("complete", peak_allocated=torch.cuda.max_memory_allocated())


if __name__ == "__main__":
    main()
