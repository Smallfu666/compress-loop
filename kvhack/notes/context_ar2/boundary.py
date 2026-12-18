"""Post-confirmation WikiText diagnostic. Run encode and decode in separate processes."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import torch

from solutions import context_ar2, corrections

ASSET_SHA = "f1ced1ca0886e54a909253f11d1de82d54aafe2518c5919845caa88ffa485d86"


def encode(directory, arm, spec):
    import pyarrow.parquet as pq
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

    import harness

    assert harness.PROTOCOL == "agnostic:mask=normal" and not os.environ.get("KVH_SDPA")
    directory.mkdir(mode=0o700, exist_ok=False)
    torch.manual_seed(239)
    path = os.environ["AR_MODEL"]
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    source = Path(harness.DATA) / "wikitext-2-raw-v1/train-00000-of-00001.parquet"
    text = "\n".join(pq.read_table(source, columns=["text"])["text"].to_pylist()[:4000])
    ids = tok(text, add_special_tokens=False, return_tensors="pt").input_ids[:, :2048].cuda()
    assert ids.shape == (1, 2048)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda",
                                                local_files_only=True, attn_implementation="kvh").eval()
    codec = context_ar2.KVCompressor(model, tok, **spec)
    state = harness.ST
    state.update(mode="prefill", W=64, queries={}, masks={}, hidden={}, observe=getattr(codec, "observe_prefill", None))
    hooks = []
    cache = DynamicCache()
    try:
        if codec.weighted:
            for i, layer in enumerate(model.model.layers):
                hooks.append(layer.self_attn.register_forward_pre_hook(
                    lambda mod, a, k, i=i: state["hidden"].__setitem__(i, k["hidden_states"].clone()),
                    with_kwargs=True))
        model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    finally:
        for hook in hooks:
            hook.remove()
        state.update(observe=None, hidden={})
    harness.check_hooks(model)
    kv = [(layer.keys, layer.values) for layer in cache.layers]
    assert len(kv) == len(state["queries"]) == 36
    assert not codec.weighted or len(codec.seen) == 36
    queries = [state["queries"][i] for i in range(36)]
    wire = codec.compress(kv, queries, dict(input_ids=ids, context_length=2048, query_window=64))
    with (directory / "forecast.pt").open("wb") as stream:
        torch.save(wire, stream)
    del wire["corrections"]
    base = codec.decompress(wire)
    wire["corrections"] = corrections.encode(kv, base, codec.pca, codec.rank, forecast=False)
    with (directory / "direct.pt").open("wb") as stream:
        torch.save(wire, stream)
    torch.save((arm, [(k.cpu(), v.cpu()) for k, v in kv]), directory / "reference.pt")


def decode(directory, arm, spec):
    outputs = []
    for mode in ("forecast", "direct"):
        codec = context_ar2.KVCompressor(None, None, forecast=mode == "forecast", **spec)
        wire = torch.load(directory / f"{mode}.pt", map_location="cpu", weights_only=True)
        outputs.append(codec.decompress(wire))
        del codec, wire

    # Only after both reconstructions can the measurement access the original cache.
    saved_arm, original = torch.load(directory / "reference.pt", map_location="cpu", weights_only=True)
    assert saved_arm == arm and len(original) == len(outputs[0]) == len(outputs[1]) == 36
    metrics = {}
    for j, kind in enumerate(("K", "V")):
        sums = torch.zeros(4, device="cuda", dtype=torch.float64)
        for layers in zip(original, *outputs):
            ref, forecast, direct = (pair[j].cuda() for pair in layers)
            for x in (ref, forecast, direct):
                assert x.shape == (1, 8, 2048, 128) and x.dtype == torch.bfloat16 and torch.isfinite(x).all()
                assert torch.equal(x[:, :, 0].view(torch.int16), ref[:, :, 0].view(torch.int16))
            r, f, d = (x[:, :, 1:].float() for x in (ref, forecast, direct))
            sums += torch.stack([r.square().sum(), (r - f).square().sum(), (r - d).square().sum(), (f != d).sum()])
        energy, forecast_error, direct_error, different = sums.tolist()
        metrics[kind] = dict(forecast_nmse=forecast_error / energy, direct_nmse=direct_error / energy,
                             different=int(different))
    assert sum(row["different"] for row in metrics.values()) > 0
    return metrics


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("encode", "decode"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("arm")
    args = parser.parse_args()
    w, s, r = args.arm.removesuffix(":weighted").split(":")
    spec = dict(window=int(w), step=float(s), rank=int(r), weighted=args.arm.endswith(":weighted"))
    if spec["rank"] <= 0 or not math.isfinite(spec["step"]):
        parser.error("expected a positive-rank frozen forecast arm")
    if any(v for k, v in os.environ.items() if k.startswith("KVH_PCA_") and k != "KVH_PCA_ASSETS"):
        parser.error("unset PCA overrides")
    if hashlib.sha256(Path(os.environ["KVH_PCA_ASSETS"]).read_bytes()).hexdigest() != ASSET_SHA:
        parser.error("wrong v17 asset SHA256")
    if args.phase == "encode":
        encode(args.directory, args.arm, spec)
    size = (args.directory / "forecast.pt").stat().st_size
    assert size == (args.directory / "direct.pt").stat().st_size > 0
    metrics = decode(args.directory, args.arm, spec) if args.phase == "decode" else {}
    print(json.dumps(dict(phase=args.phase, arm=args.arm, tokens=2048, bytes_each=size, **metrics), allow_nan=False))


if __name__ == "__main__":
    main()
