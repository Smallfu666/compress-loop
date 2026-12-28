import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

import harness
from notes.closed_loop.diagnose import fingerprint
from notes.closed_loop.run import calibration
from notes.context_ar2.run import panel, record
from notes.lag_pq import anchor, codec as legacy, predictor, recall, run
from notes.latent_residual.conditional import load_frozen
from notes.wide_innovation import check, codec, wire
from solutions import identity

ARM = "wide_innovation"
CONTROL = "aligned_pair"
LENGTHS = {"dev": [4096], "short": [4096, 8192], "long": [16384]}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def baseline(out, model=None):
    root = Path(os.environ["AR_P82"])
    ref = out / "reference.pt"
    params, values = root.parent / "params.pt", root.parent / "predictor.pt"
    assert sha(ref) == "a480acd7ef7d9dc63e3627cf29e8f7ffe316b75a62d1463308d7a17e2d09813d"
    assert sum(f.stat().st_size for f in (ref, root / "assets.pt", params, values)) == 103114362
    parent = legacy.factory(load_frozen(root), rate="calibrated", reference=torch.load(ref, weights_only=True),
                            value_model=predictor.load(torch.load(values, weights_only=True)), innovation="band_repack")
    return recall.factory(parent, CONTROL, run.packet_cap(CONTROL), model)(torch.load(params, weights_only=True))


def diagnostic(model, ids, out, pairs):
    for name, (encoder, decoder) in pairs.items():
        path = out / name
        path.mkdir()
        kv = run.prefill(model, ids, getattr(encoder, "query_window", 64))
        queries = [harness.ST["queries"][i] for i in range(36)]
        trace, decoded = [], []
        packet = encoder.compress(kv, queries, {"input_ids": ids[None]}, **({"trace": trace} if name == ARM else {}))
        data = codec.serialize(packet)
        (path / "wire.pt").write_bytes(data)
        restored = decoder.decompress(torch.load(path / "wire.pt", weights_only=True),
                                      **({"trace": decoded} if name == ARM else {}))
        assert torch.equal(codec.sink(kv).view(torch.int16), codec.sink(restored).view(torch.int16))
        assert all(torch.isfinite(t).all() for pair in restored for t in pair)
        if name == ARM:
            assert len(trace) == len(decoded) == 72
            assert all(torch.equal(a, b) for (a, _), b in zip(trace, decoded, strict=True))
            energies = torch.stack([e for _, e in trace]).reshape(36, 2, 6)
            total = energies.sum(0)
            record("feedback", units=len(decoded), matched=True,
                   nmse=(total[:, 1:4] / total[:, :1]).tolist(),
                   uncoded=(1 - total[:, 5] / total[:, 4]).tolist(),
                   per_layer=(energies[:, :, 3] / energies[:, :, 0]).tolist(), **encoder.last_stats)
        else:
            assert sha(path / "wire.pt") == "f87b008d601bc2a1bfca158190d7adbdbf043a4a7085abbf37ae6cacd37e8e35"
        expected = fingerprint(restored)
        (path / "expected").write_text(expected)
        assert len(data) <= 244 * len(ids)
        record("diagnostic", arm=name, expected=expected, n=len(ids), payload=len(data), packet=sha(path / "wire.pt"))


class Capture:
    def __init__(self, decoder):
        self.decoder = decoder

    def decompress(self, packet):
        self.data = codec.serialize(packet)
        self.restored = self.decoder.decompress(packet)
        return self.restored

    def save(self, out, row, stats, confirm):
        assert len(self.data) == row["nbytes"]
        digest = hashlib.sha256(self.data).hexdigest()
        assert stats.get("packet", digest) == digest
        stats["packet"] = digest
        if confirm:
            sample = str(row["length"]) + ("-accepted" if stats["accepted"] else "-fallback")
            path = out / sample
            if not path.exists():
                path.mkdir()
                (path / "wire.pt").write_bytes(self.data)
                expected = fingerprint(self.restored)
                (path / "expected").write_text(expected)
                record("capture", sample=sample, id=row["id"], expected=expected, payload=len(self.data), packet=digest)
        del self.data, self.restored


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("mode", choices=(*LENGTHS, "replay"))
    parser.add_argument("asset", type=Path)
    parser.add_argument("--digest")
    args = parser.parse_args()
    out = Path(os.environ["AR_OUT"])
    asset = args.asset
    dev = args.mode == "dev"
    if not dev:
        assert args.digest and sha(asset) == args.digest
    if args.mode == "replay":
        assert "AR_MODEL" not in os.environ and "KVH_DATA" not in os.environ
        decoder = codec.KVCompressor(asset, args.digest)
        paths = sorted(out.glob("*/wire.pt"))
        assert paths
        for path in paths:
            name = path.parent.name
            reader = baseline(out) if name == CONTROL else decoder
            actual = fingerprint(reader.decompress(torch.load(path, weights_only=True)))
            assert actual == path.with_name("expected").read_text()
            key = "arm" if name in (ARM, CONTROL) else "sample"
            record("replay", **{key: name}, sha256=actual, match=True, packet=sha(path), asset=args.digest if name != CONTROL else None)
        return
    assert harness.PROTOCOL == "agnostic:mask=normal" and not os.environ.get("KVH_SDPA")
    assert torch.cuda.device_count() == 1 and torch.ones(1, device="cuda").item() == 1
    out.mkdir(exist_ok=False)
    check.check_wire()
    skip = 8 if dev else 13
    lengths = LENGTHS[args.mode]
    items, hashes = panel(lengths, 1, skip)
    assert dev or set(hashes).isdisjoint(panel([4096], 1, 8)[1])
    torch.manual_seed(262)
    path = os.environ["AR_MODEL"]
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda",
                                                local_files_only=True, attn_implementation="kvh").eval()
    model.requires_grad_(False)
    record("setup", protocol=harness.PROTOCOL, seed=262, panel_seed="kvh", skip=skip, lengths=lengths,
           disjoint=not dev, gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
           transformers=transformers.__version__)
    pairs = {}
    if dev:
        first, _, _, held = run.windows(tok)
        reference = run.chat_reference(model, tok, first)
        torch.save(reference, out / "reference.pt")
        anchor.check(reference)
        assert not asset.exists()
        start = time.monotonic()
        train, unused, scale = calibration(model, tok)
        assert train.shape == (36, 12537, 2048)
        torch.save(codec.fit(train, scale, reference), asset)
        del train, unused, scale
        record("calibration", rows=12537, seconds=time.monotonic() - start)
        pairs[CONTROL] = baseline(out, model), baseline(out)
    fixed, digest = asset.stat().st_size, sha(asset)
    assert 0 < fixed <= 100 * 2**20
    manifest = dict(version=wire.MAGIC.decode(), file=asset.name, bytes=fixed, sha256=digest, rank=64,
                    widths=[512, 768], units=72, calibration="wikitext-2-raw-v1/train:7x1792", seed=262)
    (out / "manifest.json").write_text(json.dumps(manifest, sort_keys=True) + "\n")
    record("manifest", **manifest)
    record("assets", total=fixed)
    pairs[ARM] = codec.KVCompressor(asset, digest), codec.KVCompressor(asset, digest)
    check.check_feedback(pairs[ARM][0].units)
    record("contract", passed=True, wire=wire.MAGIC.decode())
    if dev:
        diagnostic(model, held, out, pairs)
    harness.check_hooks(model)
    reference = tuple(identity.KVCompressor(model, tok) for _ in range(2))
    groups = {(name, length): [] for name in pairs for length in lengths}
    for item, item_hash in zip(items, hashes, strict=True):
        base = harness.run_item(model, tok, *reference, item)
        for name, (encoder, decoder) in pairs.items():
            capture = Capture(decoder)
            row = harness.run_item(model, tok, encoder, capture, item)
            harness.check_hooks(model)
            assert row["kept_frac"] == 1 and not harness.ST["masks"] and harness.ST["observe"] is None
            assert row["id"] == item["id"] and all(row[k] == base[k] for k in ("id", "n", "orig"))
            assert row["orig"] == 147456 * row["n"] and 0 < row["nbytes"] <= 244 * row["n"]
            row["reference"] = base["score"]
            details = dict(encoder.last_stats)
            capture.save(out, row, details, not dev)
            groups[name, row["length"]].append(row)
            record("item", arm=name, item_hash=item_hash, details=details, **{k: row[k] for k in
                   ("id", "length", "n", "score", "reference", "orig", "nbytes", "t_compress", "t_decompress", "t_total")})
    for (name, length), rows in groups.items():
        run.report(name if dev else f"{name}_{length}", rows, fixed if name == ARM else 103114362)
    record("complete", peak_bytes=torch.cuda.max_memory_allocated())


if __name__ == "__main__":
    main()
