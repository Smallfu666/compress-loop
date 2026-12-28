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
from notes.context_ar2.run import panel, record
from notes.lag_pq import anchor, run
from notes.learned_innovations import check, codec, wire
from notes.wide_innovation.run import Capture, baseline, sha
from solutions import identity

ARM = "learned_innovations"
FINE = "reinvest_head"
SAME = "repacked"
UNIT = "learned_unit"
CONTROL = "aligned_pair"
LENGTHS = {"dev": [4096], "short": [4096, 8192], "long": [16384]}


def state_digest(states):
    assert len(states) == 72
    digest = hashlib.sha256()
    for x in states:
        assert torch.isfinite(x).all()
        digest.update(x.contiguous().cpu().numpy())
    return digest.hexdigest()


def errors(kv, restored, encoder):
    n = kv[0][0].shape[2]
    cos, sin = codec.rotation(n)
    results = []
    for i, (basis, mu, scale, *_) in enumerate(encoder.units):
        x, y = [cache[i // 2][i % 2][0].transpose(0, 1).float() for cache in (kv, restored)]
        raw = codec.rope(x, cos, sin, inverse=True) if i % 2 == 0 else x
        projected = (((raw.flatten(1) - mu) @ basis / scale) * scale) @ basis.T + mu
        projected = projected.view_as(raw)
        if i % 2 == 0:
            projected = codec.rope(projected, cos, sin)
        results.append(torch.stack([x.square().sum(), (x - projected).square().sum(), (x - y).square().sum()]))
    return torch.stack(results).view(36, 2, 3)


def same_rate(kv, out, asset, decoder):
    old = codec.KVCompressor(asset)
    packet = old.compress(kv, None, {})
    n, index, head, streams = wire.parse(packet, codec.RATES)
    rate = codec.RATES[index]
    assert n == 4096 and rate == 1.375 and head == codec.quantize_head(kv)
    compact = wire.shrink(head, decoder.reference)
    repacked = wire.pack(n, codec.FINE.index(rate), compact, streams, wire.REPACKED)
    length, step, data, encoded = wire.parse(repacked, codec.FINE, wire.REPACKED)
    assert length == n and codec.FINE[step] == rate and encoded == streams
    assert wire.restore(data, decoder.reference) == head
    results = []
    for arm, reader, value in ((ARM, old, packet), (SAME, decoder, repacked)):
        path = out / arm
        path.mkdir()
        file = path / "wire.pt"
        file.write_bytes(codec.serialize(value))
        states = []
        expected = fingerprint(reader.decompress(torch.load(file, weights_only=True), trace=states))
        digest = state_digest(states)
        results.append((reader.q_digest, digest, expected))
        (path / "expected").write_text(expected)
        (path / "states").write_text(digest)
        assert file.stat().st_size <= 244 * n
        record("diagnostic", arm=arm, expected=expected, n=n, payload=file.stat().st_size,
               packet=sha(file), rate=rate, units=len(states), states=digest, q=reader.q_digest,
               head=hashlib.sha256(head).hexdigest(), first_bytes=len(head) if arm == ARM else len(data))
    assert sha(out / ARM / "wire.pt") == "1289226d8b4af54b091557ab50cd78152e3af6908e48721f2552c69b6e5099da"
    assert results[0] == results[1]
    assert (out / SAME / "wire.pt").stat().st_size < (out / ARM / "wire.pt").stat().st_size


def diagnostic(model, ids, out, pairs, asset):
    for name, (encoder, decoder) in pairs.items():
        kv = run.prefill(model, ids, getattr(encoder, "query_window", 64))
        queries = [harness.ST["queries"][i] for i in range(36)]
        if name == FINE:
            same_rate(kv, out, asset, decoder)
        for arm in ([UNIT, ARM] if name == ARM else [name]):
            path = out / arm
            path.mkdir()
            trace, decoded = [], []
            options = dict(trace=trace, unit=arm == UNIT) if name != CONTROL else {}
            start = time.monotonic()
            packet = encoder.compress(kv, queries, {"input_ids": ids[None]}, **options)
            data = codec.serialize(packet)
            (path / "wire.pt").write_bytes(data)
            restored = decoder.decompress(torch.load(path / "wire.pt", weights_only=True),
                                          **({"trace": decoded} if name != CONTROL else {}))
            assert all(torch.isfinite(t).all() for pair in restored for t in pair)
            if name != CONTROL:
                seconds = time.monotonic() - start
                assert torch.equal(codec.read_head(codec.quantize_head(kv)).cpu(), codec.sink(restored))
                states = state_digest([x for x, _ in trace])
                assert states == state_digest(decoded)
                (path / "states").write_text(states)
                energies = errors(kv, restored, encoder)
                total = energies.sum(0)
                stats = torch.stack([values for _, values in trace]).double()
                sums = stats.sum(0)
                assert torch.isfinite(stats).all() and torch.isfinite(energies).all()
                record("feedback", arm=arm, units=len(decoded), matched=True, states=states, seconds=seconds,
                       nmse=(total[:, 1:] / total[:, :1]).tolist(),
                       per_layer=(energies[:, :, 2] / energies[:, :, 0]).tolist(),
                       latent=stats.tolist(), omitted_fraction=float(sums[6] / sums[5].clamp_min(1)),
                       residual_to_b=float(sums[3] / sums[4]), **encoder.last_stats)
            else:
                assert torch.equal(codec.sink(kv), codec.sink(restored))
                assert sha(path / "wire.pt") == "f87b008d601bc2a1bfca158190d7adbdbf043a4a7085abbf37ae6cacd37e8e35"
            expected = fingerprint(restored)
            (path / "expected").write_text(expected)
            assert arm == UNIT or len(data) <= 244 * len(ids)
            record("diagnostic", arm=arm, expected=expected, n=len(ids), payload=len(data), packet=sha(path / "wire.pt"))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("mode", choices=(*LENGTHS, "replay"))
    parser.add_argument("asset", type=Path)
    parser.add_argument("--reinvest", action="store_true")
    args = parser.parse_args()
    out = Path(os.environ["AR_OUT"])
    asset = args.asset
    method = FINE if args.reinvest else ARM
    ref = out / "reference.pt" if args.reinvest else None
    fixed = codec.FIXED + (codec.REF_BYTES if args.reinvest else 0)
    dev = args.mode == "dev"
    if args.mode == "replay":
        assert "AR_MODEL" not in os.environ and "KVH_DATA" not in os.environ
        decoder = codec.KVCompressor(asset, ref)
        paths = sorted(out.glob("*/wire.pt"))
        assert paths
        for path in paths:
            name = path.parent.name
            reader = baseline(out) if name == CONTROL else decoder
            states = []
            if name == ARM and args.reinvest:
                reader = codec.KVCompressor(asset)
            tracing = name in (ARM, UNIT, SAME, FINE)
            actual = fingerprint(reader.decompress(torch.load(path, weights_only=True),
                                                   **({"trace": states} if tracing else {})))
            digest = state_digest(states) if tracing else None
            if tracing:
                assert digest == path.with_name("states").read_text()
            assert actual == path.with_name("expected").read_text()
            key = "arm" if tracing or name == CONTROL else "sample"
            record("replay", **{key: name}, sha256=actual, match=True, packet=sha(path), states=digest,
                   asset=codec.PIN if name != CONTROL else None, q=reader.q_digest if tracing else None)
        return
    assert harness.PROTOCOL == "agnostic:mask=normal" and not os.environ.get("KVH_SDPA")
    assert torch.cuda.device_count() == 1 and torch.ones(1, device="cuda").item() == 1
    out.mkdir(exist_ok=False)
    check.contract()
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
        pairs[CONTROL] = baseline(out, model), baseline(out)
    elif args.reinvest:
        (out / "reference.pt").write_bytes(Path(os.environ["AR_REFERENCE"]).read_bytes())
    candidate = codec.KVCompressor(asset, ref), codec.KVCompressor(asset, ref)
    manifest = dict(version=candidate[0].version.decode(), file=asset.name, bytes=codec.FIXED, sha256=codec.PIN,
                    rank=224, widths=[512, 768], units=72, rates=list(candidate[0].rates), lanes=wire.LANES)
    if args.reinvest:
        manifest["reference"] = dict(file=ref.name, bytes=codec.REF_BYTES, sha256=codec.REF_PIN)
    (out / "manifest.json").write_text(json.dumps(manifest, sort_keys=True) + "\n")
    record("manifest", **manifest)
    record("assets", total=fixed)
    pairs[method] = candidate
    record("contract", passed=True, wire=manifest["version"])
    if dev:
        diagnostic(model, held, out, pairs, asset)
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
        run.report(name if dev else f"{name}_{length}", rows, fixed if name == method else 103114362)
    record("complete", peak_bytes=torch.cuda.max_memory_allocated())


if __name__ == "__main__":
    main()
