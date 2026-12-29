import argparse
import hashlib
import io
import os
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

import harness
from notes.closed_loop.diagnose import fingerprint
from notes.context_ar2.run import panel, record
from notes.lag_pq import anchor, attention, codec, confirm, entropy, pairing, predictor, recall, run
from notes.latent_residual.conditional import load_frozen
from solutions import identity


BASE = "aligned_pair"
ARM = "matched_regression"
ORIGINAL = "f3ba95e68be22f8fd2b98a97105dcd27a19a6940d4bf25d91788ad88063e63e0"
REFERENCE = "81a56060591aef7d45a5af0ebf330bbe54a885ebe1fd1ef68d5b07a627517a59"
PARAMS = "0fa62cf094fea48c5d2ea728f6bef048f62356ad94e7ace6b14b6239503b4307"


def checked(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"unexpected {path.name} digest")
    return torch.load(io.BytesIO(data), weights_only=True, map_location="cpu")


def parent(root, frozen, out, arm, asset, digest):
    if arm != BASE and (digest == ORIGINAL or asset.name != "predictor.pt" or asset.is_symlink()):
        raise ValueError("expected a separate matched predictor")
    ref = out / "reference.pt"
    fixed = sum(path.stat().st_size for path in (root/"assets.pt", root.parent/"params.pt", asset, ref))
    if asset.stat().st_size != 8507117 or fixed != 103114362:
        raise ValueError("unexpected fixed asset sizes")
    model = predictor.load(checked(asset, digest))
    record("predictor", arm=arm, sha256=digest, size=asset.stat().st_size, fixed=fixed)
    return codec.factory(frozen, rate="calibrated", reference=checked(ref, REFERENCE),
                         value_model=model, innovation="band_repack")


def diagnostic(model, ids, build, params, out, arm, expected_body):
    encoder = recall.factory(build, BASE, 244, model)(params)
    decoder = recall.factory(build, BASE, 244)(params)
    kv = run.prefill(model, ids)
    queries = [harness.ST["queries"][i] for i in range(len(kv))]
    packet = encoder.compress(kv, queries, {"input_ids": ids[None]})
    stats = encoder.last_stats
    assert stats["body_sha256"] == expected_body and stats["aligned_rotations"] > 0
    path = out / arm
    path.mkdir()
    buf = io.BytesIO()
    torch.save(packet, buf)
    assert buf.tell() == stats["inner_bytes"] <= 244 * len(ids)
    assert hashlib.sha256(buf.getbuffer()).hexdigest() == stats["inner_sha256"]
    (path / "wire.pt").write_bytes(buf.getvalue())
    restored = decoder.decompress(torch.load(path / "wire.pt", weights_only=True))
    for src, dst in zip(kv, restored, strict=True):
        for x, y in zip(src, dst, strict=True):
            assert x.shape == y.shape and x.dtype == y.dtype and torch.isfinite(y).all()
            assert torch.equal(x[:, :, 0], y[:, :, 0])
    digest = fingerprint(restored)
    (path / "expected").write_text(digest)
    record("diagnostic", arm=arm, n=len(ids), payload=buf.tell(), expected=digest, details=stats)
    return digest


def replay(build, params, out, arm, confirmation):
    decoder = recall.factory(build, BASE, 244)(params)
    wires = sorted(out.glob("*/wire.pt")) if confirmation else [out / arm / "wire.pt"]
    assert wires
    for wire in wires:
        digest = fingerprint(decoder.decompress(torch.load(wire, weights_only=True)))
        assert digest == wire.with_name("expected").read_text()
        key = {"sample": wire.parent.name} if confirmation else {"arm": arm}
        record("replay", match=True, sha256=digest, **key)


def evaluate(model, tok, parents, params, out, mode):
    dev = mode == "dev"
    lengths, skip = ([4096], 8) if dev else (confirm.LENGTHS[mode], 13)
    items, hashes = panel(lengths, 1, skip)
    if not dev:
        assert set(hashes).isdisjoint(panel([4096], 1, 8)[1])
    record("setup", protocol=harness.PROTOCOL, seed=262, panel_seed="kvh", skip=skip, lengths=lengths,
           disjoint=not dev, gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
           transformers=transformers.__version__)
    record("assets", total=103114362)
    pairs = {arm: (recall.factory(build, BASE, 244, model)(params),
                   confirm.Capture(recall.factory(build, BASE, 244)(params))) for arm, build in parents.items()}
    reference = tuple(identity.KVCompressor(model, tok) for _ in range(2))
    groups = {(arm, length): [] for arm in pairs for length in lengths}
    for item, digest in zip(items, hashes, strict=True):
        base = harness.run_item(model, tok, *reference, item)
        for arm, (encoder, capture) in pairs.items():
            capture.decoder.predictor_capture = []
            row = harness.run_item(model, tok, encoder, capture, item)
            harness.check_hooks(model)
            assert row["kept_frac"] == 1 and not harness.ST["masks"] and harness.ST["observe"] is None
            assert row["id"] == item["id"] and all(row[k] == base[k] for k in ("id", "n", "orig"))
            stats = encoder.last_stats
            assert row["orig"] == row["n"] * 147456 and 0 < row["nbytes"] == stats["inner_bytes"] <= 244*row["n"]
            (z, _, _), = capture.decoder.predictor_capture
            assert z.shape == (row["n"]-1, 192) and torch.isfinite(z).all()
            stats["latent_sha256"] = hashlib.sha256(z.contiguous().cpu().numpy().tobytes()).hexdigest()
            del capture.decoder.predictor_capture, z
            if dev:
                stats["restored_sha256"] = fingerprint(capture.restored)
                if arm != BASE:
                    control = pairs[BASE][0].last_stats
                    for key in ("body_sha256", "main_mask_table_sha256", "key_sha256", "v_sha256", "entropy_sha256"):
                        assert stats[key] == control[key]
                    for key in ("latent_sha256", "restored_sha256", "synthesis_error"):
                        assert stats[key] != control[key]
                del capture.packet, capture.restored
            else:
                capture.save(out, row, stats["accepted"])
            row["reference"] = base["score"]
            groups[arm, row["length"]].append(row)
            record("item", arm=arm, item_hash=digest, details=stats, **{k: row[k] for k in
                   ("id", "length", "n", "score", "reference", "orig", "nbytes", "t_compress", "t_decompress", "t_total")})
    for (arm, length), rows in groups.items():
        run.report(arm if dev else f"{arm}_{length}", rows, 103114362)


@torch.no_grad()
def main(arm=ARM, fit=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("mode", choices=("fit", "dev", *confirm.LENGTHS, "control-replay", "dev-replay", "replay"))
    parser.add_argument("--sha256")
    args = parser.parse_args()
    mode = args.mode
    if (mode in ("fit", "control-replay")) != (args.sha256 is None):
        parser.error("supply the frozen digest only for evaluation and matched replay")
    root = Path(os.environ["AR_P82"])
    out = Path(os.environ["AR_OUT"])
    frozen = load_frozen(root)
    params_path = root.parent / "params.pt"
    params = checked(params_path, PARAMS)
    original = root.parent / "predictor.pt"
    if mode == "control-replay":
        replay(parent(root, frozen, out, BASE, original, ORIGINAL), params, out, BASE, False)
        return
    asset = Path(os.environ["AR_MATCHED"]) / "predictor.pt"
    if mode.endswith("replay"):
        replay(parent(root, frozen, out, arm, asset, args.sha256), params, out, arm, mode == "replay")
        return
    assert harness.PROTOCOL == "agnostic:mask=normal" and not os.environ.get("KVH_SDPA")
    assert torch.cuda.device_count() == 1 and torch.ones(1, device="cuda").item() == 1
    torch.manual_seed(262)
    path = os.environ["AR_MODEL"]
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda",
                                                local_files_only=True, attn_implementation="kvh").eval()
    if mode == "fit":
        if fit is None:
            from notes.lag_pq.matched_regression import fit
        out.mkdir(exist_ok=False)
        chunks = run.windows(tok)
        sink = run.chat_reference(model, tok, chunks[0])
        torch.save(sink, out / "reference.pt")
        baseline = parent(root, frozen, out, BASE, original, ORIGINAL)
        for test in (pairing.check_aligned, recall.check, entropy.check, entropy.check_bands, attention.check):
            test()
        anchor.check(sink)
        run.check_marginal(frozen.Frozen.unpack)
        body = fit(frozen, model, chunks, params_path, sink, original, asset)
        sha = hashlib.sha256(asset.read_bytes()).hexdigest()
        candidate = parent(root, frozen, out, arm, asset, sha)
        before = diagnostic(model, chunks[3], baseline, params, out, BASE, body)
        after = diagnostic(model, chunks[3], candidate, params, out, arm, body)
        assert before != after
        with (out / "predictor.sha256").open("x") as manifest:
            manifest.write(sha + "  predictor.pt\n")
        record("frozen", sha256=sha, body=body, size=asset.stat().st_size)
        return
    parents = {}
    if mode == "dev":
        parents[BASE] = parent(root, frozen, out, BASE, original, ORIGINAL)
    parents[arm] = parent(root, frozen, out, arm, asset, args.sha256)
    evaluate(model, tok, parents, params, out, mode)


if __name__ == "__main__":
    main()
