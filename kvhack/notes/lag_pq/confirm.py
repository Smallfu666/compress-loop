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
from notes.lag_pq import codec, predictor, recall, run
from notes.latent_residual.conditional import load_frozen
from solutions import identity


LENGTHS = {"short": [4096, 8192], "long": [16384]}


class Capture:
    def __init__(self, decoder):
        self.decoder = decoder

    def decompress(self, packet):
        self.packet = packet
        self.restored = self.decoder.decompress(packet)
        return self.restored

    def save_active(self, out, row, encoder, arm):
        if not encoder.last_stats["active_mask"] or (out / "active").exists():
            return
        base = self.decoder.decompress(self.packet[:2])
        getattr(recall, arm).protected(base, self.restored, encoder.last_stats["active_mask"])
        self._write(out, row, "active", "active_capture", previous=fingerprint(base))
        assert hashlib.sha256((out / "active/wire.pt").read_bytes()).hexdigest() == encoder.last_stats["active_sha256"]

    def save_cross(self, out, row, encoder):
        stats = encoder.last_stats
        if not stats.get("cross", {}).get("winner") or (out / "cross").exists():
            return
        body, code = self.packet
        assert hashlib.sha256(code.numpy().tobytes()).hexdigest() == stats["sent_sha256"]
        old = fingerprint(self.decoder.decompress((body, encoder.base_code)))
        self._write(out, row, "cross", "cross_capture", previous=old)
        assert hashlib.sha256((out / "cross/wire.pt").read_bytes()).hexdigest() == stats["inner_sha256"]

    def save_rescue(self, out, row, encoder):
        stats = encoder.last_stats
        if not stats["rescued"] or (out / "rescue").exists():
            return
        assert stats["accepted"] and stats["chosen_step"] is None
        code = self.packet[1]
        assert hashlib.sha256(code.numpy().tobytes()).hexdigest() == stats["sent_sha256"]
        self._write(out, row, "rescue", "rescue_capture", grid=stats["sent_sha256"])
        assert hashlib.sha256((out / "rescue/wire.pt").read_bytes()).hexdigest() == stats["first_sha256"]

    def save(self, out, row, accepted, *, transfer=False):
        if transfer:
            assert accepted == (len(self.packet) == 3 and len(self.packet[2]) == 4)
        else:
            assert accepted == (self.packet[1] is not None)
        name = f"{row['length']}-{'accepted' if accepted else 'fallback'}"
        self._write(out, row, name, "capture")
        del self.packet, self.restored

    def _write(self, out, row, name, event, **extra):
        path = out / name
        if not path.exists():
            path.mkdir()
            buf = io.BytesIO()
            torch.save(self.packet, buf)
            assert buf.tell() == row["nbytes"]
            (path / "wire.pt").write_bytes(buf.getvalue())
            digest = fingerprint(self.restored)
            (path / "expected").write_text(digest)
            record(event, sample=name, id=row["id"], expected=digest, payload=buf.tell(), **extra)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("mode", choices=(*LENGTHS, "replay"))
    parser.add_argument("--arm", choices=("copy_both", *recall.SHRINK, *recall.STABLE,
                                           *recall.COVERAGE, *recall.PATH), default="copy_both")
    args = parser.parse_args()
    root = Path(os.environ["AR_P82"])
    out = Path(os.environ["AR_OUT"])
    frozen = load_frozen(root)
    params = root.parent / "params.pt"
    path = root.parent / "predictor.pt"
    ref = out / "reference.pt"
    if args.mode != "replay":
        assert harness.PROTOCOL == "agnostic:mask=normal" and not os.environ.get("KVH_SDPA")
        assert torch.cuda.device_count() == 1
        out.mkdir(exist_ok=False)
        lengths = LENGTHS[args.mode]
        items, hashes = panel(lengths, 1, 13)
        assert set(hashes).isdisjoint(panel([4096], 1, 8)[1])
        torch.manual_seed(262)
        model_path = os.environ["AR_MODEL"]
        tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, device_map="cuda",
                                                    local_files_only=True, attn_implementation="kvh").eval()
        torch.save(run.chat_reference(model, tok, run.windows(tok)[0]), ref)
        record("setup", protocol=harness.PROTOCOL, seed=262, panel_seed="kvh", skip=13, lengths=lengths,
               disjoint=True, gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
               transformers=transformers.__version__)
    for file, digest in ((params, "0fa62cf094fea48c5d2ea728f6bef048f62356ad94e7ace6b14b6239503b4307"),
                         (path, "f3ba95e68be22f8fd2b98a97105dcd27a19a6940d4bf25d91788ad88063e63e0"),
                         (ref, "a480acd7ef7d9dc63e3627cf29e8f7ffe316b75a62d1463308d7a17e2d09813d" if args.arm in ("crossfit_values", "pooled_values")
                          else "81a56060591aef7d45a5af0ebf330bbe54a885ebe1fd1ef68d5b07a627517a59")):
        assert hashlib.sha256(file.read_bytes()).hexdigest() == digest
    fixed = sum(f.stat().st_size for f in (root / "assets.pt", params, path, ref))
    assert fixed == 103114362
    parent = codec.factory(frozen, rate="calibrated", reference=torch.load(ref, weights_only=True),
                           value_model=predictor.load(torch.load(path, weights_only=True)), innovation="band_repack")
    cap = run.packet_cap(args.arm)
    decoder_arm = "omitted_side" if args.arm in ("pooled_values", "source_credit", "intact_boundary", "fractional_carry", "sparse_fit") else args.arm
    if args.arm in ("cross_step", "source_null", "two_symbol", "conditional_key", "nested_key", "co_read"):
        decoder_arm = "aligned_pair"
    decoder = recall.factory(parent, decoder_arm, cap)(torch.load(params, weights_only=True))
    if args.mode == "replay":
        wires = sorted(out.glob("*/wire.pt"))
        assert wires
        for wire in wires:
            if args.arm in ("active_v", "live_shift") and wire.parent.name == "active":
                getattr(recall, args.arm).replay(wire.parent, decoder, record)
                continue
            digest = fingerprint(decoder.decompress(torch.load(wire, weights_only=True)))
            assert digest == wire.with_name("expected").read_text()
            event = wire.parent.name + "_replay" if wire.parent.name in ("cross", "rescue") else "replay"
            record(event, sample=wire.parent.name, match=True, sha256=digest)
        return

    record("assets", total=fixed)
    encoder = recall.factory(parent, args.arm, cap, model)(torch.load(params, weights_only=True))
    capture = Capture(decoder)
    reference = tuple(identity.KVCompressor(model, tok) for _ in range(2))
    groups = {length: [] for length in lengths}
    for item, digest in zip(items, hashes, strict=True):
        base = harness.run_item(model, tok, *reference, item)
        row = harness.run_item(model, tok, encoder, capture, item)
        harness.check_hooks(model)
        assert row["kept_frac"] == 1 and not harness.ST["masks"] and harness.ST["observe"] is None
        assert row["id"] == item["id"] and all(row[k] == base[k] for k in ("id", "n", "orig"))
        assert row["orig"] == row["n"] * 147456 and row["nbytes"] > 0
        row["reference"] = base["score"]
        if args.arm in ("shared_adapter", "crossfit_values"):
            getattr(recall, args.arm).check_features(encoder, decoder)
        if args.arm in ("active_v", "live_shift"):
            capture.save_active(out, row, encoder, args.arm)
        if args.arm == "cross_step":
            capture.save_cross(out, row, encoder)
        if args.arm == "sparse_fit":
            capture.save_rescue(out, row, encoder)
        capture.save(out, row, encoder.last_stats["accepted"], transfer=args.arm in ("rank_transfer", "key_envelope"))
        groups[row["length"]].append(row)
        record("item", arm=args.arm, item_hash=digest, details=encoder.last_stats, **{k: row[k] for k in
               ("id", "length", "n", "score", "reference", "orig", "nbytes", "t_compress", "t_decompress", "t_total")})
    for length, rows in groups.items():
        run.report(f"{args.arm}_{length}", rows, fixed)


if __name__ == "__main__":
    main()
