import argparse
import hashlib
import io
import os
from pathlib import Path

import torch

from notes.closed_loop.diagnose import fingerprint
from solutions import identity, palu_ar2, palu_grouped as codec


def replay(decoder, source):
    return decoder.decompress(torch.load(source, map_location="cpu", weights_only=True))


def prepare(model, tok, asset, frame, bits, energy):
    from notes.palu_ar2.run import calibration, record

    streams = calibration(model, tok)
    assert len(streams) == 2 and all(x.shape == (36, 8 * 2047, 1024) for x in streams)
    params = codec.fit([x[:, :-2047].contiguous() for x in streams], energy)
    ranks = codec.ranks(params)
    assert len(ranks) == 144 and all(isinstance(r, int) and 0 < r <= 512 and r % 32 == 0 for r in ranks)
    torch.save(params, asset)
    size = asset.stat().st_size
    assert 0 < size <= 100 * 1024**2
    del params
    try:
        codec.KVCompressor(asset, 3)
    except ValueError:
        pass
    else:
        raise AssertionError("unsupported latent precision accepted")
    encoder, decoder = codec.KVCompressor(asset, bits), codec.KVCompressor(asset, bits)
    assert encoder is not decoder
    for n in (1, 17):
        kv = [tuple(torch.randn(1, 8, n, 128, device="cuda", dtype=torch.bfloat16)
                    for _ in range(2)) for _ in range(36)]
        buf = io.BytesIO()
        torch.save(encoder.compress(kv, None, None), buf)
        buf.seek(0)
        for src, dst in zip(kv, replay(decoder, buf), strict=True):
            for a, b in zip(src, dst, strict=True):
                assert b.shape == a.shape and b.dtype == a.dtype and torch.isfinite(b).all()
                assert torch.equal(a[:, :, 0], b[:, :, 0])
    record("contract", lengths=[1, 17], ranks=ranks, asset=size,
           sha256=hashlib.sha256(asset.read_bytes()).hexdigest())

    held = []
    for j, x in enumerate(streams):
        sink = torch.zeros_like(x[:, :1])
        rows = torch.cat((sink, x[:, -2047:]), dim=1).unflatten(-1, (8, 128))
        if j == 0:
            rows = palu_ar2.rotate(rows, False)
        held.append(rows.to(torch.bfloat16).transpose(1, 2).unsqueeze(1))
    wire = encoder.compress(list(zip(*held)), None, None)
    torch.save(wire, frame)
    record("diagnostic", train=7 * 2047, heldout=2047, payload=frame.stat().st_size,
           expected=fingerprint(decoder.decompress(wire)))
    return (encoder, decoder), size


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--bits", type=int, choices=(4, 8), default=4)
    parser.add_argument("--energy", type=float, default=.999)
    parser.add_argument("--decode", action="store_true")
    args = parser.parse_args()
    out = Path(os.environ["AR_OUT"])
    asset, frame = out / "assets.pt", out / "wire.pt"
    if args.decode:
        print(fingerprint(replay(codec.KVCompressor(asset, args.bits), frame)))
        return

    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import harness
    from notes.context_ar2.run import panel, record

    assert harness.PROTOCOL == "agnostic:mask=normal" and not os.environ.get("KVH_SDPA")
    if not 0 < args.energy <= 1:
        parser.error("--energy must be in (0, 1]")
    out.mkdir(exist_ok=True)
    if asset.exists() or frame.exists():
        parser.error("use a fresh AR_OUT for each run")
    torch.manual_seed(245)
    lengths = [4096, 8192, 16384]
    items, hashes = panel(lengths, 1, 13)
    assert len(items) == 39
    path = os.environ["AR_MODEL"]
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda",
                                                local_files_only=True, attn_implementation="kvh").eval()
    record("setup", protocol=harness.PROTOCOL, bits=args.bits, energy=args.energy, seed=245,
           lengths=lengths, skip=13, per_task=1, panel_seed="kvh", count=len(items),
           gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
           transformers=transformers.__version__)
    pair, size = prepare(model, tok, asset, frame, args.bits, args.energy)
    arms = {"identity": (identity.KVCompressor(model, tok), identity.KVCompressor(model, tok)),
            "palu": pair}
    harness.check_hooks(model)
    scores = {name: [] for name in arms}
    for index, (item, digest) in enumerate(zip(items, hashes, strict=True)):
        for name, pair in arms.items():
            row = harness.run_item(model, tok, *pair, item)
            assert row["kept_frac"] == 1 and not harness.ST["masks"]
            assert row["id"] == item["id"] and row["nbytes"] > 0 and row["orig"] > 0
            result = {k: row[k] for k in ("id", "task", "length", "n", "orig", "nbytes", "score",
                                          "t_prefill", "t_compress", "t_decompress", "t_decode", "t_total")}
            scores[name].append(result)
            base = scores["identity"][index]
            assert (row["n"], row["orig"]) == (base["n"], base["orig"])
            record("item", arm=name, index=index, item_hash=digest, **result)

    assert all(len(rows) == 39 for rows in scores.values())
    for scope in ("full", "actual_prefix"):
        indices = [i for i, r in enumerate(scores["identity"])
                   if scope == "full" or 4096 <= r["n"] <= 16384]
        full = sum(scores["identity"][i]["score"] for i in indices)
        assert full > 0
        for name, results in scores.items():
            rows = [results[i] for i in indices]
            orig = sum(r["orig"] for r in rows)
            paid = sum(r["nbytes"] for r in rows)
            total = sum(r["score"] for r in rows)
            fixed = 0 if name == "identity" else size
            record("result", scope=scope, arm=name, n=len(rows), score=total, full=full,
                   P=100 * total / full, orig=orig, payload=paid, ratio=orig / paid, asset=fixed,
                   including_asset=orig / (paid + fixed), worst=max(r["t_total"] for r in rows))
    record("complete", count=sum(map(len, scores.values())), peak_allocated=torch.cuda.max_memory_allocated())


if __name__ == "__main__":
    main()
