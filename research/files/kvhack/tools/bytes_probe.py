"""Count the bytes in real, question-agnostic v10 archives before generation."""
import argparse
import io
import json
import sys
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def tensor_sizes(obj):
    if isinstance(obj, torch.Tensor):
        yield obj.nbytes
    elif isinstance(obj, dict):
        for value in obj.values():
            yield from tensor_sizes(value)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            yield from tensor_sizes(value)


def archive_size(obj):
    with io.BytesIO() as buffer:
        torch.save(obj, buffer)
        return buffer.tell()


def account(obj):
    sizes = list(tensor_sizes(obj))
    rans = obj["rans"]
    streams = []
    if rans is not None:
        fields = {name: rans[name].nbytes for name in ("words", "esc", "states", "freq", "alpha", "used")}
        tables = fields["freq"] + fields["alpha"] + fields["used"]
        streams.append(dict(name="kv", symbols=rans["n"], lanes=rans["states"].numel(),
                            payload_bytes=fields["words"] + fields["esc"], table_bytes=tables,
                            header_bytes=tables + fields["states"], **fields))
    parts = dict(rans_payload=sum(s["payload_bytes"] for s in streams),
                 rans_states=sum(s["states"] for s in streams),
                 rans_tables=sum(s["table_bytes"] for s in streams))
    for field in ("mask", "sink", "mu", "s", "rn"):
        parts[field] = sum(tensor_sizes(obj[field]))
    parts["other_tensors"] = sum(sizes) - sum(parts.values())
    total = archive_size(obj)
    parts["pickle_zip"] = total - sum(sizes)
    return dict(archive_bytes=total, tensors=len(sizes), streams=streams, parts=parts)


class ArchiveReady(Exception):
    pass


class ProbeEncoder:
    def __init__(self, codec):
        self.query_window = codec.query_window
        self.observe_prefill = codec.observe_prefill
        self.encode = codec.compress

    def compress(self, kv, queries, info):
        # Capture the original object at the point where the harness would torch.save it.
        raise ArchiveReady(self.encode(kv, queries, info))


def probe_item(harness, model, tok, encoder, item):
    from solutions import v10

    try:
        harness.run_item(model, tok, ProbeEncoder(encoder), None, item)
    except ArchiveReady as ready:
        obj, = ready.args
    else:
        raise RuntimeError("the harness did not pass a cache to the probe")
    harness.check_hooks(model)
    report = account(obj)
    masked = v10._pack2_fields(obj)
    flat = v10._pack2_blob(masked, compact_tables=False)
    chosen = v10._pack2_blob(masked)
    variants = dict(mask=archive_size(masked), blob=archive_size(flat), blob_tables=archive_size(chosen))
    if chosen["pack2"].numel() != flat["pack2"].numel() and variants["blob_tables"] >= variants["blob"]:
        raise ValueError(f"{item['id']}: table coding failed to reduce the serialized archive")
    report["archive_variants"] = variants
    before = encoder.decompress(obj)
    after = encoder.decompress(chosen)
    for layer, (a, b) in enumerate(zip(before, after, strict=True)):
        for x, y in zip(a, b, strict=True):
            if (x.dtype != y.dtype or x.shape != y.shape
                    or not torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))):
                raise ValueError(f"{item['id']}: pack2 changed decoded layer {layer}")
    report["decoded_bit_identical"] = True
    return dict(id=item["id"], item_hash=harness.item_identity(item), n=obj["n"], **report)


def record_table(path, section, lines):
    start, end = (f"<!-- {section} {side} -->" for side in ("begin", "end"))
    prefix, body = path.read_text().split(start)
    _, suffix = body.split(end)
    path.write_text(prefix + start + "\n\n" + "\n".join(lines) + "\n\n" + end + suffix)


def measurement_table(summaries):
    rows = {}
    for arm, summary in summaries.items():
        total = summary["archive_bytes"]
        cells = {"Items / archive bytes": f"{summary['items']} / {total:,}"}
        for label, size in summary["bytes"].items():
            cells[label] = f"{size:,} ({size / total:.3%})"
        cells["Tensor counts in item order"] = ", ".join(map(str, summary["tensors"]))
        cells.update({f"Bytes saved by {k}": f"{v:,}" for k, v in summary["saved_bytes"].items()})
        cells["Selected layout"] = summary["layout"]
        rows[arm] = cells
    return ["| k16v15 probe | Plain | Integer predictor |", "|---|---:|---:|",
            *(f"| {key} | {value} | {rows['int'][key]} |" for key, value in rows["plain"].items())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plain", type=Path, required=True)
    parser.add_argument("--integer", type=Path, required=True)
    parser.add_argument("--mrcr-dev", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--notes", type=Path, help="fill the measurements table in the c26 note")
    args = parser.parse_args()
    import harness
    from tools import bench2
    from tools.pack_v10 import choose_pack2_layout

    if not harness.AGNOSTIC or not torch.cuda.is_available():
        parser.error("requires the question-agnostic harness on CUDA")
    items = []
    for length in (4096, 16384):
        sample = [it for it in harness.load_items([length], 1, "kvh", 2) if it["task"] in ("niah_single_1", "vt")]
        if len(sample) != 2:
            parser.error(f"incomplete RULER dev sample at {length}")
        items.extend(sample)
    mrcr = bench2.load_items(str(args.mrcr_dev), "dev")[:2]
    if len(mrcr) != 2:
        parser.error("need two MRCR dev items")
    items.extend(mrcr)

    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL, revision=args.revision)
    model = harness.AutoModelForCausalLM.from_pretrained(harness.MODEL, revision=args.revision,
        dtype=torch.bfloat16, device_map="cuda", attn_implementation="kvh").eval()
    revision = getattr(model.config, "_commit_hash", None) or args.revision
    summaries = {}
    with args.out.open("w") as out:
        for arm, solution in (("plain", args.plain), ("int", args.integer)):
            encoder = harness.load_solution(str(solution), model, tok)
            if (encoder.pack2 or encoder.int_pred != (arm == "int") or (encoder.pred is None) != (arm == "plain")
                    or encoder.step != (1.6, 1.5)
                    or encoder.keep != 0.2 or encoder.tailstep != 0.5 or encoder.score != "kvzap"):
                raise ValueError(f"{arm} probe requires the matching k16v15 control")
            totals, variants, counts = Counter(), Counter(), []
            for item in items:
                report = probe_item(harness, model, tok, encoder, item)
                row = dict(arm=arm, protocol=harness.PROTOCOL, revision=revision, **report)
                print(json.dumps(row), file=out, flush=True)
                totals.update(row["parts"])
                variants.update(row["archive_variants"])
                counts.append(row["tensors"])
            total = sum(totals.values())
            savings = dict(mask=total - variants["mask"], blob=variants["mask"] - variants["blob"],
                           tables=variants["blob"] - variants["blob_tables"])
            summaries[arm] = dict(arm=arm, items=len(items), archive_bytes=total, tensors=counts,
                                  layout=choose_pack2_layout(variants),
                                  gpu=torch.cuda.get_device_name(), revision=revision, torch_version=str(torch.__version__),
                                  bytes=totals, shares={k: v / total for k, v in totals.items()}, saved_bytes=savings)
            print("PROBE " + json.dumps(summaries[arm]), flush=True)
            del encoder
    if args.notes:
        record_table(args.notes, "bytes", measurement_table(summaries))
        record_table(args.notes, "benchmark", ["Pending the three-arm benchmark for this run."])


if __name__ == "__main__":
    main()
