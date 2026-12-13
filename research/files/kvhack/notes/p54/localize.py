"""Find late KV heads by single interventions and test fixed sets on unseen prefixes."""
import hashlib
import io
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from notes.p54.probe import ASSET, CODE, DIR, M, N, OUT, REV, harness, make_prefixes, prefill, request, score

DIGEST = "e67cfe164b7a64b69527e71d28cfd25139ea32a40f7c1ec65b10682426036105"
BUDGETS = (1, 2, 4, 8, 16, 32)


def patch(decoded, raw, selected):
    # raw and decoded are immutable throughout. Change only the selected head pairs.
    by_layer = {}
    for z in selected:
        by_layer.setdefault(18+z//8, []).append(z%8)
    layers = list(decoded)
    for l, heads in by_layer.items():
        pair = tuple(x.clone() for x in decoded[l])
        for x, y in zip(pair, raw[l]):
            x[:,heads] = y[:,heads]
        layers[l] = pair
    return layers


def compare(model, kv, req, teacher):
    lp = score(model, kv, req)
    prior, prob, guess, gold, spans = teacher
    same = lp.argmax(-1) == guess
    return torch.stack(((prob*(prior-lp)).sum(-1).mean(), (same & gold).sum(),
                        (same.view(8,16).all(-1) & spans).sum()))


def run_one(model, enc, dec, tok, seq, i, sets):
    raw = prefill(model,seq)
    req = request(tok,seq,i)
    lp = score(model,raw,req)
    y = lp.argmax(-1)
    gold = y == req[-1]
    spans = gold.view(8,16).all(-1)
    teacher = lp, lp.exp(), y, gold, spans
    buf = io.BytesIO()
    torch.save(enc.compress(raw, [], {"input_ids":torch.tensor([seq],device="cuda")}),buf)
    decoded = dec.decompress(torch.load(io.BytesIO(buf.getvalue()),weights_only=True))
    rows = [compare(model,patch(decoded,raw,heads),req,teacher) for heads in sets]
    m = torch.stack(rows)
    assert m.isfinite().all()
    return dict(i=i, full=[int(gold.sum()), int(spans.sum())], wire=buf.tell(), rows=m.tolist())


def summary(records):
    m = torch.tensor([r["rows"] for r in records], dtype=torch.float64)
    return dict(kl=m[:,:,0].mean(0).tolist(), tokens=m[:,:,1].sum(0).int().tolist(),
                spans=m[:,:,2].sum(0).int().tolist(), wins=(m[:,:,0]<m[:,:1,0]).sum(0).tolist(),
                full=torch.tensor([r["full"] for r in records]).sum(0).tolist(),
                ratio=147456*N*len(records)/sum(r["wire"] for r in records))


@torch.no_grad()
def main():
    start = time.monotonic()
    assert harness.PROTOCOL == "agnostic:mask=normal"
    for name, h in (("compress.py",CODE),("assets.pt",ASSET)):
        assert hashlib.sha256((DIR/name).read_bytes()).hexdigest()==h
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL, revision=REV, local_files_only=True)
    data = list(make_prefixes(tok))
    assert hashlib.sha256(str(data).encode()).hexdigest() == DIGEST
    print(DIGEST, torch.cuda.get_device_name(), flush=True)
    model = harness.AutoModelForCausalLM.from_pretrained(harness.MODEL, revision=REV, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda").eval()
    versions = [p._version for p in model.parameters()]
    enc = harness.load_solution(str(DIR/"compress.py"), model, tok)
    dec = harness.load_solution(str(DIR/"compress.py"), None, None)
    first = [[], list(range(144))] + [[i] for i in range(144)]
    surveys, checks = [], []
    with (OUT/"rows.jsonl").open("x") as f:
        for split, rows in enumerate((surveys, checks)):
            if split:
                scores = torch.tensor([r["rows"] for r in surveys], dtype=torch.float64)[:,:,0]
                gain = (scores[:,:1]-scores[:,2:])/scores[:,:1].clamp_min(.03)
                order = gain.mean(0).argsort(descending=True,stable=True).tolist()
                print("chosen", order[:32], time.monotonic()-start, flush=True)
                sets = first[:2] + [order[:k] for k in BUDGETS]
            else:
                sets = first
            for i in range(split,2*M,2):
                tick = time.monotonic()
                record = run_one(model, enc, dec, tok, data[i][1], i, sets)
                record.update(shard=data[i][0], seconds=time.monotonic()-tick)
                harness.check_hooks(model)
                assert [p._version for p in model.parameters()] == versions
                rows.append(record)
                print(json.dumps(record, allow_nan=False), file=f, flush=True)
                print(i, record["rows"][:2], record["seconds"], flush=True)
    report = {s:summary([r for r in checks if r["shard"]==s]) for s in ("text","symbols")}
    priority = [k for j,k in enumerate(BUDGETS,2) if all(
        r["kl"][j]<.5*r["kl"][0] and r["tokens"][j]>r["tokens"][0] for r in report.values())]
    meta = dict(report=report, order=order, gain=gain.mean(0).tolist(), priority=priority, gpu=torch.cuda.get_device_name(),
                peak=torch.cuda.max_memory_allocated()/2**30, seconds=time.monotonic()-start,
                worst=max(r["seconds"] for r in surveys+checks))
    (OUT/"summary.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
    print(report, priority, flush=True)


if __name__=="__main__":
    main()
