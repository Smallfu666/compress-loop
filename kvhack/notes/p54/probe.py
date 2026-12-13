"""Diagnostic only. No benchmark items, generation answers or assets fitted by this job."""
import hashlib
import io
import json
import math
from pathlib import Path
import random
import sys
import time

import torch
from transformers import DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from notes.p29.screen import harness, REV
from notes.p51.fit import prefill
from solutions import v51
from tools.sens import wikitext_segments

DIR = Path.cwd().parents[1] / "p51-fit/kvhack/p51_conditional"
OUT = Path("../out")
CODE = "d651e7ba644f48d00adbe568c79222511dc6772416a4b39582eb7117ed8a2d6c"
ASSET = "e9f24d65269d2ec7b3edafdf0fbb2ac9ed2020be7eb29c4f7939d4fda3df1ddd"
N, M = 6144, 10
ARMS = ("coded", "exact_k", "exact_v", "unquantized", "exact_early", "exact_late")


def make_prefixes(tok):
    docs = wikitext_segments(tok, 192 + M, N)[192:]
    rng = random.Random(54)
    for seq in docs:
        yield "text", seq
    # Fresh random catalogue entries, repeated structure with high-entropy payloads.
    for seq in docs:
        records = []
        while len(records) < N:
            code = rng.getrandbits(96).to_bytes(12, "big").hex()
            word = "".join(rng.choice("abcdefghijklmnpqrstuvwxyz") for _ in range(7))
            tag = f"\nItem {word} / serial {code} / ledger {rng.randrange(10**11,10**12)}."
            records.extend(tok(tag, add_special_tokens=False).input_ids)
        yield "symbols", seq[:5] + records[:N-5]


def request(tok, seq, i):
    # A single prefix, eight isolated continuations, position ids restarted independently.
    intro = tok("\nCopy exactly the next part of this passage, starting with the given excerpt."
                "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                add_special_tokens=False).input_ids
    ids, expected, selected = [], [], []
    for j in range(8):
        p = j*(N//8) + 48 + (157*i + 31*j) % (N//8-112)
        ids.extend(intro + seq[p:p+24])
        selected.extend(range(len(ids)-1, len(ids)+15))
        expected.extend(seq[p+24:p+40])
        ids.extend(seq[p+24:p+40])
    width = len(intro) + 40
    assert len(ids) == 8*width
    idx = torch.arange(len(ids), device="cuda")
    group = idx // width
    causal = (group[:,None] == group[None,:]).tril()
    pos = idx % width
    assert torch.equal(causal.sum(1), pos+1)
    mask = torch.zeros((1,1,len(ids),N+len(ids)), device="cuda", dtype=torch.bfloat16)
    mask[0,0,:,N:].masked_fill_(~causal, torch.finfo(mask.dtype).min)
    gpu = lambda x: torch.tensor(x, device="cuda")
    return gpu(ids)[None], (pos+N)[None], mask, gpu(selected), gpu(expected)


def score(model, pairs, req):
    ids, pos, mask, target, _ = req
    cache = DynamicCache()
    for layer, (k,v) in enumerate(pairs):
        cache.update(k,v,layer)
    h = model.model(input_ids=ids, position_ids=pos, attention_mask=mask,
                    past_key_values=cache, use_cache=True).last_hidden_state
    return model.lm_head(h[0,target]).float().log_softmax(-1)


def continuous(codec, kv):
    out = []
    cos, sin = v51.rope_cos_sin(N, 128, "cuda")
    for b, (ck,cv,cross) in enumerate(codec.analyze(kv)):
        mk,sk,uk,mv,sv,uv,pred = codec.blocks[b]
        k = (ck @ uk).mul_(sk).add_(mk).view(N-1,18,8,128)
        v = ((cv-ck@cross) @ uv).addmm_(ck,pred).mul_(sv).add_(mv).view(N-1,18,8,128)
        for j in range(18):
            key = v51.rope(k[:,j],cos[1:],sin[1:])
            old = kv[18*b+j]
            out.append(tuple(torch.cat((a[:,:,:1], y.transpose(0,1).bfloat16()[None]),2)
                             for a,y in zip(old,(key,v[:,j]))))
        del k,v
    return out


def intervene(arm, kv, decoded, codec):
    if arm == "coded":
        return decoded
    if arm == "unquantized":
        return continuous(codec, kv)
    if arm in ("exact_k", "exact_v"):
        return [(a[0],b[1]) if arm=="exact_k" else (b[0],a[1]) for a,b in zip(kv,decoded)]
    if arm == "exact_early":
        return kv[:18] + decoded[18:]
    if arm == "exact_late":
        return decoded[:18] + kv[18:]
    raise ValueError(arm)


def evaluate(model, kv, decoded, enc, req):
    teacher = score(model, kv, req)
    golden = teacher.argmax(-1) == req[-1]
    exact = golden.view(8,16).all(-1)
    row = dict(full_tokens=int(golden.sum()), full_spans=int(exact.sum()))
    for arm in ARMS:
        lp = score(model, intervene(arm,kv,decoded,enc), req)
        agree = lp.argmax(-1) == teacher.argmax(-1)
        kl = (teacher.exp() * (teacher-lp)).sum(-1).mean()
        assert kl.isfinite()
        row[arm] = dict(kl=float(kl), tokens=int((golden & agree).sum()),
                        spans=int((exact & agree.view(8,16).all(-1)).sum()))
    return row


def aggregate(rows):
    totals = {k:sum(r[k] for r in rows) for k in ("full_tokens","full_spans","wire")}
    totals["ratio"] = 147456*N*len(rows)/totals["wire"]
    for a in ARMS:
        totals[a] = dict(kl=math.fsum(r[a]["kl"] for r in rows)/len(rows),
                         tokens=sum(r[a]["tokens"] for r in rows), spans=sum(r[a]["spans"] for r in rows),
                         wins=sum(r[a]["kl"]<r["coded"]["kl"] for r in rows))
    assert totals["full_tokens"] > 0
    return totals


@torch.no_grad()
def main():
    start = time.monotonic()
    assert harness.PROTOCOL == "agnostic:mask=normal"
    for path, expected in ((DIR/"compress.py", CODE),(DIR/"assets.pt", ASSET)):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL, revision=REV, local_files_only=True)
    data = list(make_prefixes(tok))
    assert len({tuple(seq) for _,seq in data}) == len(data) == M*2
    digest = hashlib.sha256(str(data).encode()).hexdigest()
    print("corpus", digest, torch.cuda.get_device_name(), flush=True)
    model = harness.AutoModelForCausalLM.from_pretrained(harness.MODEL, revision=REV, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda").eval()
    versions = [p._version for p in model.parameters()]
    enc = harness.load_solution(str(DIR/"compress.py"), model, tok)
    dec = harness.load_solution(str(DIR/"compress.py"), None, None)
    rows = []
    for i, (shard,seq) in enumerate(data):
        tick = time.monotonic()
        kv = prefill(model,seq)
        assert len(kv) == 36 and len(seq)==N
        buf = io.BytesIO()
        torch.save(enc.compress(kv, [], {"input_ids":torch.tensor([seq],device="cuda")}),buf)
        decoded = dec.decompress(torch.load(io.BytesIO(buf.getvalue()),weights_only=True))
        r = evaluate(model,kv,decoded,enc,request(tok,seq,i))
        del kv, decoded
        harness.check_hooks(model)
        assert [p._version for p in model.parameters()] == versions
        r.update(shard=shard, wire=buf.tell(), seconds=time.monotonic()-tick)
        rows.append(r)
        print(i, shard, r["full_tokens"], [round(r[a]["kl"],4) for a in ARMS], r["seconds"], flush=True)
    summary = {s:aggregate([r for r in rows if r["shard"]==s]) for s in ("text","symbols")}
    passed = [a for a in ARMS[1:] if all(m[a]["kl"] < .5*m["coded"]["kl"] and
              m[a]["tokens"] > m["coded"]["tokens"] for m in summary.values())]
    meta = dict(report=summary,rows=rows, priority=passed, corpus=digest, gpu=torch.cuda.get_device_name(),
                peak=torch.cuda.max_memory_allocated()/2**30, seconds=time.monotonic()-start,
                worst=max(r["seconds"] for r in rows))
    (OUT/"summary.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
    print(summary, passed, flush=True)


if __name__=="__main__":
    main()
