"""Paired 300x stress test on previously unseen held documents, no asset fitting."""
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p54.probe import N, OUT, REV, harness, prefill, request, score
from notes.p55.train import get_codecs, roundtrip
from notes.p56.audit import ASSET, PACK, digest
from tools.sens import wikitext_segments

NUM = 6


def documents(tok):
    texts = wikitext_segments(tok, 321+NUM, N)[321:]
    table = []
    rng = random.Random(57)
    for doc in texts:
        ids = doc[:5].copy()
        while len(ids)<N:
            serial = rng.getrandbits(112).to_bytes(14,"big").hex()
            label = "".join(rng.choice("abcdefghijklmnop") for _ in range(9))
            tag = f"\nSKU {label} | serial {serial} | reference {rng.randrange(10**9,10**10)}."
            ids.extend(tok(tag,add_special_tokens=False).input_ids)
        table.append(ids[:N])
    assert len({tuple(s) for s in texts+table})==NUM*2
    return texts,table


def code(arm):
    digest()
    src = (PACK/"compress.py").read_text()
    assert src.count("593 - 171000/n")==1
    if arm=="uniform":
        return src.replace("593 - 171000/n","362 - 171000/n")
    assert arm=="centroid"
    a = src.index("    def quantized(")
    b = src.index("    @torch.no_grad()",a)
    invert = "coeff = self.symbols(archive).T.float() * step"
    assert src.count(invert)==1
    src = src[:a] + Path("notes/p57/quant.py.in").read_text() + src[b:]
    return src.replace(invert, "coeff = self.invert(self.symbols(archive).T,step[0],step[1].cuda())")


def stage(arm):
    dest = Path(arm)
    dest.mkdir()
    src = code(arm)
    compile(src,"compress.py","exec")
    blob = src.encode()
    assert len(blob)<=1<<20
    (dest/"compress.py").write_bytes(blob)
    shutil.copyfile(PACK/"assets.pt",dest/"assets.pt")
    raw = (dest/"assets.pt").read_bytes()
    assert hashlib.sha256(raw).hexdigest()==ASSET and len(raw)<=100<<20
    return dict(code=hashlib.sha256(blob).hexdigest(),code_bytes=len(blob),assets=ASSET,asset_bytes=len(raw))


def evaluate(model,tok,pairs,seq,i):
    raw = prefill(model,seq)
    req = request(tok,seq,i+57)
    truth = score(model,raw,req)
    correct = truth.argmax(-1)==req[-1]
    intact = correct.view(8,16).all(-1)
    row = dict(full=[int(correct.sum()),int(intact.sum())])
    for arm, runners in pairs.items():
        torch.cuda.reset_peak_memory_stats()
        decoded,wire = roundtrip(runners,raw,seq)
        assert all(torch.equal(t[:,:,0],u[:,:,0]) for x,y in zip(raw,decoded) for t,u in zip(x,y))
        lp = score(model,decoded,req)
        same = lp.argmax(-1)==truth.argmax(-1)
        kl = (truth.exp()*(truth-lp)).sum(-1).mean()
        assert kl.isfinite()
        row[arm]=dict(wire=wire,tokens=int((same&correct).sum()),spans=int((same.view(8,16).all(-1)&intact).sum()),
                      kl=float(kl),peak=torch.cuda.max_memory_allocated()/2**30)
        del decoded
    return row


def aggregate(rows,pairs):
    result = dict(full=torch.tensor([r["full"] for r in rows]).sum(0).tolist())
    for arm in pairs:
        t = {key:sum(r[arm][key] for r in rows) for key in ("tokens","spans","kl","wire")}
        t["ratio"] = len(rows)*147456*N/t["wire"]
        t["kl"] /= len(rows)
        t["peak"] = max(r[arm]["peak"] for r in rows)
        result[arm] = t
    return result


@torch.no_grad()
def main():
    start = time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    hashes = {"control":digest(), **{key:stage(key) for key in ("uniform","centroid")}}
    print("hashes",hashes,flush=True)
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL,revision=REV,local_files_only=True)
    data = documents(tok)
    corpus = hashlib.sha256(str(data).encode()).hexdigest()
    print(corpus,torch.cuda.get_device_name(),flush=True)
    model = harness.AutoModelForCausalLM.from_pretrained(harness.MODEL,revision=REV,local_files_only=True,
        dtype=torch.bfloat16,attn_implementation="sdpa",device_map="cuda").eval()
    versions = [p._version for p in model.parameters()]
    pairs = {key:get_codecs(PACK if key=="control" else Path(key),model,tok) for key in hashes}
    report = {}
    with (OUT/"rows.jsonl").open("x") as f:
        for name,docs in zip(("text","symbols"),data):
            rows = []
            for i,seq in enumerate(docs):
                r = evaluate(model,tok,pairs,seq,i)
                rows.append(r)
                print(json.dumps(r,allow_nan=False),file=f,flush=True)
                print(name,i,[round(r[a]["kl"],5) for a in pairs],flush=True)
            report[name]=aggregate(rows,pairs)
    assert [p._version for p in model.parameters()]==versions
    harness.check_hooks(model)
    passed = all(r["centroid"]["ratio"]>=300 and r["centroid"]["kl"]<r["uniform"]["kl"] and
                 r["centroid"]["spans"]>=r["control"]["spans"] for r in report.values())
    meta = dict(hashes=hashes,report=report,corpus=corpus,passed=passed,gpu=torch.cuda.get_device_name(),
                seconds=time.monotonic()-start)
    (OUT/"fit.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
    print(report,passed,flush=True)


if __name__=="__main__":
    main()
