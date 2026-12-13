"""Prove exactness of the new wire format in a process with no original model or memory."""
import hashlib
import io
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p29.screen import harness,REV
from notes.p36.transfer import actual_length
from notes.p51.fit import prefill
from notes.p55.train import get_codecs
from notes.p56.fit import transmit
from notes.p77.transfer import PACK as SRC,NEW as CODE,FIXED as ASSET,verify as check_previous
from notes.p72.boundary import fingerprint
from notes.p72.replay import complete,files,ROOT,OUT
from notes.p80.fit import build

PACK = ROOT/"p80-fit/kvhack/corrected"
NEW = "c5a78f38275252084a72ad7f4c672dd9b979d1c34f6601e36e5012be9e451198"
FIXED = "4545d00df148522ac0198083edeb996fc61dd1e6085feb56f603341f31759972"


def verify():
    check_previous()
    complete(ROOT/"p80-fit/out")
    base = files(SRC,CODE,ASSET)
    fit = json.loads((ROOT/"p80-fit/out/fit.json").read_text())
    assert fit["passed"] and fit["hashes"]==files(PACK,NEW,FIXED)
    assert build()==(PACK/"compress.py").read_bytes()
    return dict(control=base,lifting=fit["hashes"])


def independent(tok):
    seen,ctx = set(),set()
    for name in ("tasks","reading","talk"):
        info = json.loads((ROOT/("p72-"+name)/"out/summary.json").read_text())
        seen.update(info["ids"])
        ctx.update(info["contexts"])
    assert len(seen)==len(ctx)==96
    samples = harness.load_items([4096,8192,16384],1,"kvh",31)
    assert len(samples)==39
    for item in samples:
        n = actual_length(tok,item)
        uid = harness.item_identity(item)
        cid = hashlib.sha256(item["context"].encode()).hexdigest()
        if uid in seen or cid in ctx or not 4096<=n<=16384:
            print("excluded before inference",item["id"],n,flush=True)
            continue
        seen.add(uid)
        ctx.add(cid)
        yield item,n,uid,cid


@torch.no_grad()
def write():
    start = time.monotonic()
    hashes = verify()
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL,revision=REV,local_files_only=True)
    data = list(independent(tok))
    assert data
    model = harness.AutoModelForCausalLM.from_pretrained(harness.MODEL,revision=REV,local_files_only=True,
        dtype=torch.bfloat16,attn_implementation="sdpa",device_map="cuda").eval()
    versions = [w._version for w in model.parameters()]
    ae,ad = get_codecs(SRC,model,tok)
    be,bd = get_codecs(PACK,model,tok)
    rows = []
    for i,(item,n,uid,cid) in enumerate(data):
        sep = "\u2063KVHSPLIT\u2063"
        text = tok.apply_chat_template([{"role":"user","content":item["context"]+sep+item["question"]}],
                tokenize=False,add_generation_prompt=True,enable_thinking=False).split(sep)[0]
        seq = tok(text,add_special_tokens=False).input_ids
        assert len(seq)==n
        torch.cuda.reset_peak_memory_stats()
        tick = time.monotonic()
        raw = prefill(model,seq)
        a,wire = transmit(ae.compress(raw,[],{}))
        buff = io.BytesIO()
        torch.save(be.compress(raw,[],{}),buff)
        b = torch.load(io.BytesIO(buff.getvalue()),weights_only=True)
        assert torch.equal(ad.symbols(a[0]).int(),bd.symbols(b[0]).int()) and a[0][1]==b[0][1]
        assert all(torch.equal(x,y) for x,y in zip(a[1],b[1]))
        del raw
        expected = ad.decompress(a)
        actual = bd.decompress(b)
        assert all(torch.equal(x,y) for p,q in zip(expected,actual) for x,y in zip(p,q))
        torch.cuda.synchronize()
        elapsed = time.monotonic()-tick
        del actual
        Path(f"check-{i}.pt").write_bytes(buff.getvalue())
        record = dict(id=uid,ctx=cid,task=item["task"],n=n,raw=n*147456,before=wire,after=buff.tell(),
                      seconds=elapsed,peak=torch.cuda.max_memory_allocated()/2**30,sha=fingerprint(expected,n))
        del expected
        rows.append(record)
        print(i,item["task"],n,wire,buff.tell(),flush=True)
        harness.check_hooks(model)
    assert [w._version for w in model.parameters()]==versions
    Path("transfer.json").write_text(json.dumps(dict(rows=rows,hashes=hashes,write=time.monotonic()-start)))


@torch.no_grad()
def read():
    start = time.monotonic()
    meta = json.loads(Path("transfer.json").read_text())
    assert verify()==meta["hashes"]
    dec = harness.load_solution(str(PACK/"compress.py"),None,None)
    rows = meta["rows"]
    for i,row in enumerate(rows):
        path = Path(f"check-{i}.pt")
        assert row["after"]==path.stat().st_size
        obj = torch.load(path,weights_only=True)
        assert fingerprint(dec.decompress(obj),row["n"])==row["sha"]
        print("verified",i,flush=True)
    raw,before,after = [sum(r[k] for r in rows) for k in ("raw","before","after")]
    meta.update(raw=raw,before=before,after=after,count=len(rows),tasks=sorted(set(r["task"] for r in rows)),
                original=raw/before,ratio=raw/after,saving=1-after/before,read=time.monotonic()-start,
                worst=max(r["seconds"] for r in rows),peak=max(r["peak"] for r in rows),
                corpus=hashlib.sha256("\n".join(r["id"] for r in rows).encode()).hexdigest(),
                gpu=torch.cuda.get_device_name(),passed=after<=.98*before)
    (OUT/"transfer.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
    print({k:v for k,v in meta.items() if k!="rows"},flush=True)


if __name__=="__main__":
    assert harness.PROTOCOL=="agnostic:mask=normal"
    {"write":write,"read":read}[sys.argv[1]]()
