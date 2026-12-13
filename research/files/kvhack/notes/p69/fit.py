"""Measure the exchange of transmitted bytes between distinct content and repeated interiors."""
import hashlib
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p51.fit import prefill
from notes.p54.probe import N,OUT,harness,score
from notes.p55.train import get_codecs
from notes.p56.fit import transmit
from notes.p60.basis import SRC,ASSET,CODE,control
from notes.p61.clean import clean_data
from notes.p61.prompts import T,Q,load,request

HOLD = 6
DEST = Path("corrected")


def build():
    blob = control(593)
    assert hashlib.sha256(blob).hexdigest()==CODE
    first = blob.index(b"    def quantized(")
    last = blob.index(b"    @torch.no_grad()\n    def decompress(",first)
    code = blob[:first]+Path("notes/p69/span.py.in").read_bytes()+blob[last:]
    assert code.count(b"n, step, sink, _ = archive")==1
    return code.replace(b"n, step, sink, _ = archive",
       b'n, steps, sink, _, mode = archive\n        step = torch.tensor(steps,device="cuda")[mode.cuda().long(),None]')


def records(tok):
    base = clean_data(tok,1300,2*HOLD,691)
    data = base[:2*HOLD]
    for kind,seq,tags in base[2*HOLD:]:
        if kind!="text":
            continue
        def ids(x):
            return tok(x,add_special_tokens=False).input_ids
        chunk = seq[-240:]
        # A repeated article, with isolated tagged passages never duplicated in the filler.
        for _,answer in tags:
            assert all(answer[:16]!=chunk[j:j+16] for j in range(len(chunk)))
        doc = ids("<|im_start|>user\nThe following archive contains numbered notes and background material.\n")
        for i in range(20):
            if i in (4,15):
                tag,ans = tags[int(i==15)]
                doc += ids(f"\nEditor: Please archive note {tag}.\nArchivist: ")+ans+ids("\n[Filed]\n")
            else:
                doc += chunk
        doc += (chunk*8)[:N-len(doc)]
        assert len(doc)==N
        for _,answer in tags:
            assert sum(doc[j:j+T]==answer for j in range(len(doc)-T+1))==1
        data.append(("repeated",doc,tags))
    assert len(data)==3*HOLD
    return data


@torch.no_grad()
def main():
    start = time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    code = build()
    compile(code,"compress.py","exec")
    asset = (SRC/"assets.pt").read_bytes()
    assert hashlib.sha256(asset).hexdigest()==ASSET
    DEST.mkdir()
    (DEST/"compress.py").write_bytes(code)
    (DEST/"assets.pt").write_bytes(asset)
    hashes = dict(code=hashlib.sha256(code).hexdigest(),assets=ASSET,code_bytes=len(code),asset_bytes=len(asset))
    model,tok = load()
    versions = [p._version for p in model.parameters()]
    data = records(tok)
    corpus = hashlib.sha256(str(data).encode()).hexdigest()
    print("packed",hashes,corpus,flush=True)
    pairs = dict(control=get_codecs(SRC,model,tok),dual=get_codecs(DEST,model,tok))
    report = {}
    worst = 0.
    for kind in ("text","symbols","repeated"):
        full = dict(tokens=0,spans=0)
        stats = {k:dict(tokens=0,spans=0,kl=0.,wire=0) for k in pairs}
        fraction = 0.
        for domain,seq,tags in data:
            if domain!=kind:
                continue
            req = request(tok,tags)
            raw = prefill(model,seq)
            teacher = score(model,raw,req)
            gold = teacher.argmax(-1)
            valid = (gold==req[-1]).view(Q,T)
            def tally(m,x):
                m["tokens"] += int(x.sum())
                m["spans"] += int(x.all(1).sum())
            tally(full,valid)
            ids = torch.tensor([seq],device="cuda")
            for k,(enc,dec) in pairs.items():
                torch.cuda.synchronize()
                before = time.monotonic()
                obj,wire = transmit(enc.compress(raw,[],dict(input_ids=ids)))
                kv = dec.decompress(obj)
                torch.cuda.synchronize()
                if k=="dual":
                    worst = max(worst,time.monotonic()-before)
                    fraction += float(obj[0][-1].float().mean())/HOLD
                    q,steps = enc.quantized(enc.analyze(raw),N,obj[0][-1].cuda())
                    assert obj[0][1]==steps and torch.equal(dec.symbols(obj[0]),q)
                    del q
                lp = score(model,kv,req)
                kl = (teacher.exp()*(teacher-lp)).sum(-1)
                assert torch.isfinite(kl).all()
                stats[k]["kl"] += float(kl.mean())/HOLD
                stats[k]["wire"] += wire
                tally(stats[k],valid & (lp.argmax(-1)==gold).view(Q,T))
                del kv,lp,obj
            del raw,teacher
        for m in stats.values():
            m["ratio"] = N*147456*HOLD/m["wire"]
        report[kind] = dict(full=full,repeat=fraction,**stats)
        print(kind,report[kind],flush=True)
    harness.check_hooks(model)
    assert [p._version for p in model.parameters()]==versions
    def delta(k):
        return sum(v["dual"][k]-v["control"][k] for v in report.values())
    ratio = 147456*N*len(data)/sum(v["dual"]["wire"] for v in report.values())
    passed = ratio>200 and delta("kl")<0 and delta("spans")>=0
    result = dict(hashes=hashes,corpus=corpus,report=report,ratio=ratio,passed=passed,
                  seconds=time.monotonic()-start,worst_codec=worst,peak=torch.cuda.max_memory_allocated()/2**30,
                  gpu=torch.cuda.get_device_name())
    (OUT/"fit.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("result",ratio,passed,flush=True)


if __name__=="__main__":
    main()
