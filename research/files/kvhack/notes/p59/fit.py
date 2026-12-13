"""Fit a per-prefix temperature and low-frequency offset, check on disjoint future queries."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p51.fit import prefill
from notes.p54.probe import REV, N, OUT, harness, score
from notes.p55.train import get_codecs
from notes.p56.fit import transmit
from notes.p58.fit import build as original
from notes.p58.prompts import samples, requests, Q, T

SRC = Path.cwd().parents[1]/"p58-fit/kvhack/corrected"
CODE = "4d4c5a78dd1f7c5c12a4aebbdb5d3f33a4b7160497956255c320e434d6643c4c"
ASSET = "c789fba6948b0ad23d23fa6fca68acd1f2c033e1d4d7e5f7bda7a7e11864c790"
DEST = Path("corrected")
HOLD = 6


def build():
    base = original()
    assert hashlib.sha256(base).hexdigest()==CODE
    return base.replace(b"class KVCompressor(Residual):",b"class Quantized(Residual):")+Path("notes/p59/partition.py.in").read_bytes()


def stage():
    assert (SRC/"compress.py").read_bytes()==original()
    DEST.mkdir()
    shutil.copyfile(SRC/"assets.pt",DEST/"assets.pt")
    code = build()
    (DEST/"compress.py").write_bytes(code)
    asset = (DEST/"assets.pt").read_bytes()
    assert hashlib.sha256(asset).hexdigest()==ASSET and len(asset)<=100<<20 and len(code)<=1<<20
    return dict(code=hashlib.sha256(code).hexdigest(),code_bytes=len(code),assets=ASSET,asset_bytes=len(asset))


def capture():
    queries = harness.ST["queries"]
    return [queries[i] for i in range(36)]


def logz(kv, queries, positions):
    result = []
    for (key,_),q in zip(kv,queries):
        y = q[0,:,positions].reshape(8,-1,128).float()*(128**-.5)
        z = y @ key[0,:,1:].float().transpose(1,2)
        result.append(z.logsumexp(-1))
    return torch.stack(result)


def test(model,tok,pairs,data):
    report = {}
    for kind in ("text","symbols"):
        row = {k:dict(first=0.,rest=0.,partition=0.,wire=0,spans=0,tokens=0,worst=0.) for k in pairs}
        full = [0,0]
        for i,shard,seq,tags in data:
            if shard!=kind:
                continue
            req = requests(tok,tags)
            harness.ST.update(mode="prefill",W=64,queries={},masks={})
            raw = prefill(model,seq)
            past = capture()
            assert all(x.shape==(1,32,64,128) for x in past)
            harness.ST.update(W=0,queries={})
            teacher = score(model,raw,req)
            future = capture()
            assert all(t.size(2)==req[0].size(1) for t in future)
            positions = req[3][::6]
            partition = logz(raw,future,positions)
            expected = teacher.argmax(-1)
            gold = (expected==req[-1]).view(Q,T)
            full[0] += int(gold.sum())
            full[1] += int(gold.all(1).sum())
            metadata = dict(input_ids=torch.tensor([seq],device="cuda"),context_length=N,query_window=64)
            base = None
            for k,(enc,dec) in pairs.items():
                harness.ST.update(W=64,queries={})
                torch.cuda.synchronize()
                start = time.monotonic()
                archive,wire = transmit(enc.compress(raw,past,metadata))
                decoded = dec.decompress(archive)
                torch.cuda.synchronize()
                m = row[k]
                m["worst"] = max(m["worst"],time.monotonic()-start)
                if k=="control":
                    base = archive
                else:
                    assert transmit(archive[0])[1]==transmit(base)[1]
                    assert torch.equal(enc.symbols(archive[0][0]),enc.symbols(base[0]))
                    assert all(torch.equal(x[0][:,:,0],y[0][:,:,0]) for x,y in zip(raw,decoded))
                    assert wire>row["control"]["last"] and archive[1].shape==(36,8,49)
                lp = score(model,decoded,req)
                kl = (teacher.exp()*(teacher-lp)).sum(-1).view(Q,T)
                z = logz(decoded,future,positions)
                match = (lp.argmax(-1)==expected).view(Q,T) & gold
                assert torch.isfinite(kl).all() and torch.isfinite(z).all()
                m["partition"] += float((z-partition).square().mean())/HOLD
                m["wire"] += wire
                m["last"] = wire
                m["first"] += float(kl[:,:4].mean())/HOLD
                m["rest"] += float(kl[:,4:].mean())/HOLD
                m["spans"] += int(match.all(1).sum())
                m["tokens"] += int(match.sum())
                del decoded,archive,lp,z
            print(kind,i,row["dual"]["partition"],row["dual"]["rest"],flush=True)
            del raw,teacher,future
        for item in row.values():
            item["ratio"] = 147456*N*HOLD/item["wire"]
            del item["last"]
        report[kind] = dict(full=full,**row)
        print(kind,report[kind],flush=True)
    return report


@torch.no_grad()
def main():
    start = time.monotonic()
    hashes = stage()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL,revision=REV,local_files_only=True)
    data = samples(tok,start=410,count=HOLD,seed=59)
    corpus = hashlib.sha256(str(data).encode()).hexdigest()
    assert len({tuple(r[2]) for r in data})==2*HOLD
    print("corpus",corpus,hashes,torch.cuda.get_device_name(),flush=True)
    model = harness.AutoModelForCausalLM.from_pretrained(harness.MODEL,revision=REV,local_files_only=True,
        dtype=torch.bfloat16,attn_implementation="kvh",device_map="cuda").eval()
    versions = [p._version for p in model.parameters()]
    pairs = dict(control=get_codecs(SRC,model,tok),dual=get_codecs(DEST,model,tok))
    report = test(model,tok,pairs,data)
    harness.check_hooks(model)
    assert [p._version for p in model.parameters()]==versions
    def delta(metric):
        return sum(r["dual"][metric]-r["control"][metric] for r in report.values())
    passed = (delta("first")+delta("rest")<0 and delta("partition")<0 and delta("spans")>=0
              and all(r["dual"]["ratio"]>200 for r in report.values()))
    meta = dict(hashes=hashes,corpus=corpus,report=report,passed=passed,
                gpu=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_allocated()/2**30,
                seconds=time.monotonic()-start)
    (OUT/"fit.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
    print("advance",passed,flush=True)


if __name__=="__main__":
    main()
