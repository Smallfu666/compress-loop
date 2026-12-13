"""Prompt-specific binary residuals. Measure score distortion on independent future queries."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p51.fit import prefill
from notes.p54.probe import N,OUT,REV,harness,score
from notes.p55.train import get_codecs
from notes.p56.fit import transmit
from notes.p60.basis import control,SRC,CODE,ASSET
from notes.p61.clean import clean_data
from notes.p61.prompts import request,Q,T

HOLD = 8
DEST = Path("corrected")


def build():
    base = control(593)
    assert hashlib.sha256(base).hexdigest()==CODE
    return base.replace(b"class KVCompressor(Residual):",b"class Frozen(Residual):")+b"\n\n"+Path("notes/p74/binary.py.in").read_bytes()


def stage():
    code = build()
    compile(code,"compress.py","exec")
    DEST.mkdir()
    shutil.copyfile(SRC/"assets.pt",DEST/"assets.pt")
    (DEST/"compress.py").write_bytes(code)
    asset = (DEST/"assets.pt").read_bytes()
    assert hashlib.sha256(asset).hexdigest()==ASSET and len(asset)<=100<<20 and len(code)<=1<<20
    return dict(code=hashlib.sha256(code).hexdigest(),code_bytes=len(code),assets=ASSET,asset_bytes=len(asset))


def measure(original,actual,queries,idx):
    # No answers or future-state information are available inside either compressor.
    error = torch.zeros((),device="cuda")
    for (key,_),(approx,_),q in zip(original,actual,queries):
        v = q[0,:,idx].reshape(8,-1,128).float()*(128**-.5)
        diff = key[0,:,1:].float()-approx[0,:,1:].float()
        error += (v @ diff.transpose(1,2)).square_().mean()
    return float(error)/36


def raw_queries():
    return [harness.ST["queries"][i] for i in range(36)]


def diagnostic(model,tok,pairs,data):
    report = {}
    for kind in ("text","symbols"):
        full = dict(tokens=0,spans=0)
        rows = {k:dict(kl=0.,logit_mse=0.,wire=0,tokens=0,spans=0,worst=0.) for k in pairs}
        for shard,seq,tags in data:
            if shard!=kind:
                continue
            req = request(tok,tags)
            harness.ST.update(mode="prefill",W=128,queries={},masks={})
            kv = prefill(model,seq)
            past = raw_queries()
            assert all(x.shape==(1,32,128,128) for x in past)
            harness.ST.update(W=0,queries={})
            teacher = score(model,kv,req)
            future = raw_queries()
            valid = (teacher.argmax(-1)==req[-1]).view(Q,T)
            full["tokens"] += int(valid.sum())
            full["spans"] += int(valid.all(1).sum())
            metadata = dict(input_ids=torch.tensor([seq],device="cuda"),context_length=N,query_window=128)
            harness.ST.update(W=128,queries={})
            for name,(enc,dec) in pairs.items():
                torch.cuda.synchronize()
                tick = time.monotonic()
                obj,wire = transmit(enc.compress(kv,past,metadata))
                decoded = dec.decompress(obj)
                torch.cuda.synchronize()
                elapsed = time.monotonic()-tick
                if name=="control":
                    base = obj
                    original = decoded
                    cost = wire
                else:
                    assert wire>cost and transmit(obj[0])[1]==cost
                    assert torch.equal(enc.symbols(obj[0][0]),enc.symbols(base[0]))
                    assert all(torch.equal(x,y) for x,y in zip(obj[0][1],base[1]))
                    ids,table,bits = obj[1]
                    assert ids.shape==(112,) and ids.dtype==torch.int16
                    assert table.shape==(112,2,128) and table.dtype==torch.float16
                    assert bits.shape==(N-1,14) and bits.dtype==torch.uint8
                    assert len(set(ids.tolist()))==112 and 0<=int(ids.min())<=int(ids.max())<288
                    assert all(torch.equal(x[1],y[1]) and torch.equal(x[0][:,:,0],y[0][:,:,0])
                               for x,y in zip(original,decoded))
                    # Decode bit planes independently and check every selected and unselected key.
                    picked = {j:i for i,j in enumerate(ids.tolist())}
                    planes = bits.cuda().long()
                    table = table.cuda().float()
                    for l,(old,new) in enumerate(zip(original,decoded)):
                        for h in range(8):
                            i = picked.get(8*l+h)
                            x = old[0][0,h,1:]
                            if i is not None:
                                label = (planes[:,i//8]//(2**(i%8)))%2
                                x = (x.float()+table[i].index_select(0,label)).bfloat16()
                            assert torch.equal(x,new[0][0,h,1:])
                lp = score(model,decoded,req)
                kl = (teacher.exp()*(teacher-lp)).sum(-1)
                assert torch.isfinite(kl).all()
                ok = (lp.argmax(-1)==req[-1]).view(Q,T) & valid
                row = rows[name]
                row["logit_mse"] += measure(kv,decoded,future,req[3][::8])/HOLD
                row["kl"] += float(kl.mean())/HOLD
                row["wire"] += wire
                row["tokens"] += int(ok.sum())
                row["spans"] += int(ok.all(1).sum())
                row["worst"] = max(row["worst"],elapsed)
            del teacher,original,decoded,kv,lp,past,future
            print("pair",kind,rows["dual"]["wire"],rows["dual"]["spans"],flush=True)
        for row in rows.values():
            row["ratio"] = 147456*N*HOLD/row["wire"]
        report[kind] = dict(full=full,**rows)
        print(kind,report[kind],flush=True)
    return report


@torch.no_grad()
def main():
    start = time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    hashes = stage()
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL,revision=REV,local_files_only=True)
    data = clean_data(tok,1540,HOLD,741)
    corpus = hashlib.sha256(str(data).encode()).hexdigest()
    model = harness.AutoModelForCausalLM.from_pretrained(harness.MODEL,revision=REV,local_files_only=True,
        dtype=torch.bfloat16,attn_implementation="kvh",device_map="cuda").eval()
    versions = [p._version for p in model.parameters()]
    pairs = dict(control=get_codecs(SRC,model,tok),dual=get_codecs(DEST,model,tok))
    report = diagnostic(model,tok,pairs,data)
    harness.check_hooks(model)
    assert [p._version for p in model.parameters()]==versions
    def delta(k):
        return sum(v["dual"][k]-v["control"][k] for v in report.values())
    passed = (delta("logit_mse")<0 and delta("kl")<0 and delta("spans")>=0
              and all(v["dual"]["ratio"]>200 for v in report.values()))
    result = dict(hashes=hashes,corpus=corpus,report=report,passed=passed,gpu=torch.cuda.get_device_name(),
                  seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated()/2**30)
    (OUT/"fit.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("advance",passed,flush=True)


if __name__=="__main__":
    main()
