"""Offline product-code calibration and an equal-archive comparison against scalar quantization."""
import hashlib
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p51.fit import prefill
from notes.p54.probe import OUT,N,REV,harness,score
from notes.p55.train import get_codecs
from notes.p56.fit import transmit
from notes.p61 import prompts
from notes.p61.clean import clean_data
from notes.p75 import facts
from notes.p77.transfer import PACK as BASIS,verify
from notes.p82.fit import build as parent
from notes.p82.replay import PACK,NEW,digest
from notes.p84.product import assign,normalize

DEST = Path("corrected")
CAL,HOLD = 10,6


def build():
    code = parent()
    assert hashlib.sha256(code).hexdigest()==NEW
    defs = Path("notes/p84/product.py").read_bytes()
    header = b"import torch\n"
    assert defs.startswith(header)
    return (code.replace(b"class KVCompressor(Predictive):",b"class Readout(Predictive):")
            +b"\n\n"+defs[len(header):]+Path("notes/p84/extend.py.in").read_bytes())


def stage(books):
    code = build()
    compile(code,"compress.py","exec")
    DEST.mkdir()
    (DEST/"compress.py").write_bytes(code)
    raw = torch.load(PACK/"assets.pt",map_location="cpu",weights_only=True)
    raw[0]["books"] = books.half().contiguous().cpu()
    torch.save(raw,DEST/"assets.pt")
    weights = (DEST/"assets.pt").read_bytes()
    assert len(code)<1<<20 and len(weights)<100<<20
    return dict(code=hashlib.sha256(code).hexdigest(),code_bytes=len(code),
                assets=hashlib.sha256(weights).hexdigest(),asset_bytes=len(weights))


def learn(model,features,train):
    x = []
    torch.manual_seed(841)
    for i,(kind,seq,_) in enumerate(train):
        raw = prefill(model,seq)
        _,z = features.compress(raw,[],{})
        x.append(normalize(z)[0])
        del raw,z
        if i%5==0:
            print("corpus",i,kind,flush=True)
    x = torch.cat(x,1)
    books = x[:,torch.randperm(x.shape[1],device="cuda")[:256]].contiguous()
    for j in range(18):
        ids = assign(x,books)
        counts = torch.zeros(96,256,device="cuda")
        sums = torch.zeros_like(books)
        counts.scatter_add_(1,ids,torch.ones_like(ids,dtype=torch.float32))
        sums.scatter_add_(1,ids[:,:,None].expand_as(x),x)
        books = torch.where(counts[:,:,None]>0,sums/counts[:,:,None].clamp_min(1),books)
        if j%5==0:
            print("round",j,int(counts.min()),flush=True)
    assert torch.isfinite(books.half()).all()
    return books.half()


def compare(model,tok,features,books,pairs,held):
    report = {}
    for kind,seq,tags in held:
        harness.ST.update(mode="prefill",W=128,queries={},masks={})
        raw = prefill(model,seq)
        q = [harness.ST["queries"][i] for i in range(36)]
        primary,z = features.compress(raw,[],{})
        _,stats = normalize(z)
        row = report.setdefault(kind,dict(full=0))
        payloads = {}
        for name,(enc,dec) in pairs.items():
            torch.cuda.synchronize()
            start = time.monotonic()
            packet,wire = transmit(enc.compress(raw,q,dict(context_length=N)))
            restored = dec.decompress(packet)
            torch.cuda.synchronize()
            dt = time.monotonic()-start
            main,side = packet[0]
            assert main[0]==N and main[1]==primary[1] and torch.equal(dec.symbols(main),features.symbols(primary))
            values = dec.unpack(side)
            if name=="product":
                idx,s = side
                assert idx.shape==(N-1,96) and idx.dtype==torch.uint8 and torch.equal(s.cuda(),stats)
                table = books.view(-1,4).float()
                flat = idx.long().cuda()+torch.arange(96,device="cuda")*256
                plain = table.index_select(0,flat.flatten()).reshape(N-1,384)
                assert torch.equal(plain*stats[1].float()+stats[0].float(),values)
            mse = float(((values-z)/stats[1].float()).square().mean())
            payloads[name] = restored,wire,mse,dt
        src = facts if kind=="facts" else prompts
        request = src.request(tok,tags)
        teacher = score(model,raw,request)
        valid = (teacher.argmax(-1)==request[-1]).view(src.Q,src.T)
        row["full"] += int(valid.all(1).sum())
        for name,(restored,wire,mse,dt) in payloads.items():
            lp = score(model,restored,request)
            kl = (teacher.exp()*(teacher-lp)).sum(-1)
            assert torch.isfinite(kl).all()
            same = valid & (lp.argmax(-1)==request[-1]).view(src.Q,src.T)
            arm = row.setdefault(name,dict(kl=0.,mse=0.,spans=0,tokens=0,wire=0,worst=0.))
            arm["wire"] += wire
            arm["ratio"] = 147456*N*HOLD/arm["wire"]
            arm["kl"] += float(kl.mean())/HOLD
            arm["mse"] += mse/HOLD
            arm["spans"] += int(same.all(1).sum())
            arm["tokens"] += int(same.sum())
            arm["worst"] = max(arm["worst"],dt)
        print(kind,row["control"]["spans"],row["product"]["spans"],flush=True)
        del raw,payloads,restored,q,z,teacher,lp
        harness.check_hooks(model)
    return report


@torch.no_grad()
def main():
    tick = time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    verify()
    digest()
    compile(build(),"compress.py","exec")
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL,revision=REV,local_files_only=True)
    model = harness.AutoModelForCausalLM.from_pretrained(harness.MODEL,revision=REV,local_files_only=True,
        dtype=torch.bfloat16,attn_implementation="kvh",device_map="cuda").eval()
    versions = [p._version for p in model.parameters()]
    docs = clean_data(tok,2110,CAL+HOLD,841)
    entities = facts.examples(tok,CAL+HOLD,842)
    train = docs[:2*CAL]+entities[:CAL]
    held = docs[2*CAL:]+entities[CAL:]
    assert len({tuple(s) for _,s,_ in train+held})==len(train)+len(held)==3*(CAL+HOLD)
    # Inspect the input to the existing side quantizer on a separate analysis object.
    features = harness.load_solution(str(BASIS/"compress.py"),model,tok)
    features.pack = lambda z:z
    harness.ST.update(mode="prefill",W=128,queries={},masks={})
    books = learn(model,features,train)
    hashes = stage(books)
    pairs = dict(control=get_codecs(PACK,model,tok),product=get_codecs(DEST,model,tok))
    report = compare(model,tok,features,books,pairs,held)
    assert versions==[p._version for p in model.parameters()]
    def delta(k):
        return sum(v["product"][k]-v["control"][k] for v in report.values())
    passed = (delta("mse")<0 and delta("kl")<0 and delta("spans")>=0
              and report["facts"]["product"]["spans"]>=report["facts"]["control"]["spans"]
              and all(v["product"]["ratio"]>200 for v in report.values()))
    meta = dict(hashes=hashes,report=report,corpus=hashlib.sha256(str(train+held).encode()).hexdigest(),
                passed=passed,seconds=time.monotonic()-tick,peak=torch.cuda.max_memory_allocated()/2**30,
                gpu=torch.cuda.get_device_name())
    (OUT/"fit.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
    print(report,passed,flush=True)


if __name__=="__main__":
    main()
