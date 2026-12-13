"""Encoder-only rate-distortion quantization on the frozen #178 codec at budget 352."""
import hashlib
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p51.fit import prefill
from notes.p54.probe import OUT, harness
from notes.p55.train import get_codecs
from notes.p56.fit import transmit
from notes.p60.basis import control,ASSET
from notes.p61.fit import SRC,CODE
from notes.p61.clean import clean_data
from notes.p61.prompts import load
from notes.p66.fit import evaluate, HOLD

DEST = Path("corrected")
RDOQ = Path("notes/p68/rdoq.py.in")
BUDGET = b"8 * (352 - 171000/n)"


def build():
    # Only Base.quantized changes; the archive format, the decoder and the side stream code stay as they are.
    blob = control(352)
    assert (SRC/"compress.py").read_bytes()==blob and hashlib.sha256(blob).hexdigest()==CODE
    assert blob.count(b"    def quantized(")==1
    a = blob.index(b"    def quantized(")
    b = blob.index(b"    @torch.no_grad()",a)
    new = RDOQ.read_bytes()
    assert blob[a:b].count(BUDGET)==1 and new.count(BUDGET)==1
    return blob[:a]+new+blob[b:]


def stage():
    code = build()
    asset = (SRC/"assets.pt").read_bytes()
    assert hashlib.sha256(asset).hexdigest()==ASSET
    DEST.mkdir()
    (DEST/"compress.py").write_bytes(code)
    (DEST/"assets.pt").write_bytes(asset)
    assert len(code)<=1<<20 and len(asset)<=100<<20
    return dict(code=hashlib.sha256(code).hexdigest(),assets=ASSET,code_bytes=len(code),asset_bytes=len(asset))


@torch.no_grad()
def check(model,pairs,records):
    # Time both encoders and confirm that the original decoder reads the new archive exactly as the copy does.
    worst = {k:0. for k in pairs}
    steps = {k:0. for k in pairs}
    for _,seq,_ in records:
        raw = prefill(model,seq)
        info = dict(input_ids=torch.tensor([seq],device="cuda"))
        sent = {}
        for k,(enc,_) in pairs.items():
            torch.cuda.synchronize()
            begin = time.monotonic()
            archive = enc.compress(raw,[],info)
            torch.cuda.synchronize()
            worst[k] = max(worst[k],time.monotonic()-begin)
            sent[k],_ = transmit(archive)
            steps[k] += float(sent[k][0][1])/len(records)
            del archive
        a = pairs["control"][1].decompress(sent["rdoq"])
        b = pairs["rdoq"][1].decompress(sent["rdoq"])
        assert all(torch.equal(x,y) for p,q in zip(a,b) for x,y in zip(p,q))
        del raw,sent,a,b
    result = dict(seconds=worst,step=steps)
    print("check",result,flush=True)
    return result


def main():
    start = time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    assert hashlib.sha256((SRC/"assets.pt").read_bytes()).hexdigest()==ASSET
    compile(build(),"compress.py","exec")
    model,tok = load()
    versions = [p._version for p in model.parameters()]
    data = clean_data(tok,1260,8,681)
    assert len(data)==2*HOLD and sum(k=="text" for k,_,_ in data)==HOLD
    corpus = hashlib.sha256(str(data).encode()).hexdigest()
    hashes = stage()
    print("packed",hashes,corpus,flush=True)
    pairs = dict(control=get_codecs(SRC,model,tok),rdoq=get_codecs(DEST,model,tok))
    timing = check(model,pairs,data)
    report = evaluate(model,tok,pairs,data)
    harness.check_hooks(model)
    assert [p._version for p in model.parameters()]==versions and all(p.grad is None for p in model.parameters())
    def delta(k):
        return sum(v["rdoq"][k]-v["control"][k] for v in report.values())
    passed = (delta("kl")<0 and delta("spans")>=0
              and all(v["rdoq"]["ratio"]>300 for v in report.values()))
    meta = dict(hashes=hashes,control=dict(code=CODE,assets=ASSET,budget=352),corpus=corpus,timing=timing,
                report=report,passed=passed,gpu=torch.cuda.get_device_name(),
                peak=torch.cuda.max_memory_allocated()/2**30,seconds=time.monotonic()-start)
    OUT.mkdir(exist_ok=True)
    (OUT/"fit.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
    print("advance",passed,flush=True)


if __name__=="__main__":
    main()
