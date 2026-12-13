"""Retrain from zero on disjoint filler at the higher-fidelity P58 rate."""
import hashlib
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p54.probe import OUT,harness
from notes.p55.train import get_codecs
from notes.p60.basis import control,ASSET,CODE,SRC
from notes.p61.fit import CAL,HOLD,DEST,build as original,train,evaluate
from notes.p61.clean import clean_data
from notes.p61.prompts import load


def build():
    old = original()
    low,high = control(352),control(593)
    assert old.count(b"352 - 171000/n")==1
    result = old.replace(b"352 - 171000/n",b"593 - 171000/n")
    assert result.startswith(high.replace(b"class KVCompressor(Residual):",b"class Frozen(Residual):"))
    assert len(low)==len(high)
    return result


def main():
    start = time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    assert hashlib.sha256((SRC/"assets.pt").read_bytes()).hexdigest()==ASSET
    code = build()
    compile(code,"compress.py","exec")
    model,tok = load()
    docs = clean_data(tok,760,CAL+HOLD,613)
    corpus = hashlib.sha256(str(docs).encode()).hexdigest()
    versions = [p._version for p in model.parameters()]
    pair = get_codecs(SRC,model,tok)
    gains = train(model,tok,pair,docs[:2*CAL])
    assert torch.isfinite(gains).all()
    raw = torch.load(SRC/"assets.pt",map_location="cpu",weights_only=True)
    raw[0]["gains"] = gains.cpu()
    DEST.mkdir()
    (DEST/"compress.py").write_bytes(code)
    torch.save(raw,DEST/"assets.pt")
    asset = (DEST/"assets.pt").read_bytes()
    assert len(asset)<=100<<20 and len(code)<=1<<20
    hashes = dict(code=hashlib.sha256(code).hexdigest(),assets=hashlib.sha256(asset).hexdigest(),
                  code_bytes=len(code),asset_bytes=len(asset))
    print("packed",hashes,corpus,flush=True)
    report = evaluate(model,tok,pair,get_codecs(DEST,model,tok),gains,docs[2*CAL:],exhaustive=True)
    harness.check_hooks(model)
    assert [p._version for p in model.parameters()]==versions and all(p.grad is None for p in model.parameters())
    passed = all(r["dual"]["kl"]<r["control"]["kl"] and r["dual"]["spans"]>=r["control"]["spans"]
                 and r["dual"]["ratio"]>200 for r in report.values())
    meta = dict(hashes=hashes,corpus=corpus,report=report,passed=passed,gpu=torch.cuda.get_device_name(),
                peak=torch.cuda.max_memory_allocated()/2**30,seconds=time.monotonic()-start)
    (OUT/"fit.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
    print("advance",passed,flush=True)


if __name__=="__main__":
    main()
