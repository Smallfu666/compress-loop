"""Fresh overlapping-source audit and disjoint validation. Frozen P61 model and prior."""
import hashlib
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p61.fit import ROOT, SRC, OUT, harness, get_codecs, build, evaluate, ASSET
from notes.p61.prompts import data, load
from notes.p61.clean import clean_data,overlaps

PACK = ROOT/"p61-fit/kvhack/corrected"
CODE = "6e88cee93ec60f5324cc66a6a9f35c9ea9f6e9bafdaefe42c09c3e2522265689"
GAIN = "ac0f3e0c036af74ba4a3b1b38ab0ce1f8e9c28fdce1e7500b8550578711d0ad1"


@torch.no_grad()
def main():
    start = time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    assert (PACK/"compress.py").read_bytes()==build() and hashlib.sha256(build()).hexdigest()==CODE
    assert hashlib.sha256((PACK/"assets.pt").read_bytes()).hexdigest()==GAIN
    assert hashlib.sha256((SRC/"assets.pt").read_bytes()).hexdigest()==ASSET
    model,tok = load()
    versions = [p._version for p in model.parameters()]
    prior = data(tok,530,19,611)
    assert hashlib.sha256(str(prior).encode()).hexdigest()=="32fd875d7857fd73a58cece47026c48adb1ffb5a53d88afa6d3c2de146dd09b2"
    stats = overlaps(tok,prior)
    audit = {}
    for stage,subset in (("training",stats[:24]),("held",stats[24:])):
        audit[stage] = {}
        for group in ("text","symbols"):
            rows = [o for o in subset if o[0]==group]
            audit[stage][group] = dict(count=len(rows),affected=sum(x>0 for _,x,_ in rows),
                                       requests=sum(y for _,_,y in rows))
    print("previous overlap",audit,flush=True)
    held = clean_data(tok,560,10,612)
    assert not ({tuple(v[1]) for v in prior} & {tuple(v[1]) for v in held})
    digest = hashlib.sha256(str(held).encode()).hexdigest()
    gains = torch.load(PACK/"assets.pt",weights_only=True,map_location="cuda")[0]["gains"]
    report = evaluate(model,tok,get_codecs(SRC,model,tok),get_codecs(PACK,model,tok),gains,held,True)
    harness.check_hooks(model)
    assert [p._version for p in model.parameters()]==versions
    def delta(k):
        return sum(v["dual"][k]-v["control"][k] for v in report.values())
    passed = (delta("kl")<=0 and delta("spans")>=2 and delta("tokens")>0 and
              all(v["dual"]["ratio"]>200 and v["dual"]["spans"]>=v["control"]["spans"] and
                  v["dual"]["tokens"]>=v["control"]["tokens"] for v in report.values()))
    result = dict(code=CODE,assets=GAIN,corpus=digest,audit=audit,report=report,passed=passed,
                  seconds=time.monotonic()-start,gpu=torch.cuda.get_device_name(),
                  peak=torch.cuda.max_memory_allocated()/2**30)
    (OUT/"verify.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("advance",passed,flush=True)


if __name__=="__main__":
    main()
