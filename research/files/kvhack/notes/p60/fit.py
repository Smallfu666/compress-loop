"""Refit the correction stream for a fresh base and compare at matching byte budgets."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p54.probe import REV, OUT, harness
from notes.p55.train import get_codecs
from notes.p58.fit import fit, compare
from notes.p58.prompts import samples, FIT, HOLD
from notes.p60.basis import build, control, SRC, ASSET

BASE = Path.cwd().parents[1]/"p60-basis"
DEST = Path("corrected")


def save(folder,blob,asset):
    folder.mkdir()
    if isinstance(asset,Path):
        shutil.copyfile(asset,folder/"assets.pt")
    else:
        torch.save(asset,folder/"assets.pt")
    (folder/"compress.py").write_bytes(blob)
    raw = (folder/"assets.pt").read_bytes()
    assert 0<len(raw)<=100<<20 and 0<len(blob)<=1<<20
    return dict(code=hashlib.sha256(blob).hexdigest(),code_bytes=len(blob),
                assets=hashlib.sha256(raw).hexdigest(),asset_bytes=len(raw))


def main(budget,digest):
    start = time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    source = BASE/"kvhack/metric/assets.pt"
    assert all((BASE/"out"/p).read_text().strip()=="0" for p in ("rc.txt","inner_rc.txt"))
    meta = json.loads((BASE/"out/fit.json").read_text())
    assert meta["passed"] and hashlib.sha256(source.read_bytes()).hexdigest()==meta["assets"]==digest
    cm = save(Path("baseline"),control(budget),SRC/"assets.pt")
    assert cm["assets"]==ASSET
    blob = build(budget)
    assert hashlib.sha256(blob).hexdigest()==meta["code"][(593,352).index(budget)]
    # End the derived module at Base, so the coarse path is exactly the deployed one.
    coarse = blob.split(b"class Residual(Base):")[0]+b"class KVCompressor(Base):\n    pass\n"
    save(Path("coarse"),coarse,source)
    print("control",cm,"budget",budget,torch.cuda.get_device_name(),flush=True)
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL,revision=REV,local_files_only=True)
    data = samples(tok,start=470,count=FIT+HOLD,seed=601)
    corpus = hashlib.sha256(str(data).encode()).hexdigest()
    assert len({tuple(r[2]) for r in data})==2*(FIT+HOLD)
    model = harness.AutoModelForCausalLM.from_pretrained(harness.MODEL,revision=REV,local_files_only=True,
        dtype=torch.bfloat16,attn_implementation="sdpa",device_map="cuda").eval()
    model.requires_grad_(False)
    versions = [p._version for p in model.parameters()]
    side = fit(model,tok,get_codecs(Path("coarse"),model,tok),data[:2*FIT])
    blocks = torch.load(source,map_location="cpu",weights_only=True)
    blocks[0]["side"] = side
    hashes = save(DEST,blob,blocks)
    print("packed",hashes,corpus,flush=True)
    pairs = dict(control=get_codecs(Path("baseline"),model,tok),dual=get_codecs(DEST,model,tok))
    report = compare(model,tok,pairs,data[2*FIT:])
    harness.check_hooks(model)
    assert [p._version for p in model.parameters()]==versions and all(p.grad is None for p in model.parameters())
    totals = {k:sum(r[k]["first"]+r[k]["rest"] for r in report.values()) for k in pairs}
    passed = (totals["dual"]<totals["control"] and all(r["dual"]["ratio"]>200 for r in report.values())
              and sum(r["dual"]["spans"]-r["control"]["spans"] for r in report.values())>=0)
    record = dict(hashes=hashes,control=cm,corpus=corpus,report=report,totals=totals,budget=budget,passed=passed,
                  gpu=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_allocated()/2**30,
                  seconds=time.monotonic()-start)
    (OUT/"fit.json").write_text(json.dumps(record,indent=2,allow_nan=False))
    print("advance",passed,flush=True)


if __name__=="__main__":
    main(int(sys.argv[1]),sys.argv[2])
