"""Fire a short offline cache-distillation test. Only synthesized document text participates."""
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"solutions"))
import v27

REV = "c1899de289a04d12100db370d81485cdf75e47ca"
MODEL = "Qwen/Qwen3-0.6B"


def test_contract():
    for n in (32, 128, 4096, 8192, 16384):
        keep, rehearsal = v27.landmarks(torch.arange(n)[None] % 67)
        assert keep.numel()==v27.capacity(n) and (keep.diff()>0).all()
        assert rehearsal.numel() <= 192 and (keep[:4]==torch.arange(4)).all()
    for n in (4096,8192,16384):
        anchors = torch.randn(36,2,8,4,128).bfloat16()
        shape = (36*2*8*(v27.capacity(n)-4)*4,32)
        scales = torch.rand(shape[0],1).half()
        codes = torch.randn(shape).clamp(-3,3)
        buf = io.BytesIO()
        torch.save(v27.pack(anchors,scales,codes),buf)
        assert n*147456/buf.tell()>120


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    test_contract()
    print("rate and shape checks passed",flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV,local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV,local_files_only=True,
                                                dtype=torch.float32,attn_implementation="sdpa").eval()
    text = "\n".join(f"At office {101+i} the parcel had tag {630182+(i*7727)%295301}. The inspection finished on schedule." for i in range(96))
    ids = tok(text,return_tensors="pt",add_special_tokens=False).input_ids
    cache = DynamicCache()
    model(input_ids=ids,past_key_values=cache,use_cache=True,logits_to_keep=1)
    kv = [(layer.keys,layer.values) for layer in cache.layers]
    before = [p._version for p in model.parameters()]
    versions = [a._version for pair in kv for a in pair]
    baseline,_ = v27.distill(model,kv,ids,0)
    t=time.monotonic()
    wire, losses = v27.distill(model,kv,ids)
    elapsed=time.monotonic()-t
    assert before==[p._version for p in model.parameters()] and all(p.grad is None for p in model.parameters())
    assert versions==[a._version for pair in kv for a in pair]
    assert torch.equal(wire["prefix"],baseline["prefix"]) and torch.equal(wire["packed"],baseline["packed"])
    with tempfile.TemporaryDirectory() as tmp:
        src, out = Path(tmp)/"src.pt", Path(tmp)/"out.pt"
        torch.save(wire,src.open("wb"))
        size=src.stat().st_size
        code = """import torch, sys
sys.path.insert(0,sys.argv[1])
from v27 import KVCompressor
torch.save(KVCompressor(None,None).decompress(torch.load(sys.argv[2],weights_only=True)),sys.argv[3])
"""
        subprocess.run([sys.executable,"-c",code,str(Path(v27.__file__).parent),str(src),str(out)],check=True)
        decoded = torch.load(out,weights_only=True)
        assert len(decoded)==len(kv)
        for pair,check in zip(decoded,v27.unpack(wire)):
            for x,y in zip(pair,check):
                assert torch.isfinite(x).all() and torch.equal(x,y) and x.shape[2]==v27.capacity(ids.numel())
    ratio=sum(a.numel()*2 for pair in kv for a in pair)/size
    print(json.dumps(dict(n=ids.numel(),seconds=elapsed,losses=losses,bytes=size,ratio=ratio,
                          different_scales=int((wire["scale"]!=baseline["scale"]).sum()),
                          promote=ratio>120 and elapsed<60 and min(losses)<losses[0])),flush=True)


if __name__=="__main__":
    main()
