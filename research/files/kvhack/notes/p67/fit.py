"""Measure actual storage and require bit-exact K/V after reversible symbol prediction."""
import hashlib
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p51.fit import prefill
from notes.p54.probe import N,OUT,harness
from notes.p55.train import get_codecs
from notes.p56.fit import transmit
from notes.p60.basis import SRC,ASSET,CODE,control
from notes.p61.clean import clean_data
from notes.p61.prompts import load
from tools.sens import wikitext_segments


def build(width):
    blob = control(593)
    assert hashlib.sha256(blob).hexdigest()==CODE and width in (1,2)
    first = blob.index(b"    @torch.no_grad()\n    def compress(")
    last = blob.index(b"    @torch.no_grad()\n    def decompress(",first)
    ext = b"    width = "+str(width).encode()+b"\n\n"+Path("notes/p67/anchor.py.in").read_bytes()
    result = blob[:first]+ext+blob[last:]
    assert result.count(b"n, step, sink, _ = archive")==1
    return result.replace(b"n, step, sink, _ = archive",b"n, step, sink, _, _, _ = archive")


def prepare(folder,width):
    folder.mkdir()
    code = build(width)
    compile(code,"compress.py","exec")
    (folder/"compress.py").write_bytes(code)
    (folder/"assets.pt").write_bytes((SRC/"assets.pt").read_bytes())
    assert len(code)<=1<<20 and hashlib.sha256((folder/"assets.pt").read_bytes()).hexdigest()==ASSET
    return hashlib.sha256(code).hexdigest()


def samples(tok):
    yield from ((kind,seq) for kind,seq,_ in clean_data(tok,1190,4,671))
    body = wikitext_segments(tok,1206,N)[1202:]
    for seq in body:
        # Seven out of eight equal-length blocks share text, with an independent middle block.
        x = seq[:N//8]
        yield "repeated",x*4+seq[N//2:5*N//8]+x*3


@torch.no_grad()
def main():
    start = time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    hashes = {name:prepare(Path(name),width) for name,width in (("single",1),("double",2))}
    model,tok = load()
    versions = [p._version for p in model.parameters()]
    runs = {k:get_codecs(Path(k),model,tok) for k in hashes}
    orig,ref = get_codecs(SRC,model,tok)
    data = list(samples(tok))
    assert len(data)==12 and len({tuple(s) for k,s in data})==12
    corpus = hashlib.sha256(str(data).encode()).hexdigest()
    print(corpus,hashes,flush=True)
    sizes = {kind:dict(control=0,single=0,double=0) for kind in ("text","symbols","repeated")}
    times = {k:0. for k in runs}
    for kind,seq in data:
        assert len(seq)==N
        raw = prefill(model,seq)
        info = dict(input_ids=torch.tensor([seq],device="cuda"))
        base,old = transmit(orig.compress(raw,[],info))
        reference = ref.decompress(base)
        symbols = ref.symbols(base[0])
        sizes[kind]["control"] += old
        for key,(enc,dec) in runs.items():
            torch.cuda.synchronize()
            then = time.monotonic()
            obj,wire = transmit(enc.compress(raw,[],info))
            restored = dec.decompress(obj)
            torch.cuda.synchronize()
            times[key] = max(times[key],time.monotonic()-then)
            assert torch.equal(dec.symbols(obj[0]),symbols)
            assert obj[0][1]==base[0][1] and torch.equal(obj[0][2],base[0][2])
            assert all(torch.equal(a,b) for a,b in zip(base[1],obj[1]))
            assert all(torch.equal(a,b) for before,after in zip(reference,restored) for a,b in zip(before,after))
            sizes[kind][key] += wire
            del obj,restored
        print(kind,sizes[kind],flush=True)
        del raw,base,reference,symbols
    harness.check_hooks(model)
    assert [p._version for p in model.parameters()]==versions
    totals = {k:sum(r[k] for r in sizes.values()) for k in ("control","single","double")}
    savings = {k:1-totals[k]/totals["control"] for k in runs}
    ratios = {k:N*147456*len(data)/size for k,size in totals.items()}
    result = dict(corpus=corpus,hashes=hashes,sizes=sizes,totals=totals,savings=savings,ratios=ratios,
                  seconds=time.monotonic()-start,worst_codec=times,peak=torch.cuda.max_memory_allocated()/2**30,
                  gpu=torch.cuda.get_device_name(),bit_exact=True,passed=max(savings.values())>=.05)
    (OUT/"fit.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("result",totals,savings,ratios,result["passed"],flush=True)


if __name__=="__main__":
    main()
