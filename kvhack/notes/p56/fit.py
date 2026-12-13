"""Fit dedicated residual channels on a frozen, already quantized coarse archive."""
import hashlib
import io
import json
from pathlib import Path
import random
import sys
import time
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p51.fit import bundle, prefill
from notes.p54.probe import CODE, N, OUT, REV, harness, request, score
from notes.p55.train import get_codecs
from tools.sens import wikitext_segments

SRC = Path.cwd().parents[1]/"p55-train/kvhack/sensitive"
DIGEST = "c1228c06f15a8eddaad35fb1ba642a97a4a20e5b848a203f69324a61da314b89"
DEST = Path("corrected")
FIT, HOLD = 14, 6


def documents(tok):
    texts = wikitext_segments(tok, 282+FIT+HOLD, N)[282:]
    rng = random.Random(56)
    tables = []
    for text in texts:
        ids = text[:5].copy()
        while len(ids)<N:
            serial = rng.getrandbits(104).to_bytes(13,"big").hex()
            ref = "".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(6))
            s = f"\nCatalogue {ref} | number {serial} | record {rng.randrange(10**10,10**11)}."
            ids.extend(tok(s,add_special_tokens=False).input_ids)
        tables.append(ids[:N])
    assert len({tuple(s) for s in texts+tables})==2*(FIT+HOLD)
    return texts,tables


def build():
    code = bundle()
    assert code == (SRC/"compress.py").read_bytes() and hashlib.sha256(code).hexdigest()==CODE
    assert code.count(b"class KVCompressor:") == code.count(b"689 - 171000/n") == 1
    code = code.replace(b"class KVCompressor:",b"class Base:").replace(b"689 - 171000/n",b"593 - 171000/n")
    extra = Path("notes/p56/append.py.in").read_bytes()
    return code + extra


def stage(side):
    blob = build()
    assert len(blob) <= 1<<20
    (DEST/"compress.py").write_bytes(blob)
    assert hashlib.sha256((SRC/"assets.pt").read_bytes()).hexdigest()==DIGEST
    raw = torch.load(SRC/"assets.pt",weights_only=True,map_location="cpu")
    if side is not None:
        raw[0]["side"] = tuple(t.cpu() for t in side)
    torch.save(raw,DEST/"assets.pt")
    asset = (DEST/"assets.pt").read_bytes()
    assert len(asset)<=100<<20
    return dict(code=hashlib.sha256(blob).hexdigest(),code_bytes=len(blob),
                assets=hashlib.sha256(asset).hexdigest(),asset_bytes=len(asset))


def transmit(obj):
    buf = io.BytesIO()
    torch.save(obj,buf)
    return torch.load(io.BytesIO(buf.getvalue()),weights_only=True),buf.tell()


def fit(model, pairs, docs):
    enc, dec = pairs
    assert not enc.enabled and not dec.enabled
    xsum = torch.zeros(2048, device="cuda")
    gram = torch.zeros(2048,2048,device="cuda")
    n = 0
    for i in range(FIT):
        for shard in docs:
            kv = prefill(model,shard[i])
            obj,_ = transmit(enc.compress(kv,[],{}))
            decoded = dec.decompress(obj)
            x = enc.collect(kv)-enc.collect(decoded)
            xsum += x.sum(0)
            gram.addmm_(x.T,x)
            n += len(x)
            del kv, decoded, x, obj
        if i%4==3:
            print("residual fit",i+1,flush=True)
    mu = xsum/n
    cov = gram/n - torch.outer(mu,mu)
    scale = cov.diagonal().view(16,128).mean(1).clamp_min(1e-9).sqrt().repeat_interleave(128)
    ev,u = torch.linalg.eigh(cov / scale[:,None] / scale[None,:])
    assert ev[-384]>0 and torch.isfinite(u).all()
    print("variance",float(ev[-384:].sum()/ev.sum()),flush=True)
    return mu,scale,u[:,-384:].half().contiguous()


def trial(model, tok, control, coarse, corrected, seq, i):
    req = request(tok,seq,i+56)
    raw = prefill(model,seq)
    lp = score(model,raw,req)
    expected = lp.argmax(-1)
    valid = (expected==req[-1])
    spans = valid.view(8,16).all(-1)
    compressed = corrected[0].compress(raw,[],{})
    row = dict(full=[int(valid.sum()),int(spans.sum())])
    for arm, obj, dec in (("control",control[0].compress(raw,[],{}),control[1]),
                          ("coarse",compressed[0],coarse[1]), ("corrected",compressed,corrected[1])):
        loaded,wire = transmit(obj)
        out = dec.decompress(loaded)
        assert len(out)==36
        if arm=="corrected" and i==FIT:
            comparison = corrected[0].decompress(obj)
            assert all(torch.equal(x,y) for pair,ref in zip(out,comparison) for x,y in zip(pair,ref))
            assert obj[1][0].numel()==(N-1)*96
            assert all(torch.equal(x[:,:,0],y[:,:,0]) for pair,ref in zip(out,raw) for x,y in zip(pair,ref))
            del comparison
        logits = score(model,out,req)
        agree = logits.argmax(-1)==expected
        kl = (lp.exp()*(lp-logits)).sum(-1).mean()
        assert kl.isfinite()
        row[arm] = dict(wire=wire,kl=float(kl),tokens=int((valid & agree).sum()),
                        spans=int((spans & agree.view(8,16).all(-1)).sum()))
        del out
    assert row["corrected"]["wire"]>row["coarse"]["wire"]
    return row


def aggregate(rows):
    total = dict(full=torch.tensor([r["full"] for r in rows]).sum(0).tolist())
    for a in ("control","coarse","corrected"):
        t = {k:sum(r[a][k] for r in rows) for k in ("wire","kl","tokens","spans")}
        t["kl"] /= len(rows)
        t["ratio"] = 147456*N*len(rows)/t["wire"]
        total[a] = t
    return total


@torch.no_grad()
def main():
    start = time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    DEST.mkdir()
    stage(None)
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL,revision=REV,local_files_only=True)
    docs = documents(tok)
    digest = hashlib.sha256(str(docs).encode()).hexdigest()
    print(digest,torch.cuda.get_device_name(),flush=True)
    model = harness.AutoModelForCausalLM.from_pretrained(harness.MODEL,revision=REV,local_files_only=True,
        dtype=torch.bfloat16,attn_implementation="sdpa",device_map="cuda").eval()
    versions = [p._version for p in model.parameters()]
    control = get_codecs(SRC,model,tok)
    coarse = get_codecs(DEST,model,tok)
    side = fit(model,coarse,docs)
    hashes = stage(side)
    print(hashes,flush=True)
    corrected = get_codecs(DEST,model,tok)
    report = {}
    for name,shard in zip(("text","symbols"),docs):
        rows = [trial(model,tok,control,coarse,corrected,shard[i],i) for i in range(FIT,FIT+HOLD)]
        report[name] = aggregate(rows)
        print(name,report[name],flush=True)
    harness.check_hooks(model)
    assert [p._version for p in model.parameters()]==versions
    passed = (all(r["corrected"]["kl"]<r["control"]["kl"] and r["corrected"]["ratio"]>200
                  for r in report.values()) and
              sum(r["corrected"]["spans"]-r["control"]["spans"] for r in report.values())>=0)
    meta = dict(hashes=hashes,corpus=digest,report=report,passed=passed,gpu=torch.cuda.get_device_name(),
                peak=torch.cuda.max_memory_allocated()/2**30,seconds=time.monotonic()-start)
    (OUT/"fit.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
    print("advance",passed,flush=True)


if __name__=="__main__":
    main()
