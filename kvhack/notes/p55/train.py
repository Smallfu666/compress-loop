"""Fit a downstream sensitivity metric in the original coordinate system, offline only."""
import hashlib
import io
import json
from pathlib import Path
import random
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from notes.p51.fit import bundle, fit, prefill, update, COUNT, WIDTH
from notes.p54.probe import ASSET, CODE, DIR, N, OUT, REV, harness, request, score
from solutions import v51
from tools.sens import wikitext_segments

CAL = 16
HELD = 5
DEST = Path("sensitive")


def windows(tok):
    # Non-overlapping text with the original basis fit and both #174 halves.
    parts = wikitext_segments(tok, 234+CAL+HELD, N)[234:]
    ledgers = []
    rng = random.Random(55)
    for doc in parts:
        stream = doc[:5].copy()
        while len(stream) < N:
            serial = rng.getrandbits(96).to_bytes(12,"big").hex()
            label = "".join(rng.choice("abcdefghijklmnopqrstuvwyz") for _ in range(8))
            s = f"\nRecord {label}: code {serial}, reference {rng.randrange(10**10, 10**11)}."
            stream.extend(tok(s, add_special_tokens=False).input_ids)
        ledgers.append(stream[:N])
    assert len({tuple(s) for s in parts+ledgers}) == 2*(CAL+HELD)
    return parts, ledgers


def get_codecs(folder, model, tok):
    path = str(folder/"compress.py")
    return harness.load_solution(path,model,tok), harness.load_solution(path,None,None)


@torch.no_grad()
def roundtrip(runners, raw, seq):
    enc, dec = runners
    obj = enc.compress(raw, [], dict(input_ids=torch.tensor([seq],device="cuda")))
    buf = io.BytesIO()
    torch.save(obj,buf)
    result = dec.decompress(torch.load(io.BytesIO(buf.getvalue()), weights_only=True))
    assert len(result)==36
    return result, buf.tell()


def sensitivity(model, runners, seq, req, rot):
    with torch.no_grad():
        raw = prefill(model,seq)
        lp = score(model,raw,req)
        decoded, _ = roundtrip(runners,raw,seq)
        del raw
    for pair in decoded:
        for t in pair:
            t.requires_grad_(True)
    distorted = score(model,decoded,req)
    loss = (lp.exp()*(lp-distorted)).sum(-1).mean()
    assert loss.isfinite()
    loss.backward()
    # Gradients at post-RoPE positions become pre-RoPE covectors by the inverse rotation.
    metrics = torch.empty(36,2,8,128,device="cuda")
    for l,pair in enumerate(decoded):
        for j,t in enumerate(pair):
            grad = t.grad[0,:,1:].transpose(0,1).float()
            if not j:
                grad = v51.rope(grad,rot[0][1:],rot[1][1:],inverse=True)
            energy = grad.square().sum(0)
            if not j:
                energy = ((energy[:,:64]+energy[:,64:])*.5).repeat(1,2)
            std = runners[0].blocks[l//18][1+j*3].view(18,8,128)[l%18]
            metrics[l,j] = energy*std.square()
    avg = metrics.mean((0,2,3),keepdim=True)
    assert torch.isfinite(metrics).all() and (avg>0).all()
    return metrics / avg, float(loss.detach())


def apply_metric(stat, w):
    # Equivalent to refitting from w * z, with z = (x - mean) / scale.
    gains = [w[:,j].reshape(-1) for j in range(2)]
    for j,right in enumerate(gains):
        stat[j][1].div_(right)
        stat[j][2].mul_(right)
    for key,i,j in (("kk",0,0),("kv",0,1),("vv",1,1)):
        stat[key].mul_(gains[i][:,None]).mul_(gains[j][None,:])


@torch.no_grad()
def build(model, tok, gains):
    stats = [{},{}]
    rot = v51.rope_cos_sin(WIDTH,128,"cuda")
    data = wikitext_segments(tok,COUNT,WIDTH)
    for i,s in enumerate(data):
        kv = prefill(model,s)
        for b in range(2):
            update(stats[b],kv,b,rot)
        del kv
        if i%16==15:
            print("cov", i+1, flush=True)
    blocks = []
    for b in range(2):
        apply_metric(stats[b],gains[18*b:18*b+18])
        blocks.append(fit(stats[b])[1])
        print("basis",b,flush=True)
    DEST.mkdir()
    blob = bundle()
    assert len(blob)<=1<<20 and hashlib.sha256(blob).hexdigest()==CODE
    (DEST/"compress.py").write_bytes(blob)
    torch.save(blocks, DEST/"assets.pt")
    asset = (DEST/"assets.pt").read_bytes()
    assert len(asset)<=100<<20
    return dict(code=CODE,code_bytes=len(blob),assets=hashlib.sha256(asset).hexdigest(),asset_bytes=len(asset))


@torch.no_grad()
def compare(model, tok, pairs, data):
    result = {}
    for name, shard in zip(("text","symbols"),data):
        totals = {a:dict(tokens=0,spans=0,kl=0.,wire=0) for a in pairs}
        full = [0,0]
        for i in range(CAL,CAL+HELD):
            seq = shard[i]
            req = request(tok,seq,i+55)
            raw = prefill(model,seq)
            prior = score(model,raw,req)
            gold = prior.argmax(-1)==req[-1]
            spans = gold.view(8,16).all(-1)
            full[0] += int(gold.sum())
            full[1] += int(spans.sum())
            for a,runners in pairs.items():
                decoded, nbytes = roundtrip(runners,raw,seq)
                lp = score(model,decoded,req)
                same = lp.argmax(-1) == prior.argmax(-1)
                kl = (prior.exp()*(prior-lp)).sum(-1).mean()
                assert kl.isfinite()
                totals[a]["tokens"] += int((same & gold).sum())
                totals[a]["spans"] += int((same.view(8,16).all(-1) & spans).sum())
                totals[a]["kl"] += float(kl)/HELD
                totals[a]["wire"] += nbytes
                del decoded
            del raw
        for m in totals.values():
            m["ratio"] = HELD*N*147456/m["wire"]
        result[name] = dict(full=full, **totals)
        print(name, result[name], flush=True)
    return result


def main():
    start = time.monotonic()
    assert harness.PROTOCOL == "agnostic:mask=normal"
    for file,expected in (("compress.py",CODE),("assets.pt",ASSET)):
        assert hashlib.sha256((DIR/file).read_bytes()).hexdigest()==expected
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL, revision=REV, local_files_only=True)
    data = windows(tok)
    digest = hashlib.sha256(str(data).encode()).hexdigest()
    print("corpus", digest, torch.cuda.get_device_name(), flush=True)
    model = harness.AutoModelForCausalLM.from_pretrained(harness.MODEL, revision=REV, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda").eval()
    model.requires_grad_(False)
    versions = [p._version for p in model.parameters()]
    control = get_codecs(DIR,model,tok)
    rot = v51.rope_cos_sin(N,128,"cuda")
    total = torch.zeros(36,2,8,128,device="cuda")
    for i in range(CAL):
        for docs in data:
            weights,kl = sensitivity(model,control,docs[i],request(tok,docs[i],i+55),rot)
            total += weights
        if i%4==3:
            print("gradients", 2*(i+1), kl, time.monotonic()-start, flush=True)
    assert all(p.grad is None for p in model.parameters())
    w = (total/(2*CAL)).clamp_min(1e-8).pow(.20)
    w = (w/w.mean((0,2,3),keepdim=True)).clamp(.50,2.80)
    assert torch.isfinite(w).all()
    print("mean by depth", w.mean((1,2,3)).tolist(),flush=True)
    hashes = build(model,tok,w)
    print("packed",hashes,time.monotonic()-start,flush=True)
    candidate = get_codecs(DEST,model,tok)
    report = compare(model,tok,{"control":control,"sensitive":candidate},data)
    assert [p._version for p in model.parameters()] == versions
    harness.check_hooks(model)
    passed = all(v["sensitive"]["kl"]<v["control"]["kl"] and v["sensitive"]["ratio"]>200 for v in report.values())
    meta = dict(hashes=hashes, corpus=digest, report=report, passed=passed, gpu=torch.cuda.get_device_name(),
                peak=torch.cuda.max_memory_allocated()/2**30, seconds=time.monotonic()-start)
    (OUT/"fit.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
    print("advance", passed,flush=True)


if __name__=="__main__":
    main()
