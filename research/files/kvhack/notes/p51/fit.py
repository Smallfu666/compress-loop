"""Fit conditional and marginal PCA on ordinary text, then test both real archives."""
import hashlib
import io
import json
from pathlib import Path
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from solutions import v51 as codec
from tools.fit_basis import MODEL, MREV, cache_kv
from tools.sens import wikitext_segments
from notes.p46.fit import matrix
from harness import load_solution

OUT = Path("../out")
ARMS = ("control", "conditional")
COUNT = 64
WIDTH = 4096
SKIP = 4


def bundle():
    return Path("solutions/v51.py").read_bytes() + b"\n\n" + Path("solutions/tcoder.py").read_bytes()


def int8(u):
    x = u.T.contiguous().view(u.shape[1], -1, 64)
    scale = (x.abs().amax(2, keepdim=True) / 127).clamp_min(1e-7).half()
    return (x/scale.float()).round().clamp_(-127, 127).to(torch.int8), scale


def prefill(model, seq):
    cache = DynamicCache()
    model(input_ids=torch.tensor([seq], device="cuda"), past_key_values=cache, use_cache=True, logits_to_keep=1)
    return cache_kv(cache)


def update(stats, kv, b, rot):
    z = []
    for j in range(2):
        x = codec.features(kv, b, j, rot, SKIP)
        if j not in stats:
            m = x.mean(0)
            s = (x-m).view(len(x), -1, 128).square().mean((0,2)).sqrt().clamp_min(1e-5)
            stats[j] = [m, s.repeat_interleave(128), torch.zeros_like(m)]
        m, s, sm = stats[j]
        z.append(x.sub_(m).div_(s))
        sm.add_(x.sum(0))
    for k, a, c in (("kk",0,0), ("kv",0,1), ("vv",1,1)):
        if k not in stats:
            d = z[a].shape[1]
            stats[k] = torch.zeros(d, d, device="cuda")
        stats[k].addmm_(z[a].T, z[c])


def eigen(cov, rank):
    ev, u = torch.linalg.eigh(cov)
    assert torch.isfinite(ev).all() and ev[-rank] > 0
    return ev[-rank:].flip(0), u[:, -rank:].flip(1).contiguous()


def fit(stats):
    n = COUNT * (WIDTH-SKIP)
    out = {}
    for j, letter in enumerate("kv"):
        m, s, sm = stats[j]
        sm.div_(n)
        out["m"+letter] = m + s * sm
        out["s"+letter] = s
    for k, a, c in (("kk",0,0), ("kv",0,1), ("vv",1,1)):
        stats[k].div_(n).sub_(torch.outer(stats[a][2], stats[c][2]))
    lam, uk = eigen(stats.pop("kk"), codec.RK)
    out["k"] = int8(uk)
    # A small ridge limits sensitivity to quantized key coefficients.
    cross = uk.T @ stats.pop("kv")
    pred = matrix(cross / (lam[:, None] + .20))
    b = codec.unpack_matrix(pred)
    cov = stats.pop("vv")
    control = dict(out, v=int8(eigen(cov, codec.RV)[1]))
    # Cov(V - K U B) with the packed B actually available to the decoder.
    cov.addmm_(b.T, cross, alpha=-1)
    cov.addmm_(cross.T, b, alpha=-1)
    cov.addmm_(b.T, lam[:, None] * b)
    conditional = dict(out, v=int8(eigen(cov, codec.RV)[1]), pred=pred)
    return control, conditional


def check(kv, enc, dec):
    archive = enc.compress(kv, None, None)
    buf = io.BytesIO()
    torch.save(archive, buf)
    loaded = torch.load(io.BytesIO(buf.getvalue()), weights_only=True)
    expected, step = enc.quantized(enc.analyze(kv), WIDTH)
    assert step == loaded[1] and torch.equal(dec.symbols(loaded).int(), expected)
    out = dec.decompress(loaded)
    assert len(out) == len(kv)
    errs = torch.zeros(2, device="cuda")
    sums = torch.zeros_like(errs)
    for layer, (pair, rec) in enumerate(zip(kv, out)):
        for j, (x, y) in enumerate(zip(pair, rec)):
            assert torch.equal(x[:,:,0], y[:,:,0]) and x.shape == y.shape and torch.isfinite(y).all()
            scale = enc.blocks[layer//18][1+3*j].view(18,8,128)[layer%18, :, None, :]
            errs[j] += ((x[:,:,SKIP:].float()-y[:,:,SKIP:].float())/scale).square().sum()
            sums[j] += (x[:,:,SKIP:].float()/scale).square().sum()
    return dict(wire=buf.tell(), step=step, error=(errs/sums).tolist())


@torch.no_grad()
def main():
    start = time.monotonic()
    torch.manual_seed(51)
    torch.set_float32_matmul_precision("highest")
    tok = AutoTokenizer.from_pretrained(MODEL, revision=MREV, local_files_only=True)
    data = wikitext_segments(tok, COUNT+4, WIDTH)
    corpus = hashlib.sha256(str(data).encode()).hexdigest()
    print("calibration", corpus, torch.cuda.get_device_name(), flush=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=MREV, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda").eval()
    rot = codec.rope_cos_sin(WIDTH, 128, "cuda")
    stats = [{}, {}]
    for i, seq in enumerate(data[:COUNT]):
        kv = prefill(model, seq)
        for b in range(2):
            update(stats[b], kv, b, rot)
        del kv
        if i % 8 == 7:
            print("cov", i+1, time.monotonic()-start, flush=True)
    blocks = []
    for b in range(2):
        blocks.append(fit(stats[b]))
        print("basis", b, time.monotonic()-start, flush=True)
    hashes, runners = {}, {}
    for i, arm in enumerate(ARMS):
        dest = Path("p51_"+arm)
        dest.mkdir()
        blob = bundle()
        assert len(blob) <= 1<<20
        path = dest/"compress.py"
        path.write_bytes(blob)
        asset = dest/"assets.pt"
        torch.save([block[i] for block in blocks], asset)
        raw = asset.read_bytes()
        assert len(raw) <= 100<<20
        hashes[arm] = dict(code=hashlib.sha256(blob).hexdigest(), code_bytes=len(blob),
                           assets=hashlib.sha256(raw).hexdigest(), asset_bytes=len(raw))
        runners[arm] = load_solution(str(path), model, tok), load_solution(str(path), None, None)
        print(arm, hashes[arm], flush=True)
    rows = []
    for seq in data[COUNT:]:
        kv = prefill(model, seq)
        rows.append({arm: check(kv, *runners[arm]) for arm in ARMS})
        del kv
        print("hold", rows[-1], flush=True)
    report = {}
    for a in ARMS:
        wire = sum(r[a]["wire"] for r in rows)
        report[a] = dict(error=[sum(r[a]["error"][j] for r in rows)/len(rows) for j in (0,1)],
                         wire=wire, ratio=147456*WIDTH*len(rows)/wire)
    passed = report["conditional"]["error"][1] < report["control"]["error"][1]
    meta = dict(passed=passed, report=report, held=rows, hashes=hashes, corpus=corpus,
                gpu=torch.cuda.get_device_name(), peak=torch.cuda.max_memory_allocated()/2**30,
                seconds=time.monotonic()-start)
    (OUT/"fit.json").write_text(json.dumps(meta, allow_nan=False, indent=2))
    print(report, passed, flush=True)


if __name__ == "__main__":
    main()
