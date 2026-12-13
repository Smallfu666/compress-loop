"""Distill a nonlinear synthesis map from ordinary text. No evaluation prompts are loaded."""
import hashlib
import io
import json
import math
from pathlib import Path
import shutil
import sys
import time

import torch
from transformers import DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from solutions import v50
from notes.p29.screen import harness, REV
from tools.sens import wikitext_segments

N = 2048
SKIP = 64
STEPS = 320
HOLD = 12
BASE = "31cc37603e4ffc1ce95d5f5062ae3322e93614298309710ad6a2568f34a39b8d"
START_ASSET = Path.cwd().parents[1] / "p46-pilot/out/temporal/assets.pt"
DEST = Path("synthesis")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prompts(tok, s, sample):
    # Each quote refers only to a position in this calibration prefix.
    def lit(x):
        return tok(x, add_special_tokens=False).input_ids
    ids = s[N:N+49]
    target = list(range(48))
    length = [len(ids)]
    for j in range(4):
        start = 24 + j*496 + (131*sample + 19*j) % 432
        pre = lit('\nWhat immediately follows the text "') + s[start:start+16] + lit('"?\n')
        target.extend(range(len(ids)+len(pre)-1, len(ids)+len(pre)+11))
        ids.extend(pre + s[start+16:start+28])
        length.append(len(pre)+12)
    gpu = lambda a: torch.tensor(a, device="cuda")
    pos = torch.cat([torch.arange(t, device="cuda") for t in length])
    group = torch.repeat_interleave(torch.arange(5, device="cuda"), gpu(length), output_size=len(ids))
    causal = (group[:, None] == group[None, :]).tril()
    assert len(target) == 96 and torch.equal(causal.sum(1), pos+1)
    mask = torch.zeros(1, 1, len(ids), N+len(ids), dtype=torch.bfloat16, device="cuda")
    mask[0, 0, :, N:].masked_fill_(~causal, torch.finfo(mask.dtype).min)
    return gpu(ids)[None], pos[None]+N, mask, gpu(target)


def predict(model, pairs, request):
    ids, pos, mask, target = request
    past = DynamicCache()
    for i, (k, v) in enumerate(pairs):
        past.update(k, v, i)
    output = model.model(input_ids=ids, position_ids=pos, attention_mask=mask, past_key_values=past,
                         output_hidden_states=True, use_cache=True)
    selected = [output.hidden_states[i][0, target].float() for i in range(4, 37, 4)]
    logits = model.lm_head(output.last_hidden_state[0, target]).float()
    return logits.log_softmax(-1), torch.stack(selected)


@torch.no_grad()
def prepare(model, tok, codec, s, idx):
    request = prompts(tok, s, idx)
    ids = torch.tensor([s[:N]], device="cuda")
    cache = DynamicCache()
    model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    kv = [(layer.keys, layer.values) for layer in cache.layers]
    truth = predict(model, kv, request)
    packed = codec.compress(kv, [], dict(input_ids=ids, context_length=N, query_window=1))
    return packed, truth, request


def recover(center, weights, obj):
    wire, side, scale = obj
    q = v50.levels(v50.unpack(wire))
    coeff = (q * scale.float()).half()
    h = v50.features(q, weights)
    cos, sin = v50.rope_cos_sin(N, 128, wire.device)
    # One output per layer, keeping the same matmul boundaries as the deployed decoder.
    products = []
    for layer, w in enumerate(weights["out"].bfloat16().split(2048, 1)):
        part = slice(layer*2048, (layer+1)*2048)
        y = (coeff @ center[:, part]).float() + h @ w
        products.append(v50.restore(y, side, layer, cos, sin))
    return products


def objective(model, center, weights, sample):
    packed, (lp, hidden), request = sample
    reconstructed = recover(center, weights, packed)
    replay, student = predict(model, reconstructed, request)
    kl = (lp.exp() * (lp - replay)).sum(-1).mean()
    error = ((hidden - student).square().sum(-1) / hidden.square().sum(-1).clamp_min(1e-8)).mean()
    return kl, error


def params():
    g = torch.Generator(device="cuda").manual_seed(50)
    w = dict(bias=torch.zeros(192, device="cuda"),
             **{"in":torch.randn(v50.RANK, 192, generator=g, device="cuda") / math.sqrt(v50.RANK),
                "out":torch.zeros(192, 73728, device="cuda")})
    return {k:v.requires_grad_() for k,v in w.items()}


@torch.no_grad()
def evaluate(model, center, w, held):
    return torch.stack([torch.stack(objective(model, center, w, s)) for s in held])


def write_weights(center, weights):
    fixed = {k:v.detach().cpu().to(torch.bfloat16) for k,v in weights.items()}
    assert all(t.isfinite().all() for t in fixed.values())
    torch.save(dict(center=center, filter=fixed), DEST / "assets.pt")
    assert (DEST / "assets.pt").stat().st_size <= 100 << 20


def main():
    start = time.monotonic()
    torch.manual_seed(50)
    assert harness.PROTOCOL == "agnostic:mask=normal" and digest(START_ASSET) == BASE
    center = torch.load(START_ASSET, map_location="cpu", weights_only=True)["center"]
    DEST.mkdir()
    shutil.copyfile("solutions/v50.py", DEST/"compress.py")
    w = params()
    write_weights(center, w)
    codec = harness.load_solution(str(DEST/"compress.py"), None, None)
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL, revision=REV, local_files_only=True)
    data = wikitext_segments(tok, SKIP + STEPS + HOLD, N+49)[SKIP:]
    assert len({tuple(d) for d in data}) == len(data)
    corpus = hashlib.sha256(str(data).encode()).hexdigest()
    print("corpus", corpus, torch.__version__, torch.cuda.get_device_name(), flush=True)
    model = harness.AutoModelForCausalLM.from_pretrained(harness.MODEL, revision=REV, local_files_only=True,
               dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda").eval()
    model.requires_grad_(False)
    versions = [p._version for p in model.parameters()]
    held = [prepare(model, tok, codec, data[i], i) for i in range(STEPS, STEPS+HOLD)]
    before = evaluate(model, codec.center, w, held)
    print("before", before.mean(0).tolist(), time.monotonic()-start, flush=True)
    opt = torch.optim.AdamW(w.values(), lr=.0006, weight_decay=.01)
    for i in range(STEPS):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = .0006*(.55+.45*math.cos(math.pi*i/STEPS))
        sample = prepare(model, tok, codec, data[i], i)
        kl, hidden = objective(model, codec.center, w, sample)
        task = kl + 2*hidden
        assert torch.isfinite(task)
        task.backward()
        torch.nn.utils.clip_grad_norm_(list(w.values()), 1., error_if_nonfinite=True)
        opt.step()
        if i == 0 or (i+1) % 25 == 0:
            print("step", i+1, kl.detach().item(), hidden.detach().item(), time.monotonic()-start, flush=True)
        del sample, kl, hidden, task
    harness.check_hooks(model)
    assert [p._version for p in model.parameters()] == versions
    assert all(p.grad is None for p in model.parameters())
    write_weights(center, w)
    dec = harness.load_solution(str(DEST/"compress.py"), None, None)
    after = evaluate(model, dec.center, dec.filter, held)
    assert torch.isfinite(after).all() and torch.isfinite(before).all()
    for wire, _, _ in held:
        buf = io.BytesIO()
        torch.save(wire, buf)
        archive = torch.load(io.BytesIO(buf.getvalue()), weights_only=False)
        expected = recover(codec.center, dec.filter, wire)
        actual = dec.decompress(archive)
        assert len(expected) == len(actual) == 36
        assert all(torch.equal(x, y) for a,b in zip(expected, actual) for x,y in zip(a,b))
    result = dict(before=before.tolist(), after=after.tolist(), mean_before=before.mean(0).tolist(),
                  mean_after=after.mean(0).tolist(), improved=int((after[:, 0]<before[:, 0]).sum()),
                  passed=bool((after.mean(0)<before.mean(0)).all()), corpus=corpus,
                  assets=digest(DEST/"assets.pt"), asset_bytes=(DEST/"assets.pt").stat().st_size,
                  code=digest(DEST/"compress.py"), gpu=torch.cuda.get_device_name(),
                  peak=torch.cuda.max_memory_allocated()/2**30, seconds=time.monotonic()-start)
    Path("../out/fit.json").write_text(json.dumps(result, allow_nan=False, indent=2))
    print("result", result["mean_before"], result["mean_after"], result["passed"], flush=True)


if __name__ == "__main__":
    main()
