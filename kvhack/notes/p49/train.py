"""Offline joint filter calibration. The Qwen model, codec and archives stay frozen."""
import hashlib
import io
import json
import math
import sys
import time
from pathlib import Path

import torch
from transformers import DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from notes.p29.screen import harness, REV
from notes.p49.filter import corrected
from tools.sens import wikitext_segments

OUT = Path("../out")
N = 4096
TRAIN, HOLD = 16, 4


def queries(tok, segment, sample):
    def literal(s):
        return tok(s, add_special_tokens=False).input_ids
    parts = [segment[N:N+49]]
    targets = [list(range(48))]
    for j in range(4):
        start = 96 + j * 960 + (71*sample + 157*j) % 800
        lead = literal('\nContinue this quoted passage verbatim: "') + segment[start:start+16] + literal('"\n')
        parts.append(lead + segment[start+16:start+28])
        targets.append(list(range(len(lead)-1, len(lead)+11)))
    group, positions, wanted, tokens = [], [], [], []
    for i, (part, ix) in enumerate(zip(parts, targets)):
        wanted.extend(len(tokens) + j for j in ix)
        tokens.extend(part)
        positions.extend(range(len(part)))
        group.extend([i]*len(part))
    gpu = lambda x: torch.tensor(x, device="cuda", dtype=torch.long)
    g = gpu(group)
    causal = (g[:, None] == g[None, :]).tril()
    assert torch.equal(causal.sum(-1), gpu(positions)+1) and len(wanted) == 96
    return gpu(tokens)[None], (gpu(positions)+N)[None], causal, gpu(wanted)


def predict(model, rows, request):
    ids, pos, causal, wanted = request
    cache = DynamicCache()
    for i, (key, value, _) in enumerate(rows):
        cache.update(key, value, i)
    q = ids.shape[1]
    heads = model.config.num_attention_heads
    hits = set()

    def prefix(attn, args, kw):
        layer = attn.layer_idx
        m = rows[layer][2]
        left = m.repeat_interleave(heads // m.shape[1], 1)
        valid = torch.cat((left[:, :, None].expand(1, heads, q, -1),
                           causal[None, None].expand(1, heads, -1, -1)), -1)
        attn_mask = torch.zeros(valid.shape, device="cuda", dtype=rows[layer][0].dtype)
        kw["attention_mask"] = attn_mask.masked_fill_(~valid, torch.finfo(attn_mask.dtype).min)
        hits.add(layer)
        return args, kw

    hooks = []
    try:
        for block in model.model.layers:
            hooks.append(block.self_attn.register_forward_pre_hook(prefix, with_kwargs=True))
        states = model.model(input_ids=ids, position_ids=pos, past_key_values=cache, use_cache=True).last_hidden_state
        assert len(hits) == len(rows)
        logits = model.lm_head(states[0].index_select(0, wanted)).float()
        return logits.log_softmax(-1)
    finally:
        for hook in hooks:
            hook.remove()


@torch.no_grad()
def capture(model, tok, codec, ids, sample):
    ctx = torch.tensor([ids[:N]], device="cuda")
    request = queries(tok, ids, sample)
    cache = DynamicCache()
    model(input_ids=ctx, past_key_values=cache, use_cache=True, logits_to_keep=1)
    kv = [(layer.keys, layer.values) for layer in cache.layers]
    m = torch.ones(1, 8, N, dtype=torch.bool, device="cuda")
    teacher = predict(model, [(k, v, m) for k, v in kv], request)
    obj = codec.compress(kv, [], dict(input_ids=ctx, context_length=N, query_window=1))
    del kv, cache
    raw = io.BytesIO()
    torch.save(obj, raw)
    stash = raw.getvalue()
    decoded = codec.decompress(torch.load(io.BytesIO(stash), weights_only=False))
    assert torch.isfinite(teacher).all() and len(decoded) == 36
    return decoded, request, teacher, stash


def loss(model, sample, w):
    rows, request, teacher, _ = sample
    restored = corrected(rows, w)
    assert all(t[2] is s[2] for t,s in zip(restored, rows))
    student = predict(model, restored, request)
    return (teacher.exp() * (teacher - student)).sum(-1).mean()


@torch.no_grad()
def evaluate(model, samples, w):
    return [float(loss(model, item, w)) for item in samples]


def parameters():
    shape = (36, 2, 8)
    ins = torch.randn(*shape, 128, 8, device="cuda") / math.sqrt(128)
    zeros = lambda *s: torch.zeros(*shape, *s, device="cuda")
    w = {"in":ins, "out":zeros(8,128), "gain":zeros(1,128), "bias":zeros(1,128)}
    return {k:v.requires_grad_() for k,v in w.items()}


def main():
    start = time.monotonic()
    torch.manual_seed(49)
    assert harness.PROTOCOL == "agnostic:mask=normal"
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL, revision=REV, local_files_only=True)
    segments = wikitext_segments(tok, TRAIN+HOLD, N+49)
    assert len({tuple(s) for s in segments}) == TRAIN + HOLD
    corpus = hashlib.sha256(str(segments).encode()).hexdigest()
    model = harness.AutoModelForCausalLM.from_pretrained(harness.MODEL, revision=REV, local_files_only=True,
                   device_map="cuda", dtype=torch.bfloat16, attn_implementation="sdpa").eval()
    model.requires_grad_(False)
    versions = [p._version for p in model.parameters()]
    codec = harness.load_solution("carrier/compress.py", model, tok)
    print("corpus", corpus, torch.__version__, torch.cuda.get_device_name(), flush=True)
    samples = []
    for i, s in enumerate(segments):
        samples.append(capture(model, tok, codec, s, i))
        harness.check_hooks(model)
        print("capture", i, len(samples[-1][-1]), round(time.monotonic()-start, 2), flush=True)
    train, held = samples[:TRAIN], samples[TRAIN:]
    w = parameters()
    opt = torch.optim.AdamW(list(w.values()), lr=.003, weight_decay=.01)
    before = evaluate(model, held, w)
    print("baseline", before, flush=True)
    for epoch in range(6):
        sums = []
        for j in torch.randperm(TRAIN).tolist():
            opt.zero_grad(set_to_none=True)
            l = loss(model, train[j], w)
            assert l.isfinite()
            l.backward()
            torch.nn.utils.clip_grad_norm_(list(w.values()), 1., error_if_nonfinite=True)
            opt.step()
            sums.append(l.detach().item())
            harness.check_hooks(model)
        print("epoch", epoch, sum(sums)/len(sums), time.monotonic()-start, flush=True)
    assert [p._version for p in model.parameters()] == versions and all(p.grad is None for p in model.parameters())
    params = {name:t.detach().half().cpu() for name,t in w.items()}
    assert all(torch.isfinite(t).all() for t in params.values())
    original = torch.load("carrier/assets.pt", map_location="cpu", weights_only=True)
    original["filter"] = params
    path = Path("healed/assets.pt")
    torch.save(original, path)
    assert path.stat().st_size <= 100 << 20
    dec = harness.load_solution("healed/compress.py", None, None)
    after = evaluate(model, held, dec.filter)
    for rows, _, _, raw in held:
        expected = corrected(rows, dec.filter)
        out = dec.decompress(torch.load(io.BytesIO(raw), weights_only=False))
        assert len(out) == len(expected)
        assert all(torch.equal(x,y) for a,b in zip(expected, out) for x,y in zip(a,b))
        assert all(torch.equal(a[2],b[2]) for a,b in zip(rows, out))
    result = dict(before=before, after=after, mean_before=sum(before)/HOLD, mean_after=sum(after)/HOLD,
                  improved=sum(a<b for a,b in zip(after,before)), passed=sum(after)<sum(before),
                  asset_bytes=path.stat().st_size, asset_sha=hashlib.sha256(path.read_bytes()).hexdigest(),
                  code_sha=hashlib.sha256(Path("healed/compress.py").read_bytes()).hexdigest(),
                  corpus=corpus, gpu=torch.cuda.get_device_name(), peak=torch.cuda.max_memory_allocated()/2**30,
                  seconds=time.monotonic()-start)
    print(result, flush=True)
    (OUT/"fit.json").write_text(json.dumps(result, allow_nan=False, indent=2))
    torch.save(params, OUT/"filter.pt")


if __name__ == "__main__":
    main()
