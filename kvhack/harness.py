"""Local stand-in for the contest judge: prefill -> compress -> torch.save -> torch.load -> decompress -> greedy decode.

The judge runs compress() for every item in one process and decompress() in another. Here one process does both,
but compress and decompress use two separate KVCompressor instances built with the same seed, and only the saved
bytes cross from one to the other.
"""
import argparse
import hashlib
import importlib.util
import io
import json
import os
import random
import time

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import AttentionMaskInterface, sdpa_mask
from transformers.modeling_utils import AttentionInterface
from tools.compare import baseline_reference, load_rows, match_identities

MODEL = "Qwen/Qwen3-8B"
DATA = os.environ.get("KVH_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
TASKS = ["niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1", "niah_multikey_2", "niah_multikey_3",
         "niah_multivalue", "niah_multiquery", "vt", "cwe", "fwe", "qa_1", "qa_2"]

# Shared between the attention function and the run loop.
MODE = os.environ.get("KVH_AGNOSTIC", "1")
if MODE not in ("0", "1"):
    raise ValueError("KVH_AGNOSTIC must be 0 or 1")
AGNOSTIC = MODE == "1"
PROTOCOL = "agnostic" if AGNOSTIC else "question-aware-legacy"
# Debug mask variants must never compare equal to normal evaluation.
PROTOCOL += ":mask=" + os.environ.get("KVH_MASKMODE", "normal")
ST = {"mode": "prefill", "W": 64, "queries": {}, "masks": {}, "observe": None, "hidden": {}}


def kvh_attention(module, query, key, value, attention_mask, **kw):
    li = module.layer_idx
    if ST["mode"] == "prefill":
        W = ST["W"]
        ST["queries"][li] = (query if W <= 0 else query[:, :, -W:, :]).clone()
        if ST["observe"] is not None:
            ST["observe"](li, ST["hidden"].pop(li), query.clone(), key.clone(), value.clone())
        return sdpa_attention_forward(module, query, key, value, attention_mask, **kw)
    # Decode: one new token attends to the kept positions of this layer (per-head mask) and to all new tokens.
    hq, hk = query.shape[1], key.shape[1]
    m = ST["masks"].get(li)
    if m is not None and os.environ.get("KVH_MASKMODE") == "ignore":
        m = None
    elif m is not None and os.environ.get("KVH_MASKMODE") == "invert":
        m = ~m
    am = None
    if m is not None:
        extra = key.shape[2] - m.shape[-1]
        full = torch.cat([m, m.new_ones(1, hk, extra)], -1)
        if os.environ.get("KVH_MASKMODE") == "tile":
            am = full.repeat(1, hq // hk, 1)[:, :, None, :]
        else:
            am = full[:, :, None, None, :].expand(1, hk, hq // hk, 1, full.shape[-1]).reshape(1, hq, 1, full.shape[-1])
    if os.environ.get("KVH_SDPA") == "math":
        # Decode attention on the math backend, to measure how much greedy outputs depend on kernels (prefill unchanged).
        from torch.nn.attention import SDPBackend, sdpa_kernel
        with sdpa_kernel(SDPBackend.MATH):
            out = F.scaled_dot_product_attention(query, key, value, attn_mask=am, scale=module.scaling, enable_gqa=True)
    else:
        out = F.scaled_dot_product_attention(query, key, value, attn_mask=am, scale=module.scaling, enable_gqa=True)
    return out.transpose(1, 2).contiguous(), None


# cuDNN attention builds a new plan (nvrtc compile) for every new key length; decode changes it every step.
torch.backends.cuda.enable_cudnn_sdp(False)
AttentionInterface.register("kvh", kvh_attention)
AttentionMaskInterface.register("kvh", sdpa_mask)


def load_items(lengths, per_task, seed, skip):
    items = []
    for L in lengths:
        if L == "lb":
            rows = [json.loads(l) for l in open(f"{DATA}/lb/items.jsonl")]
            tasks = sorted({r["task"] for r in rows})
        else:
            rows = pq.read_table(f"{DATA}/{L}/test-00000-of-00001.parquet").to_pylist()
            tasks = TASKS
        for t in tasks:
            sel = [r for r in rows if r["task"] == t]
            random.Random(f"{seed}-{L}-{t}").shuffle(sel)
            for i, r in enumerate(sel[skip:skip + per_task]):
                items.append(dict(r, id=f"{L}-{t}-{skip + i}", length=L))
    return items


def item_identity(item):
    # IDs alone are not enough: a changed seed/data snapshot can reuse the same ID.
    payload = [item[k] for k in ("context", "question", "answer_prefix", "answer", "task", "max_new_tokens")]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def score(pred, refs, task):
    p = pred.lower()
    if task.startswith("qa") or task.startswith("lb_"):
        return max(float(r.lower() in p) for r in refs)
    return sum(r.lower() in p for r in refs) / len(refs)


def load_solution(path, model, tok):
    spec = importlib.util.spec_from_file_location("compress_" + str(abs(hash(path))), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    torch.manual_seed(0)
    return mod.KVCompressor(model, tok)


def check_hooks(model):
    for m in model.modules():
        for name in ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks"):
            if getattr(m, name):
                raise RuntimeError(f"hook left on {type(m).__name__}.{name}")


@torch.no_grad()
def run_item(model, tok, comp_c, comp_d, item):
    if AGNOSTIC:
        # kvpress-style: only the chat prefix + context is prefilled and compressed; the question, the rest of the
        # template and the answer prefix are fed through the compressed cache before generation.
        sep = "\u2063KVHSPLIT\u2063"
        msgs = [{"role": "user", "content": item["context"] + sep + item["question"]}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        pre, post = prompt.split(sep)
        ctx = tok(pre, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
        tail = tok(post + item["answer_prefix"], return_tensors="pt", add_special_tokens=False).input_ids.cuda()
    else:
        msgs = [{"role": "user", "content": item["context"] + item["question"]}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        prompt += item["answer_prefix"]
        ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
        ctx, tail = ids[:, :-1], ids[:, -1:]
    n = ctx.shape[1]
    torch.cuda.synchronize(); t0 = time.time()

    ST.update(mode="prefill", W=getattr(comp_c, "query_window", 64), queries={}, masks={})
    hooks = []
    if hasattr(comp_c, "observe_prefill"):
        ST["observe"] = comp_c.observe_prefill
        for i, layer in enumerate(model.model.layers):
            hooks.append(layer.self_attn.register_forward_pre_hook(
                lambda mod, a, k, i=i: ST["hidden"].__setitem__(i, k["hidden_states"].clone()), with_kwargs=True))
    cache = DynamicCache()
    model(input_ids=ctx, past_key_values=cache, use_cache=True, logits_to_keep=1)
    for h in hooks:
        h.remove()
    ST["observe"] = None
    kv = [(layer.keys, layer.values) for layer in cache.layers]
    queries = [ST["queries"][i] for i in range(len(kv))]
    orig = sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in kv)
    torch.cuda.synchronize(); t1 = time.time()
    obj = comp_c.compress(kv, queries, {"input_ids": ctx, "context_length": n, "query_window": ST["W"]})
    buf = io.BytesIO()
    torch.save(obj, buf)
    nbytes = buf.tell()
    del obj, kv, queries, cache
    check_hooks(model)
    torch.cuda.synchronize(); t2 = time.time()

    out = comp_d.decompress(torch.load(io.BytesIO(buf.getvalue()), weights_only=False))
    torch.cuda.synchronize(); t3 = time.time()
    assert len(out) == len(model.model.layers), len(out)
    cache = DynamicCache()
    masks, kept = {}, 0
    for i, e in enumerate(out):
        k, v = e[0].to(torch.bfloat16), e[1].to(torch.bfloat16)
        assert k.shape == v.shape and k.shape[0] == 1 and k.shape[1] == 8 and k.shape[3] == 128, k.shape
        assert 1 <= k.shape[2] <= n, (k.shape, n)
        assert torch.isfinite(k).all() and torch.isfinite(v).all(), "non-finite KV"
        if len(e) == 3 and e[2] is not None:
            m = e[2]
            assert m.dtype == torch.bool and m.shape == (1, 8, k.shape[2]), (m.dtype, m.shape)
            masks[i] = m
            kept += int(m.sum())
        else:
            kept += 8 * k.shape[2]
        cache.update(k.contiguous(), v.contiguous(), i)
    ST.update(mode="decode", masks=masks)
    eos = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}
    # Feed every tail token but the last one; the last one starts generation.
    pos = n
    for j in range(tail.shape[1] - 1):
        model(input_ids=tail[:, j:j + 1], position_ids=torch.tensor([[pos]], device="cuda"),
              past_key_values=cache, use_cache=True)
        pos += 1
    nxt, gen = tail[:, -1:], []
    for _ in range(item["max_new_tokens"]):
        logits = model(input_ids=nxt, position_ids=torch.tensor([[pos]], device="cuda"),
                       past_key_values=cache, use_cache=True).logits[:, -1]
        t = int(logits.argmax(-1))
        if t in eos:
            break
        gen.append(t)
        nxt = torch.tensor([[t]], device="cuda")
        pos += 1
    torch.cuda.synchronize(); t4 = time.time()
    pred = tok.decode(gen, skip_special_tokens=True)
    return dict(id=item["id"], task=item["task"], length=item["length"], n=n, orig=orig, nbytes=nbytes,
                kept_frac=kept / (8 * n * len(out)), pred=pred, answer=list(item["answer"]),
                score=score(pred, item["answer"], item["task"]),
                t_prefill=t1 - t0, t_compress=t2 - t1, t_decompress=t3 - t2, t_decode=t4 - t3, t_total=t4 - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("solution")
    ap.add_argument("--lengths", default="4096,8192,16384")
    ap.add_argument("--per-task", type=int, default=2)
    ap.add_argument("--skip", type=int, default=0, help="offset into each shuffled task list (dev 0.., test 100..)")
    ap.add_argument("--seed", default="kvh")
    ap.add_argument("--tasks", default="")
    ap.add_argument("--revision", default="main", help="Hugging Face model/tokenizer revision; pin a commit for comparable runs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--baseline", default="", help="jsonl of the uncompressed run on the same items")
    a = ap.parse_args()

    if a.per_task <= 0 or a.skip < 0:
        ap.error("--per-task must be positive and --skip nonnegative")
    items = load_items([x if x == "lb" else int(x) for x in a.lengths.split(",")], a.per_task, a.seed, a.skip)
    if a.tasks:
        requested = set(a.tasks.split(","))
        missing = requested - {it["task"] for it in items}
        if missing:
            ap.error(f"no items for requested tasks: {sorted(missing)}")
        items = [it for it in items if it["task"] in requested]
    if not items:
        ap.error("no items selected")
    identities = [dict(id=it["id"], item_hash=item_identity(it)) for it in items]
    baseline_rows = []
    if a.baseline:
        baseline_rows = load_rows(a.baseline)
        # Item ids and hashes are knowable now; a bad baseline must not cost a model load.
        match_identities(baseline_rows, identities)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=a.revision)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=a.revision, dtype=torch.bfloat16, device_map="cuda",
                                                 attn_implementation="kvh").eval()
    revision = getattr(model.config, "_commit_hash", None) or a.revision
    protocol = f"{PROTOCOL}:model={MODEL}@{revision}"
    for identity in identities:
        identity["protocol"] = protocol
    comp_c = load_solution(a.solution, model, tok)
    comp_d = load_solution(a.solution, model, tok)
    check_hooks(model)
    base, coverage = {}, ""
    if a.baseline:
        base, coverage = baseline_reference(baseline_rows, identities)
    torch.cuda.reset_peak_memory_stats()
    rows = []
    with open(a.out, "w") as f:
        for it, identity in zip(items, identities):
            r = run_item(model, tok, comp_c, comp_d, it)
            r.update(identity)
            r["peak_gb"] = torch.cuda.max_memory_allocated() / 2**30
            rows.append(r)
            f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
            print(f"{r['id']:32s} n={r['n']:6d} ratio={r['orig']/r['nbytes']:7.2f} score={r['score']:.2f} "
                  f"base={base.get(r['id'], float('nan')):.2f} t={r['t_total']:.1f}s pred={r['pred'][:60]!r}", flush=True)
    ratio = sum(r["orig"] for r in rows) / sum(r["nbytes"] for r in rows)
    s = sum(r["score"] for r in rows)
    summ = dict(solution=a.solution, protocol=protocol, model_revision=revision, gpu=torch.cuda.get_device_name(),
                torch_version=torch.__version__, items=len(rows), ratio=ratio, score_sum=s,
                kept_frac=sum(r["kept_frac"] for r in rows) / len(rows),
                max_t=max(r["t_total"] for r in rows), peak_gb=max(r["peak_gb"] for r in rows))
    if base:
        summ["coverage"] = coverage
        b = sum(base[r["id"]] for r in rows)
        summ["performance"] = 100 * s / b
        for key in ("task", "length"):
            groups = {}
            for r in rows:
                g = groups.setdefault(r[key], [0.0, 0.0])
                g[0] += r["score"]; g[1] += base[r["id"]]
            summ["by_" + key] = {k: round(100 * x / y, 1) if y else None for k, (x, y) in groups.items()}
    print("SUMMARY " + json.dumps(summ, ensure_ascii=False))


if __name__ == "__main__":
    main()
