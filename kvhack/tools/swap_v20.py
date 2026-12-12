"""P03 swap diagnostic for v20 (loop_v20.sh V20_STAGE=swap). Per (layer, KV head), boundary trades are fitted on
replay positions 0-2 mod 5, kept only if positions 3 mod 5 agree, and scored on 4 mod 5. Each item is also compressed
for real with and without trades, so the sizes are torch.save bytes. No generation, no question or answer is read."""
import io
import time
import sys
from pathlib import Path

import torch
sys.path.insert(0, "kvhack")
import harness
from tools import bench2

root = Path(sys.argv[1])
data = root / "kvhack/data"
revision = "b968826d9c46dd6066d109eabc6255188de91218"
tok = harness.AutoTokenizer.from_pretrained(harness.MODEL, revision=revision, local_files_only=True)
model = harness.AutoModelForCausalLM.from_pretrained(harness.MODEL, revision=revision, local_files_only=True,
    dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()
encoder = harness.load_solution(str(root / "probe/compress.py"), model, tok)


decoder = type(encoder)(None, None)
if not encoder.swap:
    raise SystemExit("packed codec has no KVH_SWAP")


def sync_time(fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, time.perf_counter() - start


@torch.no_grad()
def measure(context):
    sep = "\u2063KVHSPLIT\u2063"
    prompt = tok.apply_chat_template([dict(role="user", content=context + sep)], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False)
    ids = tok(prompt.split(sep)[0], return_tensors="pt", add_special_tokens=False).input_ids.cuda()
    cache = harness.DynamicCache()
    hooks = []
    try:
        for li, layer in enumerate(model.model.layers):
            hooks.append(layer.self_attn.register_forward_pre_hook(
                lambda m, a, kw, li=li: encoder.observe_prefill(li, kw["hidden_states"], None, None, None),
                with_kwargs=True))
        model.model(input_ids=ids, past_key_values=cache, use_cache=True)
    finally:
        for hook in hooks:
            hook.remove()
    seen = dict(encoder.seen)
    kv = [(layer.keys, layer.values) for layer in cache.layers]
    n = ids.shape[1]
    info = dict(input_ids=ids, context_length=n, query_window=1)
    errors, probe_s = sync_time(lambda: encoder.diagnose_swap(kv, info))
    row = errors + [sum(2 * (k.numel() + v.numel()) for k, v in kv)]
    counts, swap = [], encoder.swap
    for trades in (0, swap):
        encoder.seen.update(seen)
        encoder.swap = trades
        try:
            obj, seconds = sync_time(lambda: encoder.compress(kv, None, info))
        finally:
            encoder.swap = swap
        buf = io.BytesIO()
        torch.save(obj, buf)
        layers = decoder.decompress(torch.load(io.BytesIO(buf.getvalue()), weights_only=True))
        counts.append(torch.stack([m[0].sum(-1) for _, _, m in layers]))
        row += [buf.tell(), seconds]
    if not torch.equal(*counts):
        raise SystemExit("trades changed a head's row count")
    harness.check_hooks(model)
    print(f"  n={n} probe {probe_s:.1f}s bytes plain/traded {row[10]}/{row[12]} compress {row[11]:.1f}/{row[13]:.1f}s")
    return torch.tensor(row, dtype=torch.float64)


ruler = harness.load_items([16384], 1, "kvh", 2)
items = {"lb": bench2.load_items(data / "bench2/bench2-dev.jsonl", "dev")[:2],
         "mrcr": bench2.load_items(data / "mrcr/mrcr-dev.jsonl")[:2],
         "r16": [x for x in ruler if x["task"] in ("niah_multikey_3", "vt")]}
names = ["keep", "ungated", "gated", "ref20"]
total = torch.zeros(14, dtype=torch.float64)
family_ok, slowest = True, 0.0
for name, rows in items.items():
    if len(rows) != 2:
        raise SystemExit(f"incomplete swap probe {name}")
    e = torch.stack([measure(item["context"]) for item in rows])
    slowest = max(slowest, e[:, 13].max().item())
    e = e.sum(0)
    if not e.isfinite().all() or e[0] <= 0:
        raise SystemExit(f"invalid errors {name}")
    print(name, "items", len(rows), "SSE", dict(zip(names, e[:4].tolist())),
          "reductions", dict(zip(names[1:], (1 - e[1:4] / e[0]).tolist())),
          f"trades {int(e[4])} over {int(e[8])} kept rows, heads accepted {int(e[5])}/{int(e[6])} proposed of {int(e[7])}",
          f"ratio plain {e[9] / e[10]:.2f} traded {e[9] / e[12]:.2f}")
    total += e
    family_ok &= bool(e[2] <= 1.02 * e[0])
red = 1 - total[1:4] / total[0]
print("pooled SSE", dict(zip(names, total[:4].tolist())), "reductions", dict(zip(names[1:], red.tolist())),
      f"trades {int(total[4])}/{int(total[8])} rows ({total[4] / total[8]:.4%}), heads {int(total[5])}/{int(total[6])}"
      f"/{int(total[7])}")
print(f"pooled ratio plain {total[9] / total[10]:.2f} traded {total[9] / total[12]:.2f}, bytes {int(total[10])} -> "
      f"{int(total[12])}, slowest traded compress {slowest:.1f}s")
print("swap passes", family_ok and bool(total[2] <= .95 * total[0]))
