"""P04 allocation diagnostic for v20 (loop_v20.sh V20_STAGE=alloc). Per (layer, KV head), every option of a keep
factor and K and V step factors is decoded and scored on replay; one Lagrange multiplier fitted on positions 0-2 mod 5
spends at most the plain keep .08 estimated bits, positions 3 mod 5 accept the whole allocation, 4 mod 5 only score.
Allocated bits are estimates (no wire yet); each item's plain archive is also compressed for real as an anchor.
No generation, no question or answer is read."""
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


if encoder.swap or encoder.match:
    raise SystemExit("P04 packs plain keep .08")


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
    errors, probe_s = sync_time(lambda: encoder.diagnose_alloc(kv, info))
    encoder.seen.update(seen)
    obj, seconds = sync_time(lambda: encoder.compress(kv, None, info))
    buf = io.BytesIO()
    torch.save(obj, buf)
    harness.check_hooks(model)
    row = errors + [sum(2 * (k.numel() + v.numel()) for k, v in kv), buf.tell(), probe_s, seconds]
    print(f"  n={n} alloc {probe_s:.1f}s plain compress {seconds:.1f}s real plain bytes {buf.tell()} "
          f"estimated plain/allocated {row[3] / 8:.0f}/{row[4] / 8:.0f}")
    return torch.tensor(row, dtype=torch.float64)


ruler = harness.load_items([16384], 1, "kvh", 2)
items = {"lb": bench2.load_items(data / "bench2/bench2-dev.jsonl", "dev")[:2],
         "mrcr": bench2.load_items(data / "mrcr/mrcr-dev.jsonl")[:2],
         "r16": [x for x in ruler if x["task"] in ("niah_multikey_3", "vt")]}
names = ["plain", "ungated", "gated"]
total = torch.zeros(14, dtype=torch.float64)
family_ok, slowest = True, 0.0
for name, rows in items.items():
    if len(rows) != 2:
        raise SystemExit(f"incomplete alloc probe {name}")
    e = torch.stack([measure(item["context"]) for item in rows])
    slowest = max(slowest, e[:, 12].max().item())
    e = e.sum(0)
    if not e.isfinite().all() or e[0] <= 0:
        raise SystemExit(f"invalid errors {name}")
    print(name, "items", len(rows), "SSE", dict(zip(names, e[:3].tolist())),
          "reductions", dict(zip(names[1:], (1 - e[1:3] / e[0]).tolist())),
          f"accepted {int(e[5])}/2, heads moved {int(e[6])}/{int(e[7])}, body rows {int(e[8])} -> {int(e[9])},",
          f"estimated bytes {e[3] / 8:.0f} -> {e[4] / 8:.0f}, real plain bytes {int(e[11])} (estimate/real "
          f"{e[3] / 8 / e[11]:.3f}), real plain ratio {e[10] / e[11]:.2f}")
    total += e
    family_ok &= bool(e[2] <= 1.02 * e[0])
red = 1 - total[1:3] / total[0]
print("pooled SSE", dict(zip(names, total[:3].tolist())), "reductions", dict(zip(names[1:], red.tolist())),
      f"accepted {int(total[5])}/6, heads moved {int(total[6])}/{int(total[7])}, body rows {int(total[8])} -> "
      f"{int(total[9])}")
print(f"estimated bytes plain {total[3] / 8:.0f} allocated {total[4] / 8:.0f} (table included); real plain "
      f"{int(total[11])}, ratio {total[10] / total[11]:.2f}; slowest allocation {slowest:.1f}s")
print("alloc passes", family_ok and bool(total[2] <= .95 * total[0]))
