"""P02 gate diagnostic for v20 (loop_v20.sh V20_STAGE=gate): fit each KV head's V update on replay positions 0-2
mod 5, accept it only if it lowers the squared attention-output error on positions 3 mod 5, measure on 4 mod 5.
No wire, no generation, no question or answer is read. Run from the run root, as loop_v20.sh does."""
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
    kv = [(layer.keys, layer.values) for layer in cache.layers]
    errors = encoder.diagnose_gated(kv, dict(input_ids=ids))
    harness.check_hooks(model)
    return torch.tensor(errors, dtype=torch.float64)


ruler = harness.load_items([16384], 1, "kvh", 2)
items = {"lb": bench2.load_items(data / "bench2/bench2-dev.jsonl", "dev")[:2],
         "mrcr": bench2.load_items(data / "mrcr/mrcr-dev.jsonl")[:2],
         "r16": [x for x in ruler if x["task"] in ("niah_multikey_3", "vt")]}
names = ["noop", "continuous", "ungated", "gated", "hindsight"]
total = torch.zeros(7, dtype=torch.float64)
family_ok = True
for name, rows in items.items():
    if len(rows) != 2:
        raise SystemExit(f"incomplete gate probe {name}")
    e = sum(measure(item["context"]) for item in rows)
    if not e.isfinite().all() or e[0] <= 0:
        raise SystemExit(f"invalid errors {name}")
    print(name, "items", len(rows), "SSE", dict(zip(names, e[:5].tolist())),
          "reductions", dict(zip(names[1:], (1 - e[1:5] / e[0]).tolist())), f"accepted {int(e[5])}/{int(e[6])} heads")
    total += e
    family_ok &= bool(e[3] <= 1.02 * e[0])
red = 1 - total[1:5] / total[0]
print("pooled SSE", dict(zip(names, total[:5].tolist())), "reductions", dict(zip(names[1:], red.tolist())),
      f"accepted {int(total[5])}/{int(total[6])} heads")
print("hindsight bound reaches 5%", bool(red[3] >= .05))
print("gate passes", family_ok and bool(total[3] <= .95 * total[0]))
