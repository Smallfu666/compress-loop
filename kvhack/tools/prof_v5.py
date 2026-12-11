"""Time the parts of v5 compress() on one long RULER item: plain reconstruction forward vs. with scoring."""
import os
import sys
import time

import torch

sys.path.insert(0, ".")
os.environ.setdefault("KVH_AGNOSTIC", "1")
import harness  # noqa: E402

from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(harness.MODEL)
model = AutoModelForCausalLM.from_pretrained(harness.MODEL, dtype=torch.bfloat16, device_map="cuda",
                                             attn_implementation="kvh").eval()
import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location("sol", "solutions/v5.py")
sol = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sol)
comp = sol.KVCompressor(model, tok)
n = int(sys.argv[1]) if len(sys.argv) > 1 else 16000
ids = torch.randint(1000, 100000, (1, n), device="cuda")
ids[0, :3] = torch.tensor(tok("<|im_start|>user\n", add_special_tokens=False).input_ids, device="cuda")
with torch.no_grad():
    out = model.model(input_ids=ids, use_cache=True)
    kv = [(out.past_key_values.layers[i].keys, out.past_key_values.layers[i].values) for i in range(36)]
del out


def t(f, label):
    torch.cuda.synchronize()
    t0 = time.time()
    r = f()
    torch.cuda.synchronize()
    print(f"{label:30s} {time.time() - t0:6.2f}s  peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
    return r


info = dict(input_ids=ids, context_length=n, query_window=1)
t(lambda: comp.recon_scores(kv, info), "recon+score (warm-up)")
t(lambda: comp.recon_scores(kv, info), "recon+score")
orig = torch.ops.aten._scaled_dot_product_flash_attention
sol.QSUB = 10**9
t(lambda: comp.recon_scores(kv, info), "recon+score one block")
sol.QSUB = 1024
real = sol.row_lse
sol.row_lse = lambda q, k, c, s: torch.zeros(q.shape[:3], device=q.device)
t(lambda: comp.recon_scores(kv, info), "recon+score no lse")
sol.row_lse = real
old = torch.Tensor.repeat_interleave
hooks_off = sol.KVCompressor.recon_scores


def plain():
    dev = ids.device
    from transformers import DynamicCache
    for a in range(0, n, sol.CHUNK):
        x = torch.cat([comp.repeat_prompt(dev), ids[:, a:a + sol.CHUNK]], 1)
        cache = DynamicCache()
        for i, (k, v) in enumerate(kv):
            cache.update(k, v, i)
        model.model(input_ids=x, position_ids=torch.arange(n, n + x.shape[1], device=dev)[None], past_key_values=cache, use_cache=True)


t(plain, "recon forward only")
t(lambda: comp.compress(kv, [None] * 36, info), "full compress")
