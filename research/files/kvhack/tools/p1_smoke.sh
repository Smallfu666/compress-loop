#!/bin/bash
# p1 smoke: what the node has, before any long job.
set -uo pipefail
mkdir -p out
say() { echo "== $* =="; }
say python
command -v python; python -V
python -c "import torch, transformers, numpy, pyarrow; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'tf', transformers.__version__, 'np', numpy.__version__, 'pa', pyarrow.__version__)"
say gpu
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
say cpu-mem
nproc; free -g | head -2
say hf-hub
ls /work/$USER/.cache/huggingface/hub 2>/dev/null | head -60
say data-dirs
ls /work/$USER 2>/dev/null
say find-jsonl
find /work/$USER -maxdepth 4 -name '*panel50*' -o -maxdepth 4 -name '*le12k*' -o -maxdepth 4 -name '*ruler*' 2>/dev/null | head -20
say find-ruler-parquet
find /work/$USER -maxdepth 5 -name 'test-00000-of-00001.parquet' 2>/dev/null | head -10
say model-load
python - <<'PY'
import os, time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
REV = "b968826d9c46dd6066d109eabc6255188de91218"
t0 = time.time()
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", revision=REV)
t1 = time.time()
m = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", revision=REV, dtype=torch.bfloat16,
                                          device_map="cuda", attn_implementation="sdpa").eval()
t2 = time.time()
ids = tok("The quick brown fox " * 80, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
with torch.no_grad():
    from transformers import DynamicCache
    c = DynamicCache()
    m(input_ids=ids, past_key_values=c, use_cache=True, logits_to_keep=1)
t3 = time.time()
print("tok %.1fs model %.1fs fwd(%d tok) %.2fs" % (t1 - t0, t2 - t1, ids.shape[1], t3 - t2))
print("cache layers", len(c.layers), "K", tuple(c.layers[0].keys.shape), c.layers[0].keys.dtype)
PY
echo SMOKE_DONE
