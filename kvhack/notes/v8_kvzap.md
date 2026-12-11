# v8: KVzap-Linear as the scorer

`v8.py` is `v7.py` with the score tensor replaced: tier edges, Lloyd-Max quantisation, zlib coding, the artifact
layout and the full-length masked output are v7's code, so the same `S` gives the same bytes
(`test_same_scores_give_v7_bytes`). `compress()` no longer runs the model: the scorer is one `nn.Linear(4096, 8)`
per layer applied to the hidden state `observe_prefill` hands over.

## Which hidden state (evidence)

- `kvzap/data.py:185` reads `kwargs["hidden_states"]` in a hook on `layer.self_attn` (`:238`), and `:220` stores it as
  the training input of that layer; `kvpress/presses/base_press.py:203`/`:139` hook and read the same key, so the
  scorer sees the attention module's input, not a residual stream.
- In Qwen3 that input is post-`input_layernorm`: `modeling_qwen3.py:299` normalises and `:301-302` passes it to
  `self.self_attn(hidden_states=...)` (5.26.0 in our CPU venv; the official 4.57.6 has the same two lines, and
  docs.md describes `observe_prefill`'s `hidden_states` identically).
- `kvzap_press.py:80-83` applies `layers[layer_idx]` and transposes to [batch, kv_heads, seq]: no RoPE, no norm, no
  keys or values, and a token's score does not depend on other tokens. So it is taken during prefill: 36 x 16k x
  4096 bf16 hidden states would be 4.8 GB if kept until `compress()`.

## Weights and assets

- `nvidia/KVzap-linear-Qwen3-8B` @ `bfb0a917`, Apache-2.0; `model.safetensors` 4,725,592 B, sha256
  `5644c68015805da08fea883a39da0ca4ef0102f6e62f0e2ea3fb76b3ad2a36d3`; config `input_dim=4096 output_dim=8
  n_modules=36 hidden_dim=null`.
- `tools/make_kvzap_assets.py` re-checks that config and sha256, then writes `solutions/assets.pt`: 4,721,629 B,
  sha256 `bd455a0d…40b8`, weight payload `37e378d0…ed0c`. Not committed; build it before a run.
- float32 matmul here; upstream casts the linear to the hidden dtype (bf16). On the real weights they differ by at
  most 1.04 on scores in [-400, 334] with an identical top-k, and only the ranking is used.

**Selection.** `KVH_SELECT=tiers` (default) is v7's fractions. `KVH_SELECT=threshold` is upstream DMSPress's prefill
rule: keep `score >= KVH_THR` (default -4) or the last `KVH_SW` tokens (`dms_press.py:63,103-108`); deviations in
open issues.

## GPU (not run: no GPU here, and this job may not submit one)

    ./x gpu --time 01:00:00 -- bash -c 'cd kvhack && python tools/make_kvzap_assets.py solutions/assets.pt &&
      HF_HUB_OFFLINE=0 KVH_PYTHON=python bash tools/run.sh solutions/v8.py --per-task 1 --lengths 4096
      --out "$PWD/../out/v8-smoke.jsonl"'

then `--per-task 2 --lengths 4096,8192,16384 --skip 0 --baseline <identity jsonl>`. CPU: `python -m unittest discover -s kvhack/tests`.
