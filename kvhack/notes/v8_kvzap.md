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
- `kvzap_press.py:80-83` casts `layers[layer_idx]` to the hidden dtype, applies it and transposes to
  [batch, kv_heads, seq]: no RoPE, no norm, no keys or values. We do the same, so a score is the bf16 matmul result
  widened to float32 (a float32 version ranked different slots); it is taken during prefill, not kept as hidden.

## Weights and assets

- `nvidia/KVzap-linear-Qwen3-8B` @ `bfb0a917`, Apache-2.0; `model.safetensors` 4,725,592 B, sha256
  `5644c68015805da08fea883a39da0ca4ef0102f6e62f0e2ea3fb76b3ad2a36d3`; config `input_dim=4096 output_dim=8
  n_modules=36 hidden_dim=null`.
- `tools/make_kvzap_assets.py` re-checks that config and sha256, then writes `solutions/assets.pt`: 4,721,629 B,
  sha256 `bd455a0d…40b8`, weight payload `37e378d0…ed0c`. Not committed; build it before a run.
- A submission is two files: the baked `compress.py` and that `assets.pt` beside it. The code alone fails in
  `__init__` (`test_baked_file_and_assets_initialize`), so never ship one without the other.

**Defaults and selection.** `KVH_SCOPE=global`, `KVH_POOL=1`, `KVH_TIERS=0.125:3/2`, after the best dev result so
far (#25): one budget for the whole model, with sinks and the tail forced so every (layer, head) survives even when
one layer takes it all (`test_global_scope_keeps_the_forced_slots_per_head`). `KVH_SELECT=threshold` is DMSPress's
prefill rule only, no sink protection (`dms_press.py:63,99-106`); we only add the bit split (tier 0 for all).

## GPU (not run: no GPU here, and this job may not submit one)

    ./x gpu --time 01:00:00 -- bash -c 'cd kvhack && python tools/make_kvzap_assets.py solutions/assets.pt &&
      HF_HUB_OFFLINE=0 KVH_PYTHON=python bash tools/run.sh solutions/v8.py --per-task 1 --lengths 4096 --out "$PWD/../out/v8-smoke.jsonl"'

then `--per-task 2 --lengths 4096,8192,16384 --skip 0 --baseline <identity jsonl>`; CPU: `python -m unittest discover -s kvhack/tests`.
