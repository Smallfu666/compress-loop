# Low-rank KV compression in groups of four heads

[Experiment and results #245](https://github.com/Smallfu666/compress-loop/issues/245) · [Codec](../../solutions/palu_grouped.py) · [Evaluation](run.py)

[Palu](https://arxiv.org/abs/2407.21118) factorizes model projection weights. We use its four-head grouping and rotation before quantization, learning bases from WikiText-2 KV. Each layer handles pre-RoPE K and unmodified V separately. We choose ranks by cumulative energy and round up to multiples of 32. We keep the first position in BF16 and rotate and quantize the rest in blocks of 32 dimensions. Decoding needs only the fixed assets and packet.

The [original harness](../../harness.py) compresses only the chat prefix and context, then adds the question and decodes greedily. For each public RULER length (4K, 8K, 16K), we took 1 item from each of 13 tasks (seed `kvh`, skip 13) and reran the full model on each item. Earlier studies used these items.

We report all 39 items and the subset with actual prefix lengths of 4,096 to 16,384 tokens inclusive. Both include items where the full model scored zero. P = 100 × total candidate score / total full-model score. The ratio divides total raw BF16 KV bytes by total `torch.save` packet bytes. Targets were unrounded P above 95 on both sets, packets smaller than raw KV, fixed assets at most 100 MiB and identical independent decoding.

## Reproduction

Use [#239's GPU environment and data layout](../context_ar2/README.md#reproduction). Skip the v17 assets. With PyTorch seed 245, take the first 8 blocks of 2,048 tokens from WikiText-2 training data. Fit on the first 7 after dropping each first position. For independent decoding, use the final block's 2,047 remaining rows with a synthetic first position.

| Public source | Pinned revision |
|---|---|
| Qwen/Qwen3-8B | `b968826d9c46dd6066d109eabc6255188de91218` |
| simonjegou/ruler | `24adceac8a0e6532936e8d721cd9e9084d2e4686` |
| Salesforce/wikitext | `b08601e04326c79dfdd32d625aee71d232d685c3` |

Run from the repository root with a fresh `AR_OUT` for each run.

```sh
export AR_MODEL="$PWD/../model" KVH_DATA="$PWD/../data" AR_OUT="$PWD/../palu245"
export PYTHONPATH=kvhack KVH_AGNOSTIC=1 KVH_MASKMODE=normal HF_HUB_OFFLINE=1
unset KVH_SDPA
run=kvhack/notes/palu_grouped/run.py
python -u "$run" --bits 4 --energy 0.999
env -u AR_MODEL -u KVH_DATA python "$run" --decode --bits 4
```

Expect 78 `item` records and a final `complete`. The second process reads `assets.pt` from `AR_OUT` and loads `wire.pt` onto the CPU before decoding. Check the SHA-256 of all reconstructed BF16 KV against `expected` in the first process's `diagnostic` record.
