# v15 select: is the selector the bottleneck at keep .05? (CPU prototype only)

**Status: research prototype, landed on `research/kimi-selector-worker`. No GPU job, no SU, no submission, and no
quality number. Every claim below is either a CPU test result or arithmetic; none of it is 150x or P evidence.
Passing the CPU tests and a fresh review only earns a small smoke, not a candidate.**

The question came from the four-arm request for the 150x rung: keep .20 KVzap, keep .05 KVzap, keep .05 with
cross-query reconstruction, keep .05 with a future-query oracle.  `kvhack/solutions/v15_select.py` makes those four
arms runnable through one codec, so a later GPU smoke can measure the selector axis without also changing the codec.
Nothing here decides whether keep .05 is viable: the 50x official reference is h20c, and keep .05 is a hypothesis
about its upper rung, not an established point.

## What each arm actually is

| arm | score source | extra forwards | submittable |
|---|---|---|---|
| `kvzap`, keep .20 | v10's KVzap-Linear head, taken in prefill | none | yes (v10) |
| `kvzap`, keep .05 | same | none | yes (v10) |
| `recon`, keep .05 | replay queries, v6's union softmax credit | one full replay of the context | **no** |
| `oracle`, keep .05 | queries of `KVH_LOOK` greedy tokens | `KVH_LOOK` decode steps | **no** |

All four go through v10's `_select` (sink 4, tail 128 forced, one global top fraction over (head, token)), and all
four are decoded by v10's `decompress`, which is pure tensor work: no queries, no model, no mode. `kvzap` writes the
same object and the same `torch.save` bytes as v10 (checked at keep .05/.20/1.0, both asset units, and on
`test_v10.py`'s own three-layer, n=302 fixture).

`oracle` is a *lookahead* oracle: greedy tokens are one sample of the future, not the task optimum, and the score is
the attention of that sample. `recon` is a cross-query proxy: the queries come from re-reading the context, not from
a question, so it is not a deployable optimum either. Only the two kvzap arms may be submitted.

## Privacy: the diagnostics only run under the agnostic protocol

With `KVH_AGNOSTIC=1` the harness prefills the chat prefix and the context only, so `info["input_ids"]` is the context
and nothing else. With the legacy protocol (`KVH_AGNOSTIC=0`) that same tensor also holds the question and the answer
prefix, and replaying or continuing it would feed both back through the model. v15 therefore raises for `recon` and
`oracle` unless `KVH_AGNOSTIC` is exactly `1`; `kvzap` is untouched (it reads no ids) and writes the same bytes under
either value, which a test checks. The log records `sel.agnostic`.

## Why keep .05 is arithmetic first

At 150x, 16 bits of raw bf16 per original scalar allow `16/150 = 0.107` bits per original scalar. With keep .05 that
is about `2.13` bits per kept scalar before sink/tail/mask/table overhead; at keep .20 it was about `0.53`. So the
150x rung asks two questions at once: can 5% of the rows carry the task, and can any selector find those rows?
v15 makes only the second measurable, and only on a GPU smoke.

c08 (cancelled, no SU) recorded h20h at RULER-130 P 94.83 / 73.3x and h20e at 84.5x / P 90.44, i.e. the 150x rung is
not one step from the 50x reference. That is why the selector question is asked separately from the step question.

## What the CPU tests establish

`python -m pytest -p no:cacheprovider -q kvhack/tests/test_v15_select.py` (34 tests, ~2.6 s, tiny random Qwen3 on
CPU, 2 layers, 2 kv heads, head_dim 16, rope theta 1e6):

- `kvzap` is v10 byte for byte: object structure, every tensor and the sha256 of `torch.save`, at keep .05/.20/1.0 and
  for both `head` and `layer` asset units; a decoder built with another `KVH_KEEP` restores the same cache.
- the oracle path really decodes: the ids it feeds are the ones an independent greedy loop produces, its score equals
  a hand recomputation of the credit of its own captured queries, and no hook survives `compress()`.
- the recon path really replays: the forward sees exactly `instruction + context[3:]` and nothing else, and its score
  equals a dense union-softmax recomputation (max over queries, then over the group's query heads) to 1e-4. The
  replay prompt (`REPEAT` + `SUFFIX`) is pinned byte for byte to v6's literals by its own test, so a drifted template
  fails the suite instead of silently scoring different queries.
- all three modes select the same number of body rows for the same keep, force the tail, and differ in *which* rows.
- `info` is read for `input_ids` only: a dict that raises on any other key (question, answer, item) passes through.
- the legacy protocol is refused: with `KVH_AGNOSTIC=0` both diagnostic modes raise before any forward, while `kvzap`
  still writes the same bytes and logs `agnostic=0`.
- the logged `intermediate` is recomputed from the shapes each mode ran with, is 20x the three small tensors the old
  field counted, and grows with the context; `ctx` is 0 on the view path and the context-KV size on the copy fallback;
  an all-zero score raises while a partial zero share is only logged.
- the failures are loud: `KVH_LOOK=0` for oracle, a one-token context, no tokenizer for recon, a context that is all
  chat prefix, no `input_ids`, and a short cache that needs no forward at all.

Not established: any P or ratio, any behaviour at 8B or 16k, any timing, any comparison with h20c. The tiny model has
random weights, so its scores are meaningless as quality signals; they only exercise the path.

## Memory and time (intermediate estimates, not a GPU measurement)

`sel.intermediate` is an estimate of the selector's own intermediates, computed from the shapes each mode actually ran
with and counted once per live allocation at the scoring peak. `sel.mem_scope` says what it covers: post-RoPE q/k,
their fp32 casts, the GQA-expanded key copies, the LSE blocks, the PROB block and the small reduce tensors. It
excludes the model, the base KV, the diagnostic cache, the score tensor v10 already allocates and allocator slack, so
it is not a GPU peak. The old `sel.mem` (captured queries only) was removed rather than kept: at 16k it was 18 MB for
oracle and 24 MB for recon, 12x and 30x below the estimate, which invites misuse.

At 8B (36 layers, 8 kv heads, 16 query heads, dim 128) and 16k:

- `recon`: about 743 MB. The 2^27-float PROB block at 512 rows x 16384 keys x 16 query heads is 512 MB, the fp32 copy
  of the context keys is 128 MB, and the two GQA-expanded key copies, q/k with their casts and the LSE blocks make up
  the rest. The last chunk's shapes are what gets logged.
- `oracle` at `KVH_LOOK=64`: about 211 MB. Two full `H x g x steps x n` fp32 blocks (the logits and their softmax)
  are 128 MB together, the fp32 copy of the context keys is 64 MB, and the captured queries of all layers are 18 MB.
- time: `oracle` adds `score_queries` serial decode steps (one per forward); `recon` adds one full replay of the
  context in 2048-token chunks, and every chunk attends to all `n` cache keys, so the extra attention work is about
  one extra prefill of the context. At 16k that is the dominant cost and the likely binding constraint against the
  60 s/item limit.
- diagnostic cache: `DynamicCache.update()` concatenates with an empty layer and so copies the context KV (2.4 GB at
  16k, 36 layers, bf16) and twice that while it runs. v15 assigns slices as views instead and logs `sel.ctx = 0`; if
  a pinned-transformers change stops allowing that, the fallback copies and logs the byte count, so a smoke log with
  `sel.ctx > 0` means the view claim no longer holds.
- the score tensor is `L x H x n` fp32 = 18.9 MB at 16k; it is v10's own allocation and not part of the estimate.

## Ties and underflow

`recon` and `oracle` log `score_zero_frac`, the share of slots whose score is exactly 0 after the fp32 softmax, and
`replay_prefix`, the context tokens the replay drops. If every slot is 0 the mode raises instead of selecting from a
tie. A large but not total share is only logged, and it matters: once many slots sit at exactly 0 the global top-k
compares equal values, so the kept set can be decided by sort order and a byte-identical artifact proves nothing
about which rows a real selector would keep. If most slots are zero, report the arm as inconclusive rather than as a
selector result.

## Unproven risks of the two diagnostics

- oracle: a single greedy branch can score keys that no real query needs; the mean over steps can hide one dominant
  step; the first generated tokens can carry answer format rather than evidence. A small oracle-minus-kvzap gap is
  therefore strong negative evidence (the selector is not the bottleneck), but a large gap is only weak positive
  evidence about what a perfect selector could reach.
- recon: the instruction and the 3-token chat-prefix drop are Qwen-template specific; replay positions are `n..n+m-1`
  rather than the original positions, so the queries are not the queries a real question would produce; the max over
  queries rewards one spiky replay token; the LSE path here is v6's fp32 fallback, not the fused kernel, so a v6 run
  with flash attention could rank slots slightly differently.
- both: scores come from the bf16 post-RoPE cache with an fp32 matmul; a bf16 matmul would rank differently at the
  margin. Both are untested on the real model and on any RULER item.

## Spending at most 20 SU without over-scoring

Preregister this before the job, and treat every number as a paired delta with a named noise floor:

1. One H200 allocation (20 minutes), one job, four arms on the *same* six items c08 used
   (`niah_single_1,qa_1`, `--skip 2 --per-task 1 --lengths 4096,8192,16384`), the same assets and K/V steps as h20h,
   and the identity baseline in the same job. No cross-job baseline, no extra items after seeing a result.
2. Require all 6 identity + 24 candidate rows with matching item hashes; a missing row means that arm was not
   evaluated and nothing is decided from it.
3. Report per arm: real bytes ratio, P, worst `t_compress`, `peak_gb`, and the `sel` fields from the log.
4. Decide, do not rank: (a) keep .05 kvzap is dropped as a candidate if it loses more than 2 P to keep .20 kvzap;
   (b) if oracle minus keep .05 kvzap is within the item-pair spread of the identity baseline (declare it from the
   six items, expect a few P), the selector is *not* the bottleneck and the next 20 SU go back to the step axis;
   (c) only if oracle beats keep .05 kvzap by more than that floor is a different cross-query design worth 20 more SU;
   (d) recon is compared with kvzap on the same items and is never scored as a candidate.
5. Oracle and recon are never submitted. A kvzap arm can only be submitted after RULER-130/156 on a held-out set, and
   six items cannot establish quality.

## Reproduction

```
python -m pytest -p no:cacheprovider -q kvhack/tests/test_v15_select.py
KVH_ASSETS=<h20c assets.pt> KVH_KEEP=0.05 KVH_SELECT=recon  python kvhack/harness.py kvhack/solutions/v15_select.py ...
KVH_ASSETS=<h20c assets.pt> KVH_KEEP=0.05 KVH_SELECT=oracle KVH_LOOK=64 python kvhack/harness.py ... 
```

The `KVH_LOG` line keeps v10's keys (`n, kept, rans, mask, ms, sink, rn, other, rel_k, rel_v`) and adds one `sel`
object:

| field | meaning |
|---|---|
| `mode`, `agnostic` | `kvzap`/`recon`/`oracle`; the `KVH_AGNOSTIC` value the run used (1 for any diagnostic mode) |
| `score_queries` | captured decode queries, one per forward; the first is the last context token's |
| `score_s` | wall time of the score, 0 for kvzap (scored in prefill) |
| `score_zero_frac` | share of slots whose score is exactly 0; `null` for kvzap (not measured on the v10 path) |
| `replay_prefix` | context tokens the replay drops; 0 for oracle, `null` for kvzap |
| `rows`/`slots` | selected body rows and body slots |
| `intermediate`, `mem_scope` | the estimate above and what it covers; not a GPU peak |
| `ctx` | bytes the diagnostic cache had to copy; 0 when it took the view path |

`score_queries` and the number of generated continuation tokens are not the same thing: the first captured query
belongs to the last context token, and EOS can stop the loop early, so `KVH_LOOK=64` does not imply 64 new answer
tokens and v15 makes no such claim.

## The fields a smoke must read

`sel.agnostic` (must be 1), `sel.mode`, `sel.score_queries`, `sel.score_zero_frac` (a large share means the top-k is
mostly a tie), `sel.replay_prefix`, `sel.rows`/`sel.slots`, `sel.score_s`, `sel.intermediate` with `sel.mem_scope`,
`sel.ctx`, plus v10's `kept`, `rans`, `mask`, `rel_k`, `rel_v`, and the harness's ratio, P, worst `t_compress` and
`peak_gb`.

## What an independent reviewer should check

- rerun the byte test and diff the two objects, not just the hash;
- read `_recon_scores` and confirm it can only reach `info["input_ids"]`;
- check that `_cache` still takes the view path on the pinned transformers (a smoke log with `sel.ctx > 0` voids the
  view claim) and that no hook is left after a compress that raises;
- read `score_zero_frac` and `intermediate` from a smoke log and check neither is degenerate before reading a ratio;
- decide whether the replay instruction is question-agnostic enough for the claim that recon is a fair proxy.
