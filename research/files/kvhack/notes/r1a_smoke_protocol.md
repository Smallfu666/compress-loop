# v13 container smoke protocol

Criteria: A complete 52-item RULER diagnostic (4k and 16k, task-skip 2, per-task 2), with paired identity for v10 versus v13, using the same fixed head-unitalised assets and true torch.save bytes. Maximum 8 SU, no official submission, no additional retry without a locally demonstrated code or protocol fix.

## Why this experiment exists

v13 is a container-only change: entropy-coded keep-mask and longer (half count) interleaved streams. Independent review
validated exact ragged-tail decoding, final-state arithmetic and default rANS replacements. It did **not** establish
P95 or every ratio. I want the actual group match against current k16v15, not a parent-proxy ratio divided by the
parent's official ratio.

The first dry drive failed before any model load because the symlink depth had not been created. That 7-second
instrument failure is not an algorithm result. This protocol corrects it explicitly with `mkdir -p kvhack/out/r1a`,
without changing a score, config or accepted performance claim.

## Fixed inputs and controls

- Candidate for this **development-only smoke**: tracked `solutions/v13.py`, ultimately packed by the tracked `solutions/pack_v13.py` at controller commit `74f5495d923c`. The evaluated packed file is 59,100 bytes, sha256 `81cc1ff8815dd839fa330b618aa48249e5aec599074f676d9df8490de60227e6`; the controller reproduced that exact hash offline from those source bytes and fixed parameters. `tcoder.py` is present beside it and is loaded by the codec's local import. An untracked controller-built `out/r1a/compress.py` is not part of the upload and is not treated as an automatically transcoder-scoped artifact.
- Previously generated `out/r1a/compress.py` hash `3cd496379b8b5fbb868c96a61b660c74d3dc5e4073d56d9b0d0127e68d131e6d` is only the separate frozen-packaging checkpoint, not the source used in this small experiment.
  raw source `fbb893b`, whose changes are the mask coder and stream count.
- Both arms share `kvhack/out/ref663/assets.pt` sha256 `3164217bd61745a264b4fbf2ec7f3154cc777c75942e2a3eb6fe7751845dca24`.
- Control `out/ref663/compress.py`: k16v15, same current corpus/fitting assets, current pretrained evaluator revision.
- All task ids must match the identity hashes. RULER 4k plus 16k, with no dev-suite promises beyond these complete shards.
- Record actual serialized bytes, summed original bytes/ratio, per-item score, max t_total/compress/decompress,
  and the current device; any partial deployment is incomplete, not a quality pass.

## Stop conditions

Stop if the artifact is not byte-identical in decoding, if any task hash mismatches, or if P declines beyond
explainable item noise; never report "no MSE degradation" as if it proves retrieval preservation. If these two main
shards do not finish inside 8 SU, return a partial result rather than increasing the cap silently.
Only a real group advantage in both true bytes and reconstruction can justify a subsequent full dev/validation gate.

## Staging contract

This job's public development inputs already live under `kvhack/data`. Do **not** pass `SB_DATA2=$PWD/kvhack/data`:
pointing the staging directory and the source data directory at themselves makes the wrapper attempt to copy a directory
into itself. Missing parent directories for the explicit output symlinks are created before use; uncommitted large input
artifacts stay in their named controller cache rather than in the git track.

## Actual outcome / stop

Job 1018916 (1 H200, allocated 493 seconds = 8.2167 SU) completed both 4k arms, 26 items each,
but timed out during 16k. It is **not** a complete 52-item evaluation. The candidate reached
57.805614874x versus the same-assets control at 57.452618389x. Serialized payload bytes were
257,609,690 versus 259,192,478: a 0.610661% reduction. Expressing the same comparison as a ratio-to-ratio
increase gives 0.614413%; these percentages have different denominators. Both arms had score sum
22.5666666667 and identical summed original bytes, 14,891,286,528.

`max_t_total` was 18.0779 seconds for the candidate and 9.4914 for the control. `harness.py` explicitly
defines that field as prefill plus compression plus decompression plus generated decode. It is not an
isolated codec timing, and the two 16k arms were contending. No claim is made here about standalone
compress/decompress time or a 15-second codec limit.

Equal 4k score sums support that narrow pair comparison but do not certify byte-identical decoded caches,
full 16k/MRCR quality, official P95, or a Pareto improvement. During this run, teammate submission #758 reached
official P97.824839843 and rounded 71.61x with an unchanged cache-grid entropy coder, far above this old-parent
micro-gain. The r1a variant is therefore shelved rather than receiving further full-gate spend. The exact
reproduced packed file is cached outside the commit as a **partial diagnostic artifact, not a finalist**.
