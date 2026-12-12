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

- Candidate for this **development-only smoke**: tracked `solutions/v13.py` at controller commit `df4e0fe`. `tcoder.py` is present beside it and is loaded by the codec's local import. An untracked controller-built `out/r1a/compress.py` is not part of the upload and is not treated as an automatically transcoder-scoped artifact.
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
