# Independent public transfer checks

[Issue 138](https://github.com/Smallfu666/compress-loop/issues/138). No holdout or leaderboard examples enter the panel. The previous public sets both had zero full-model substring credit in the two non-RULER groups. Team evidence on 78 LongBench items suggests that more varied inputs can improve the denominator. This panel is prespecified before execution.

| Panel | Selection before length and duplicate filtering |
|---|---|
| lb | LongBench validation only. Second and fourth row in each task, taking the first for a singleton and omitting the fourth if absent. |
| mrcr | Public MRCR validation, zero-based rows 1, 6, 10, 15, 17 and 22. |
| ruler | Public RULER lengths 4096, 8192 and 16384, seed kvh, skip 8, 2 rows per task. Indices 5, 11, 13, 17, 19, 21, 23 and 25. |

The encoder sees the context only. The evaluator uses actual tokenized prefix lengths 4096 through 16384 inclusive and rejects overlap with the two earlier panels. An independent decoder object receives the serialized payload. Run each panel on one GPU via the team NCHC runner. Select the same candidate digest for all three runs. For example, after the common control and repair11 packs have been built, use the following commands in the corresponding working directories.

    python notes/p36/transfer.py lb repair11
    python notes/p36/transfer.py mrcr repair11
    python notes/p36/transfer.py ruler repair11

On NCHC, pass the three finished summary files to notes/p36/pool.py in one invocation. Pool scores and byte counts across unique items. Never average three ratios. Report any panel with no full-cache substring credit as inconclusive on relative performance. Keep MRCR prefix-sensitive similarity and LongBench token F1 separate, with changes relative to both full and fixed-control generation. These auxiliary diagnostics cannot replace contest performance. A locally successful candidate can still fail in the official evaluation.
