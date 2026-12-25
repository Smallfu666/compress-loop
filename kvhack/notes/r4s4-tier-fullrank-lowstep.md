# r4-s4: tier with a full-rank coarse-step low tier

Round 4, squad S4. Branch `search/r4-s4`. Job 1032287 (16k, 13 RULER tasks, one item each, `--skip 8`).

## The result that matters

P1's `p1_h.py`, **unmodified**, `KVH_H_MODE=tier`, `KVH_H_Q=0.25`, high tier unchanged (C7), and the low tier changed
from a rank truncation (128/64) to **full rank with a coarse step**:

| low tier | 16k score | ratio | B/token | items lost |
|---|---|---|---|---|
| 128/64 @ f6.0 (P1's arm) | 10.00/13 | 383x | - | niah_multikey_2, niah_multikey_3, cwe |
| **full 1280/1024 @ f8.0** | **11.80/13** | **286.6x** | 515 | niah_multikey_3, cwe |
| full 1280/1024 @ f10.0 | 10.00/13 | 331.4x | 445 | niah_multikey_2, niah_multikey_3, cwe |
| full 1280/1024 @ f13.0 | 9.00/13 | 378.1x | 390 | niah_multikey_1/2/3, cwe |
| full 1280/1024 @ f6.0 | 10.90/13 | 232.9x | 633 | niah_multikey_3, cwe, qa_1 |
| 640/512 @ f10.0 | 10.00/13 | 339.2x | 435 | niah_multikey_2, niah_multikey_3, cwe |

Per item at f8.0: single_1/2/3, multikey_1, **multikey_2**, multivalue, multiquery, vt, fwe, qa_1, qa_2 all 1.00;
multikey_3 0.00; cwe 0.80.

**Against ref20** (10.90/13 at 94.4x, which itself loses multikey_2, multikey_3 and 0.10 of cwe): this arm loses only
multikey_3 and cwe, both of which ref20 also loses, so **pos_full = 0** and **P_rel = 11.80/10.90 = 108.3**. It is
4.5% short of the 300x gate. Slowest item 8.0 s, peak 23.8 GB.

## Frozen spec

Codec: `kvhack/solutions/r4s4c.py`, sha256 `d32d1bc4126cc10baae2eee505a3ae1253695397a4b935bc5641db962c482369`
(byte-identical copy of P1's `p1_h.py`; P1 owns it, so the freeze should be done from their file with these values).

```
KVH_H_MODE=tier
KVH_H_Q=0.25
KVH_PCA_F=2.2204
KVH_H_RK_LO=1280
KVH_H_RV_LO=1024
KVH_H_F_LO=8.0
KVH_PCA_RK=1280
KVH_PCA_RV=1024
KVH_PCA_ASSETS=<C4 basis with the KVzap scorer merged in>.pt
```
`KVH_H_MIN_TOP` and `KVH_H_TAIL` stay at their defaults (0); `KVH_PCA_TARGET` must not be set, so `KVH_PCA_F` applies.

Assets as rebuilt inside job 1032287: 90,565,885 B, sha256
`c7738a298d7b25b41c050927ead27cbb104563dac041c1d468f6668c34109a16` (C4 basis from
`assets_v1024.pt`, produced by `kvhack/tools/p1_fit.py`, plus `kvhack/tools/make_kvzap_assets.py`, the same merge used by `p1_h.sh`).

## Why a coarse step beats a rank cut (measured, not argued)

Two controlled sweeps on **ref20's own selection** (`r4s4b.py`, R=0 is bit-identical to `f10_lenkeep.py`: same mask,
same sink bytes, same nbytes, same decoded K and V):

- rank truncation: R=128 (ref20) 10.90/13 at 94.4x, R=64 6.95 at 124.5x, R=40 5.53 at 158x, R=32 1.50 at 181x
- coarser step, same selection: x1.5 6.35 at 170.9x, x2 3.25 at 307.8x, x2.5 1.25 at 512.6x

Both cost 4+ items as soon as the kept rows get cheaper, and the truncation is the harsher of the two. The reason:
a rank cut removes **the same subspace from every token** (a fixed bias), while a coarse step is unbiased noise and
lets low-energy coordinates fall to zero by themselves (an adaptive truncation with no fixed direction). ref20's kept
rows already carry a relative error of 0.627 (K) / 0.581 (V) — computed from `var` in its assets — so its operating
point is a knife edge, which is why the whole-token families died too (best 7.25/13 at 303x).

This also explains the tier family's earlier failures: the low tier was a rank truncation (128 of 1280, 64 of 1024),
not "mixed precision" as such. Replacing exactly that with full rank + a coarse step recovered `niah_multikey_2`.

## Not proved

- 286.6x is 4.5% under the 300x gate, and it is a cliff, not a step: job 1032352 measured **f8.5 = 9.00/13 at
  298.7x** before the owner cancelled it (f9.0 had 5 items in flight). So f8.0 is the frontier of this family and 300x
  is not reachable by pushing the step.
- 4k was never measured for this shape; the 4k control arm is staged in the same script.
- No 79/129-item panel and no Eval Bridge run: every number here is a 13-item RULER half.
- 8k was not measured at all.
