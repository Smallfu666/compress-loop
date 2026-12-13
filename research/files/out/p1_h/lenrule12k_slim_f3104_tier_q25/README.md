# lenrule12k_slim_f3104_tier_q25 — best ratio at unchanged scores

Same coding as `../lenrule12k_slim_tier_q25/` with one constant changed: `F_SHORT` 2.2204 -> **3.1036**, the step the
4k uniform sweep showed costs nothing (job 1031978: 12.00/13 at 118.46x, 128.76x and **148.04x** for steps 2.2204,
2.5362 and 3.1036 respectively — the same score and the same single loss, `qa_1`).

| | |
|---|---|
| `compress.py` | sha256 `68af57d0ef45938a35c42282701bf3192c1689cebd0afb5b359e1e40c7df4bf9` |
| `assets.pt` | sha256 `f1ced1ca0886e54a909253f11d1de82d54aafe2518c5919845caa88ffa485d86`, 90,565,941 B, kind `p1h` |
| header | `MODE="tier"`, `Q=0.25`, `RK/RV=1280/1024`, `RK_LO/RV_LO=128/64`, `F_LO=6.0`, `UNIFORM_BELOW=12000`, `F_SHORT=3.1036`, top step 2.2204, `slim=True` |

- n <= 12000: every position at step 3.1036 (measured at 4k: 12.00/13, 148.04x without the slim container).
- n > 12000: tier q.25 at the C7 rate above, rank 128/64 step 6.0 below (measured at 16k: 10.00/13, 382.98x without slim).
- Verified on CPU with the full path `observe_prefill -> compress -> torch.save/load -> decompress`: `ref=None`,
  n=4000 uses step 3.1036, n=16000 uses 2.2204, rows = n, finite, sink exact.

## Expected (13 items each, identity paired)

| set | expected |
|---|---|
| 4k | 12.00/13, about 151x (148.04x measured before the slim container) |
| 8k | not measured; uniform at this step |
| 16k | 10.00/13, about 391x |
| total, 4k:8k:16k weighted by bytes | about 290-300x |

Quality is unchanged from the 12k candidate: 92% of ref20 on 16k. With official ~ 0.8611 x P_rel that is an official P
near 79-85, so this is a **ratio** candidate, not a pass candidate.
