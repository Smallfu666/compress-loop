# c08-kimi: how much more K rate can v10 spare toward 150x?

**Status: cancelled before the first dry-run. Issue #52 registered the same K-step experiment; do not run this duplicate. No GPU job or SU was spent.**

Preregistered before the first c08-kimi GPU run. Candidate research branch: `research/kimi-r150`, based on
`zd/loop` @ `ed1049f`. No change to the codec, evaluator, data, or official submission. This is a configuration
screen, not a success claim. Local RULER is not the official score.

## Question and ceiling

c06 found h20h (keep .20, K 1.6 / V 2.0) at RULER-130 P 94.83 / 73.3x, within 0.24 P of h20d at
67.5x; raising V from 2.0 to 2.5 lost about 5.1 P. This smoke asks whether K can move farther while V stays at
2.0 or is refined to 1.75 to protect quality.

At 150x, raw bf16 values allow only `16/150 = 0.1067` total bits/original scalar, about `0.533` bits/kept
scalar at keep .20 before sink/tail/mask/table overhead. h20e is 84.5x and RULER P 90.44, so reaching 150x from
it needs another 43.67% total-byte reduction **and** +4.56 P. c07's modeled 12.7% body-bit saving is therefore
necessary but insufficient. This K-step screen is a cheap gate, not a claim that uniform K/V steps can reach 150x.

## Frozen smoke arms

Keep .20, head basis, rANS, existing tail/sink policy; six RULER items: `niah_single_1,qa_1`,
`--skip 2 --per-task 1 --lengths 4096,8192,16384`. Identity and all candidates run on the same items.

| arm | K step | V step | purpose |
|---|---:|---:|---|
| h20h | 1.6 | 2.0 | c06 reference |
| k20v200 | 2.0 | 2.0 | isolate K 1.6→2.0 |
| k25v200 | 2.5 | 2.0 | probe the next K point |
| k25v175 | 2.5 | 1.75 | test whether finer V recovers quality |
| k30v175 | 3.0 | 1.75 | cheap aggressive boundary |

No RDQ, sensitivity multipliers, new selector, patch, or changed assets belongs to this smoke. That keeps the
causal reading separate from c05/c07 and later residual-patch work.

## Criteria

Smoke costs at most 20 SU on one H200 (20-minute allocation, including a basis rebuild only if the configured
store is absent). Any partial item set is diagnostic only and does not satisfy the criteria.

- **Expand to a fuller paired evaluation** only if at least one new arm has a paired ratio at least 1.25× h20h,
  its mean P is within 2 points of h20h, and its worst codec time does not exceed h20h by 5 s/item. Six items
  cannot establish final quality; the selected arm still needs RULER-130/156 and held-out confirmation.
- **Stop the plain K-step axis** if k20v200 already loses at least 5 P to h20h, or if every new arm either loses
  more than 2 P or fails the 1.25× ratio gate. Do not add more K values after two negative boundaries.
- **Interpret k25v175/k30v175 as Pareto probes**, not independent K effects: their V step also changes. Their
  results must not be used to claim a pure K causal effect.
- **150x is not achieved** unless a later frozen candidate has real serialized bytes at ratio ≥150, complete
  comparable quality at the declared floor, and valid 16k timing. A smoke ratio or modeled entropy cannot meet it.

## First checks on return

1. Read the completion marker and require all 6 identity + 30 candidate rows plus matching item hashes.
2. Report each arm's P, real ratio, worst `t_total`, and SU actually allocated; if partial, name the missing rows.
3. Inspect per-task failures before selecting an arm. One six-item smoke cannot justify official submission.
4. If the plain axis passes, publish the next expanded-run preregistration before another GPU job. If it fails,
   use the bytes/residual distribution to decide whether an outlier patch has a plausible ceiling instead of
   making the K step still coarser.
