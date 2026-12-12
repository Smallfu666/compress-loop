# r8a — zero-bit decoder-side reconstruction of the EVICTED rows: dead by 25x its own threshold

Status: CPU only, no GPU job spent. The brief's drop-if fires on two independent measurements, and the premise about
what the codec does with an evicted row is wrong in a way that matters.

## Premise check: an evicted row is not "filled with the head mean", it is masked out

`decompress()` (`solutions/v10.py`, last loop) writes a `torch.zeros(H, n, d)` buffer, scatters the kept rows into
slots `nsink … nsink+cnt`, and returns a per-head PREFIX mask `arange(n) < cnt`. `harness.kvh_attention` turns that
mask into an additive attention mask. So an evicted row is **excluded from the softmax and the kept slots are
renormalised**. The model never reads its value, whatever it is. Consequences:

* the "evicted 88 % of rows carry 98 % of the squared error" fact (r6b) describes a quantity the model never sees;
* reconstructing an evicted row changes nothing unless the mask is dropped as well;
* and once the mask is dropped, a *wrong* row is worse than no row, because it now steals attention with a wrong key.

That is why this note measures two things, not one: the reconstruction error the brief asked for, and the
value-mixing error that actually reaches the score.

## Measurement 1 — reconstruction error on the evicted rows (the brief's gate)

`notes/r8a_cpu.py`, real KVzap selection at keep .12 (4 sink + forced 128 tail + global top-k), 36 layers x 8 heads,
`captured/generic4k.pt`, in the codec's own space (K de-RoPE'd, per-head centred and scaled by the stored mu/s).
Baseline = the head mean = 1.000 by construction. Per-head linear maps (`lin2` = 256->128 from the nearest kept row on
each side, `lin4` = 512->128 from two on each side) are **fitted on layers 0-17 and tested on layers 18-35**.

| arm | K rel | K mass-wtd | V rel | V mass-wtd | error cut vs head mean |
|---|---|---|---|---|---|
| head mean (baseline) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 % |
| nearest kept copy | 1.3953 | 1.3663 | 1.4018 | 1.3831 | **−40 %** (worse) |
| lerp across kept | 1.2036 | 1.1933 | 1.2495 | 1.2546 | **−20 %** (worse) |
| lerp + top-2 PCs of kept | 1.0549 | 1.0494 | 1.0314 | 1.0359 | −3 … −5 % (worse) |
| lerp + top-4 PCs | 1.0768 | 1.0682 | 1.0493 | 1.0535 | −5 … −7 % (worse) |
| lerp + top-8 / 16 PCs | 1.1013 / 1.1276 | — | 1.0746 / 1.1115 | — | worse, monotone in r |
| **per-head linear map, 2 neighbours** | **1.0082** | **0.9922** | 1.0161 | 1.0101 | **+0.8 % (K) / −1.0 % (V)** |
| per-head linear map, 4 neighbours | 1.0156 | 0.9975 | 1.0184 | 1.0120 | +0.3 % / −1.2 % |

Best arm: **0.8 % error reduction** (K, mass-weighted). Drop-if threshold: 20 %. **The axis misses its own gate by
25x**, and seven of the nine arms are *worse* than sending nothing.

## Measurement 2 — the value-mixing ceiling, weighted by the attention mass the evicted rows really receive

Same file. `out/attn_kvzap_4k.pt` carries `mass[l,h,t]`, the attention each slot actually receives (real queries,
question-agnostic). Masking today is equivalent to filling every evicted V with the kept-mass-weighted mean, so:

* `E_mask = Σ_evicted m_i ||v_i − v̄_kept||²` = **11.583** — what the shipped codec does;
* `E_cand = Σ_evicted m_i ||v_i − v̂_i||²` — best case, i.e. the reconstructed keys get the weights exactly right.

| arm | E_cand | cut vs masking |
|---|---|---|
| head mean (un-mask, fill with mu) | 11.363 | **+3.8 %** |
| per-head linear map, 2 neighbours | 11.478 | +1.8 % |
| lerp | 14.255 | −51 % |
| nearest kept copy | 15.716 | −84 % |
| PCA-2/4/8/16 of kept | 11.77 / 11.97 / 12.26 / 12.68 | −3 / −7 / −12 / −20 % |

Every reconstruction is worse than the mask. The only arm that beats it is filling with the head mean and un-masking,
by 3.8 % — and that arm still pays the weight error this table assumes away (a mean key attracts attention according
to q·mu, which is noise), so it is an upper bound, not a candidate. 3.8 % of the evicted term is ~3.7 % of total
distortion at keep .12 (r6b: evicted = 98 % of it), which is well under the 1-point scale this team has been working in.

## Why it fails, and why no member of the family can rescue it

`notes/r8a_ctrl.py` removes the selector entirely: how well does a row's *immediate temporal neighbour* predict it,
with every row present?

| | prev token | next token | mean of both | ±4 mean | ±16 mean |
|---|---|---|---|---|---|
| K | 1.0540 | 1.0489 | **0.8726** | 0.8615 | 0.8853 |
| V | 1.1680 | 1.1536 | **0.9773** | 0.9460 | 0.9558 |

So ~24 % of a row's variance around the head mean is shared with its immediate neighbours and 76 % is idiosyncratic.
**Even a free smoother that sees every row at distance 1 gets only 14 % (K) / 5 % (V)** — under the 20 % gate with no
eviction at all. And the selector destroys most of that 24 %: it keeps rows by KVzap *saliency*, not by smoothness, so
interpolating across kept rows means interpolating across an ~8-token, non-uniform, biased sample. That is the measured
1.20 (lerp) and 1.40 (copy) — worse than the mean, because the kept rows are unusual rows.

The family is closed: any zero-bit method is a function of the kept rows. `lin2`/`lin4` are unconstrained least squares
over 2 and 4 neighbours and saturate at ~1 %; PCA rank is monotone-worse in r, so there is no low-rank structure to
find; and the mask-free ceiling above bounds every smoother by 14 %. Adding a wider context or a per-(layer,head) map
(which the free-asset accounting does allow — `harness.py:261` divides by the *object* size only, so `A_h` costs no
bytes) cannot move a ceiling that is set by the signal, not by the model class.

## What this leaves for the 98 %

The 98 % figure is real in L2 but the mask means it is not paid in attention. What the model is actually given at keep
.12 is: sink (36 % of all attention mass) + 12 % of the body's mass, renormalised. That the codec still scores P 92-98
under an 8x renormalisation says the decode-side attention *distribution* is much less load-bearing than the L2
distortion suggests — the loss has to be in which tokens are reachable at all (RULER's needle/QA items), not in how
accurately a reachable row's value is reproduced. That is a statement about the selector and about the tasks, not
about reconstruction, and it is the same wall r7a hit from the rows-vs-bits side.

## Reproduction

```
.venv/bin/python kvhack/notes/r8a_cpu.py  --kv $KV/generic4k.pt --scores kvhack/out/attn_kvzap_4k.pt --keep 0.12
.venv/bin/python kvhack/notes/r8a_ctrl.py --kv $KV/generic4k.pt
```
21 s and 9 s on 2 threads, 3060. Raw: `kvhack/out/r8a_cpu.json`, `kvhack/out/r8a_ctrl.json`. No GPU, no dev eval, no
validation/test data, no shared file modified, no other worktree.
