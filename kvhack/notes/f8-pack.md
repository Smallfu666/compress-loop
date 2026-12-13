# F8 PACK: candidates that are #758's source plus one addition, and nothing else

**Why the source matters.** The board has two keep .20 codecs whose decoded caches are bit-identical locally and
which are 7.4 P apart there (#758 = 97.82, an independently packed control = 90.43). So a candidate cannot be packed
from a fresh `v10.py`; it has to be #758's c29_pass3 source, rebuilt from commit `43574eba6f36` the way
`out/k19_758/rebuild19.py` does it, plus our addition.

**1. The rebuild reproduces #758.** From `c29src/` (three files pulled with `git show 43574eba6f36:kvhack/...`):
`KVH_KEEP=0.2` bakes to sha256 `2b3e83b3553c8ba5e1f1d00f39c885fa5b840e909df4298da06793a14856b5a6` (85114 B), and
`0.19` to `9a8c2f466c69f76b3ffc4e79420aa271fcd539c2b482e3a57436489dc571bd23`, both as Ivan's README states.
`notes/f8_build.py` re-runs that check before it builds anything and refuses if it fails.

**2. assets.pt is #758's file and is not in git** (sha `190b6691ecfc2d148e86839a6c20dea3e2828d3f422a9ff3a0264593b448c0a8`,
100,763,271 B). It is a `pack_v10.py` output: KVzap scorer + the fitted basis as int8 with a scale per column + the
c29 context-predictor tables (`KVH_PRED=ctx KVH_CTX_TABLES=archive KVH_PACK2=1`), which is why it is 100 MB. The c29
build path is `fit_pred.py ... --temporal-from <c25/c24 weights> --ctx-temporal linear` then
`pack_v10.py --pred temporal.pt KVH_PRED=ctx KVH_CTX_TABLES=archive KVH_PACK2=1 ...`. **A rebuild would not be the
same file** -- the predictor is fitted, not derived, and the sha is over the saved tensors, so a fresh fit is a
different codec, i.e. exactly the 7.4 P risk. The file has to come from whoever has it.

**3. The keep rule (F10 LENKEEP).** `--keep-rule k4,k8,k16`, no notes code at all. The whole change to #758:

| edit | lines |
|---|---|
| `self.keep_rule = (k4, k8, k16)` next to the keep literal | +1 |
| the one line in `_select` that turns keep into a slot count reads `self._keep_at(nbody + nsink)` | 1 changed |
| `_keep_at` appended to the class: keep at 4096/8192/16384 tokens, piecewise linear **in n**, held at the ends | +6 |

9 changed lines (8 added, 1 removed), block 6. The interpolation is F10's `keep_at` from `f10_lenkeep.py`, not an
approximation of it: same knots ("4k" = 4096, `parse_spec`'s `mult=1024`), same `n` (the prefilled cache length
`kv[0][0].shape[2]`, recovered here as `nbody + nsink`), same formula `y0 + (y1-y0)*(n-x0)/(x1-x0)` and same order of
operations, so the keep float is the same number and `int(round(keep*total))` cannot drift. `f8_check.py` section 5
imports `f10_lenkeep.py` and compares both implementations directly at n = 2000/4096/5000/6144/8192/10000/12288/16384/
20000/22000: same keep float (including 0.15500000000000003 at 12288), same slot count, same mask at every one. `notes/f8_check.py --notes 0` -> CHECK OK: all 1770 lines of #758's
source appear in the candidate in the same order, `_select` differs by exactly that one line, `decompress` never
reads the rule, and with the constant rule `0.2,0.2,0.2` the slot count and the mask are **identical to #758 at every
n from 512 to 32768** (512/1024/2048/4096/6144/8192/12288/16384/20480/32768). With `0.2,0.18,0.14` the slot count is
the interpolated keep's count at every n (e.g. 16k: 19656 -> 13759) and the forced tail is still kept.

**4. Where keep is used, and what it does not touch.** Scanning the baked #758 source, `self.keep` is read in exactly
one place, `_select`'s budget line (the `__init__` assignment is the only other mention). Everything else that could
have hidden a keep assumption does not: `nsink = min(SINK, n)` (a token count), `ntail = min(TAIL, nbody)` and the
`+inf` forcing of the last ntail slots, the slot floor `max(round(keep*total), L*H*ntail)`, the group bins from `var`
and the steps, `pack_mask(..., nbody)`, and `decompress`, which never reads keep (the mask, steps and mu/s are all in
the object -- so the decoder is keep-agnostic even if it runs in a second process with a different environment).

The context-predictor tables do **not** assume keep .20 structurally: `PredState(nbody, pred)` allocates
`[nbody, cols+1]`, i.e. indexed by *body token position*, and its features are the previous layers' decoded
coefficients at the same position behind a `present` mask, so dropped positions are simply absent; `pred["weights"]`
is per (layer, kind), `pred["cols"]` come from `var` and the step, and `boundaries` are the 50 symbol groups, not
rows. They were *fitted* at keep .20, so at other keeps the prediction is a slightly mismatched statistic: coding
efficiency moves, correctness does not -- the same situation Ivan's .19 and #869's .16 already ship with this assets
file. One real constraint: with `unit=layer` the per-layer slot count would differ by layer and the temporal
predictor's cross-layer position alignment would break. 758 is `unit=head` (the unit is stored in assets.pt) and
under unit=head every layer keeps the same number of slots at any keep, so the rule is safe there -- and only there.

**5. Notes (F2), still available.** `--notes N` lifts F2's mechanism out of their file by name (read only, never
written), rewrites `super()._select(`/`super().compress(`/`v10.*`/`DynamicCache()` for the single file, and appends
it: 163 added / 2 removed lines. `notes/f8_check.py --notes 256` -> CHECK OK (all 1771 lines intact, the two renamed
methods byte-identical to #758's, the class carries all seven members, `KVH_NOTES=0` hands `_compress_plain()` the
same cache object). keep-rule and notes are deliberately not wired together: F2's `_select` override reads
`self.keep` and would bypass the rule, and the notes arm is not being submitted.

**6. One command per candidate.**

    python notes/f8_build.py --keep .20 --keep-rule 0.20,0.17,0.14 --out out/f8_R1     # main candidate
    python notes/f8_build.py --keep .20 --keep-rule 0.20,0.19,0.16 --out out/f8_R0     # conservative
    python notes/f8_build.py --keep .20 --keep-rule 0.20,0.16,0.12 --out out/f8_R2     # aggressive
    python notes/f8_build.py --ref758 --out out/f8_ref758                              # 758 itself, for the control
    python notes/f8_build.py --keep .20 --notes 256 --out out/f8_k20_n256 --assets /path/to/758/assets.pt

It prints the 758 sha check, the candidate sha, the diff against #758's source, and (with `--assets`) whether the
assets file is #758's. Builds so far: `out/f8_len_demo/compress.py` `763a5bcf5aec...` (keep rule), `.20/N=0` without
the rule `7385532470df...`, `.20/N=256` `d3d46486530d...`, `.16/N=256` `5b42161fb207...`.

**7. Still blocked on assets.pt**, and now one script runs the whole sequence: `notes/f8_finalize.sh <assets.pt>`
verifies the sha (190b6691..., 100 763 271 B), copies the file next to R0/R1/R2 and writes `SHA256SUMS`; the GPU half,
`./x gpu --time 00:06:00 -- bash kvhack/notes/f8_finalize.sh --gpu --assets <path on the node>`, builds #758's source
and a constant-rule candidate, checks they write the same bytes at 4k and 16k, then round-trips each candidate
(compress -> torch.save -> decompress) at 4k and 16k checking cache length n, the mask, finite values and the seconds.
`--upload` is the one-time chunked copy if the file is only on this machine. Verdict goes to `out/f8_finalize.json`.
