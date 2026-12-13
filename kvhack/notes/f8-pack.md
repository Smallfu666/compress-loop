# F8 PACK: a candidate that is #758's source plus F2's notes, and nothing else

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
c29 context-predictor tables (`KVH_PRED=ctx KVH_CTX_TABLES=archive KVH_PACK2=1`, which is why it is 100 MB). The c29
build path (`tools/loop_c29.sh`) is `fit_pred.py --klt klt_v1.pt --kvzap assets_kvzap.pt --layers <mode>
--temporal-from <c25/c24 weights> --ctx-temporal linear --out temporal.pt`, then
`pack_v10.py --klt ... --kvzap ... --unit head --fit all --pred temporal.pt --out-dir ... KVH_PRED=ctx
KVH_CTX_TABLES=archive KVH_PACK2=1 KVH_CTX_BUCKETS=16 KVH_CTX_SCALE_BUCKETS=1 KVH_CTX_PASSES=3 KVH_KEEP=0.2 ...`.
**A rebuild would not be the same file**: the predictor is fitted (not derived) and `torch.save` bytes depend on the
tensor values, so a fresh fit gives a different sha, i.e. a different codec -- which is exactly the 7.4 P risk this
arm exists to avoid. The file has to come from whoever has it (controller asked in issue #16); this arm builds only
`compress.py` until it does.

**3. The patch.** `notes/f8_pack.py` lifts F2's mechanism out of their file *by name* (read only, never written):
`INSTRUCTS`, `PERIODS`, `cut_cycle`, and the methods `_note_rows`, `_with_notes`, `_select`, `compress`, plus the
state their `__init__` sets. It rewrites `super()._select(`/`super().compress(` into `self._select_plain(`/
`self._compress_plain(` and `v10.rope*`/`v10.TAIL`/`v10.SINK`/`DynamicCache()` into the single-file names. Against
#758's source the whole change is:

| edit | lines |
|---|---|
| `import sys` | +1 |
| `self._notes_init(model, tokenizer)` at the end of `__init__` | +1 |
| `_select` -> `_select_plain`, `compress` -> `_compress_plain` | 2 renamed |
| module block (instructions, `cut_cycle`, `_dynamic_cache`) before the class | +40 |
| methods (`_notes_init`, `_note_rows`, `_with_notes`, `_select`, `compress`) appended to the class | +117 |

`notes/f8_check.py` proves the shape of it without a model or assets: all 1771 lines of #758's source appear in the
candidate in the same order, the two renamed methods are byte-identical to #758's (`inspect.getsource`), the class
carries all seven members, and with `KVH_NOTES=0` `compress()` hands `_compress_plain()` **the same cache object**
(no copy, no edit) while `_select()` with no window returns exactly `_select_plain()`'s mask at keep .20 and .16, and
forces the window when one is set. `notes/f8_control.py` is the byte-identity test on a real prefill; it needs #758's
assets.pt and is the first thing to run when that file lands.

**4. One command per candidate.**

    python notes/f8_build.py --keep .20 --notes 0   --out out/f8_k20_n0
    python notes/f8_build.py --keep .20 --notes 256 --out out/f8_k20_n256 --assets /path/to/758/assets.pt

It prints the 758 sha check, the candidate sha, the diff against #758's source and, with `--assets`, whether the
assets file is #758's. Three builds at F2 `930823d`: `.20/N=0` `7385532470df...`, `.20/N=256` `d3d46486530d...`,
`.16/N=256` `5b42161fb207...`, each 165-167 changed lines against #758 (at .16 one extra line changes, the keep
literal -- the same single line Ivan's .19 build differs by).
