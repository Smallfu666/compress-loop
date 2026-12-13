# f8_R1: #758's codec, keep as a function of the context length — main candidate (R1)

`compress.py` sha256 `6b82ddc96bd4cf44b9fde2d536ae8eb0a3000e05abef1ef1027af5c7bfa1afcb` (85,494 B), built by

    python kvhack/notes/f8_build.py --keep .20 --keep-rule 0.20,0.17,0.14 --out out/f8_R1

It is #758's c29_pass3 source (rebuilt from `43574eba6f36`, sha `2b3e83b3553c...`) with **9 changed lines**
(8 added, 1 removed) and no other change:

- `self.keep_rule = (0.20,0.17,0.14)` next to the keep literal (+1)
- the one line in `_select` that turns keep into a slot count reads `self._keep_at(nbody + nsink)` (1 changed)
- `_keep_at` appended to the class (+6): keep at 4096 / 8192 / 16384 tokens, piecewise linear **in n**, held at the
  end values — F10's `keep_at` in `f10_lenkeep.py`, same formula and same order of operations, so the float and the
  slot count are the same number (`f8_check.py` compares the two implementations directly at ten lengths).

| prefilled n | keep | kept slots of L*H*nbody |
|---|---|---|
| 4096 | 0.2000 | 4,910 of 24,552 |
| 8192 | 0.1700 | 8,352 of 49,128 |
| 16384 | 0.1400 | 13,759 of 98,280 |

`assets.pt` must be **#758's file** (sha `190b6691ecfc2d148e86839a6c20dea3e2828d3f422a9ff3a0264593b448c0a8`,
100 763 271 B). It is not in git; `kvhack/notes/f8_finalize.sh <assets.pt>` copies it here and writes `SHA256SUMS`.

Checked without assets (`kvhack/notes/f8_check.py`): all 1770 lines of #758's source survive in order, `_select`
differs by exactly the one slot-count line, `decompress` never reads the rule, a constant rule reproduces #758's
count and mask at every n, and this triple matches F10's `keep_at` exactly at every n tested.
