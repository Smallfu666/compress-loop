# f8_len_demo: #758's codec with keep as a function of the context length

`compress.py` sha256 `763a5bcf5aec83c502124397245f76e832703b8b61fe8d8dadcdb797507b3261` (85 480 B), built by
`kvhack/notes/f8_build.py --keep .20 --keep-rule 0.2,0.18,0.14`.

It is #758's c29_pass3 source (rebuilt from `43574eba6f36`, sha `2b3e83b3553c...`) with **10 changed lines**:

- `self.keep_rule = (0.2, 0.18, 0.14)` next to the keep literal (+1)
- the one line in `_select` that turns keep into a slot count now reads `self._keep_at(nbody + nsink)` (1 changed)
- `_keep_at` appended to the class (+7): three anchors at 4k/8k/16k, linear in log2(n), clamped at both ends

`assets.pt` must be **#758's file** (sha `190b6691ecfc2d148e86839a6c20dea3e2828d3f422a9ff3a0264593b448c0a8`,
100 763 271 B); it is not in git and not in this directory.

Checked without assets (`kvhack/notes/f8_check.py --notes 0`, CHECK OK): all 1770 lines of #758's source survive in
order, `_select` differs by exactly the one slot-count line, `decompress` never reads the rule, and with the constant
rule `0.2,0.2,0.2` the slot count and the mask are identical to #758 at every n from 512 to 32768. The byte-identity
of the coded object needs assets.pt: `kvhack/notes/f8_control.py --a <758>/compress.py --b compress.py`.
