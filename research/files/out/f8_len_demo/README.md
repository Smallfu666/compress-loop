# f8_len_demo: #758's codec with keep as a function of the context length

`compress.py` sha256 `54000260df2c80cb7a21d826f55c1689e856a018ae42eb3d07796d2e472dc62f` (85 494 B), built by
`kvhack/notes/f8_build.py --keep .20 --keep-rule 0.20,0.18,0.14`.

It is #758's c29_pass3 source (rebuilt from `43574eba6f36`, sha `2b3e83b3553c...`) with **9 changed lines**:

- `self.keep_rule = (0.2, 0.18, 0.14)` next to the keep literal (+1)
- the one line in `_select` that turns keep into a slot count now reads `self._keep_at(nbody + nsink)` (1 changed)
- `_keep_at` appended to the class (+6): keep at 4096/8192/16384 tokens, piecewise linear in n, held at the end values (F10's formula)

`assets.pt` must be **#758's file** (sha `190b6691ecfc2d148e86839a6c20dea3e2828d3f422a9ff3a0264593b448c0a8`,
100 763 271 B); it is not in git and not in this directory.

Checked without assets (`kvhack/notes/f8_check.py --notes 0`, CHECK OK): all 1770 lines of #758's source survive in
order, `_select` differs by exactly the one slot-count line, `decompress` never reads the rule, and with the constant
rule `0.2,0.2,0.2` the slot count and the mask are identical to #758 at every n from 512 to 32768. The byte-identity
of the coded object needs assets.pt: `kvhack/notes/f8_control.py --a <758>/compress.py --b compress.py`.
