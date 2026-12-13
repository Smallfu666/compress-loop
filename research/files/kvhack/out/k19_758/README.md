# keep .19 on 758's codec (#145)

- `compress.py`, sha256 `9a8c2f466c69f76b3ffc4e79420aa271fcd539c2b482e3a57436489dc571bd23`.
  - It is 758's c29_pass3 source rebuilt from commit 43574eba6f36. That rebuild reproduces 758's sha `2b3e83b3553c…` exactly.
  - Only `KVH_KEEP` changes, from 0.2 to 0.19: one line differs from 758.
- `assets.pt` must be **758's file**, sha256 `190b6691ecfc2d148e86839a6c20dea3e2828d3f422a9ff3a0264593b448c0a8` (100,763,271 B). It is not in git.
- `rebuild19.py` regenerates both files from the c29 sources (`git show 43574eba6f36:kvhack/{tools/pack_v10.py,solutions/v10.py,solutions/tcoder.py}` into `c29src/`).
- **Evidence** (#145 screen, 37 items): 5 of the 7 keep .16 losses are recovered; 0 of 30 controls are lost; −4.6 % bytes against keep .20, so about 75× against 758's 71.6×.
- **Risk:** 687 (keep .18, same codec) scored P 92.55 on the board.
