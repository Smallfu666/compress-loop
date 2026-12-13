# Handover: three candidates on top of #758, to be verified where `assets.pt` lives

You are reading a handover from the team that produced these candidates. You have never seen our session, so
everything you need is here. Read §1 and §6 first; the rest is detail.

**Why this is in your hands.** Every candidate here is a small diff against the source of submission **#758**, and it
can only be verified or submitted next to **#758's original `assets.pt`** (sha256 `190b6691ecfc2d14…`, 100,763,271
bytes). That file is on your machines, not ours, and cannot be transferred. So we ship the codec sources plus one
acceptance script, and you run them where the assets are.

---

## 1. What we need from you

Three steps, about 15 minutes of machine time.

1. **Check the assets.** You need `#758`'s `assets.pt`. `verify.py` refuses to run on any other file unless you
   explicitly override it, because every number below would otherwise describe a different codec.
2. **Run `verify.py` three times** — once per candidate — on lengths `1000,4096,4097,8192,12345,16384`:
   ```bash
   python verify.py --assets <path/to/758/assets.pt> \
       --ref  ref758/compress.py --cand B64/compress.py   --expect lossless --out b64.json
   python verify.py --assets <path/to/758/assets.pt> \
       --ref  ref758/compress.py --cand L8/compress.py    --expect lossy    --out l8.json
   python verify.py --assets <path/to/758/assets.pt> \
       --ref  ref758/compress.py --cand L8B64/compress.py --expect lossy    --out l8b64.json
   ```
   Add `--prefill harness` (default when `kvhack/harness.py` is found) to take the prefill from your dev items, or
   `--prefill text --text <file>` / `--prefill random`. If your dev data is not where the harness expects it, pass
   `--data <dir>`.
3. **Report back in the format of §7.** The JSON files are the report; you do not need to interpret them.

Do **not** edit the three `compress.py` files. They are frozen; their sha256 is in §3 and in `SHA256SUMS`. A changed
byte invalidates every measurement we made and every number we quote.

**Do not submit anything yet.** Submission slots are shared by the whole team and coordinated in **issue #16**
(slot 2 is for candidates from our side, slot 3 is Vanisherzd's). Say in that issue what you measured and which
candidate you propose to send; the person who submits decides, and only a person submits.

---

## 2. The frontier this is built on

`#758` is our current best submission: **71.61×** at **P = 97.82**. It compresses the prefill KV cache by keeping
20 % of slots per layer (selected by a KVzap linear scorer), dropping RoPE, projecting kept rows onto a fitted
per-head basis, quantising at a fixed step, and entropy-coding with rANS. Everything fixed — the scorer, the basis,
the predictor weights — lives in one `assets.pt` of 100,763,271 bytes. The judge allows exactly one assets file and
does not count it in the ratio, but it may not contain dev or evaluation data.

The judge is deterministic, 60 seconds per question including prefill and decode; the current per-question maximum is
about 34 s. `compress()` may run the model; `decompress()` may not.

`ref758/compress.py` in this directory is our rebuild of that exact source (sha256 `2b3e83b3553c…`). It is here so
you can diff and so `verify.py` has a reference arm; it is byte-identical to what we shipped as #758.

---

## 3. The three candidates

| dir | what it is | kind | sha256 (first 12) | expected ratio | expected P |
|---|---|---|---|---|---|
| `B64/` | bigger, finer entropy-context table + tail split | **lossless** | `680827ebe813` | ≈ 72.5× | same as #758 |
| `L8/` | keep fraction varies with prefill length | lossy | `849c4eba9c1e` | ≈ 74.9× | unknown, see §5 |
| `L8B64/` | both diffs stacked | lossy | `abc93c3aeece` | ≈ 75.9× | unknown, see §5 |

Full sha256:

```
2b3e83b3553c8ba5e1f1d00f39c885fa5b840e909df4298da06793a14856b5a6  ref758/compress.py
849c4eba9c1e1afc5b3d638e6a89b99ccf2542e3d852be32fe308bd42c01717a  L8/compress.py
680827ebe8133eefb0f601fb8f1521e505b7f64414db92fd7fc34638b244540c  B64/compress.py
abc93c3aeece25b89c67dc4016363b160783be3a77392042c0964cef5643371d  L8B64/compress.py
```

Ratios are `71.61 ×` (ref bytes / candidate bytes) using the byte savings we measured; the expected P column is the
whole point of the verification.

### 3.1 `B64` — lossless, the safe one

Changes `#758`'s rANS context table from 16 to 64 prediction buckets at double resolution, and gives body rows and
tail rows separate table rows. The table is fitted on the item and travels in the archive (zlib'd), so **no assets
change** is needed. It only chooses which rANS row a symbol is coded in; the symbol stream and every reconstruction
are untouched, so the decode must be bit-identical by construction.

Measured: 1.24 % fewer archive bytes at 4k, 1.30 % at a 4k window of a 16k item, 1.34 % at 16k, with decoded K/V/mask
bit-identical to unpatched code at every length tried. Cost: +0.8 to +1.8 s per item on CPU (8 threads) at 16k, and
the decoder's lookup table grows from 13 MB to 105 MB.

The caveat is the size, not the sign: that saving was measured with a **stand-in predictor** refitted on the two
captures we had, not with #758's own predictor. In an entropy harness the same change nets between −0.44 % and
−1.81 % of payload depending on predictor quality. **The number we need from you is the one `verify.py` prints with
the real assets.**

```diff
--- a/compress.py
+++ b/compress.py
@@ -216,10 +216,10 @@
 SINK = 4  # first tokens: v8's 4-bit row quantiser, outside the transform
 TAIL = int('128')  # last tokens: always kept, coded with a smaller step
 NGRP = 50  # 25 groups per vector kind: clamp(bin, -4, 20) + 4, plus 25 for V
-CTX_U_BUCKETS = int('16')
+CTX_U_BUCKETS = int('64')
 CTX_SCALE_BUCKETS = int('1')
 CTX_BUCKETS = CTX_U_BUCKETS * CTX_SCALE_BUCKETS
-CTX_GROUPS = NGRP * CTX_BUCKETS
+CTX_GROUPS = 2 * NGRP * CTX_BUCKETS  # body rows and tail rows own separate tables
 CTX_726 = (False, 8, 1)  # previous layer, prediction buckets, scale buckets
 CTX_ALPHA = 31  # 63 signed symbols and one int16 escape
 CTX_SYMBOLS = 2 * CTX_ALPHA + 2
@@ -495,7 +495,7 @@
         tables = torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(blob.device)
         if obj.get("pred") == "ctx":
             _, u_buckets, scale_buckets = obj.get("ctx_spec", CTX_726)
-            groups = NGRP * u_buckets * scale_buckets
+            groups = 2 * NGRP * u_buckets * scale_buckets
             end = groups * 4
             rans["sizes"] = tables[:end].view(torch.int32)
             if tables.numel() > end:
@@ -574,7 +574,7 @@
 
 def _ctx_bucket(u):
     center = CTX_U_BUCKETS // 2
-    resolution = 2 if CTX_U_BUCKETS == 8 else 4
+    resolution = 2 if CTX_U_BUCKETS == 8 else (8 if CTX_U_BUCKETS == 64 else 4)
     return (resolution * u).round().clamp_(1 - center, center - 1).short() + center
 
 
@@ -977,7 +977,7 @@
             if self.ctx_pred:
                 policy = 'archive'
                 self.ctx_spec = (self.pred["previous"], CTX_U_BUCKETS, CTX_SCALE_BUCKETS)
-                if (self.pred["order"] != "VK" or CTX_U_BUCKETS not in (8, 16, 32)
+                if (self.pred["order"] != "VK" or CTX_U_BUCKETS not in (8, 16, 32, 64)
                         or CTX_SCALE_BUCKETS not in (1, 2, 4)):
                     raise ValueError("invalid ctx predictor order or bucket count")
                 if CTX_SCALE_BUCKETS > 1 and "ctx_scale" not in self.pred:
@@ -1313,7 +1313,7 @@
                 body_group = torch.where(rec["high"][a:m, None], rec["gh"][h], body_group)
             body_rows = m - a
             ids[:body_rows] += body_group.short() * CTX_BUCKETS
-            ids[body_rows:] += rec["gt"][h].short() * CTX_BUCKETS
+            ids[body_rows:] += (rec["gt"][h].short() + NGRP) * CTX_BUCKETS
             for part, gap in _ctx_passes(self.ctx_passes):
                 if gap:
                     weights = self._pred["ctx_temporal"][l, j, h, gap - 1]
```

### 3.2 `L8` — lossy, the one that has to be judged on P

Changes the keep fraction from a constant 0.20 to a function of prefill length: 0.20 at 4096 tokens, 0.17 at 8192,
0.20 at 16384, linear in between, flat outside. Nine changed lines: one constant, one call site, one method.

```diff
--- a/compress.py
+++ b/compress.py
@@ -924,6 +924,7 @@
             raise ValueError("KVH_SCORE must be kvzap, kvzip, kvzip+ or union")
         self.model, self.tok = model, tokenizer
         self.keep = float('0.2')
+        self.keep_rule = (0.2, 0.17, 0.20)
         self.step = (float('1.6'), float('1.5'))
         self.tailstep = float('0.5')
         tiers = ''
@@ -1127,7 +1128,7 @@
         # layer: one budget for (layer, token), the score being the strongest head's, so a whole layer keeps a token.
         flat = body.reshape(-1) if self.unit == "head" else body.amax(1).reshape(-1)
         total = flat.numel()
-        m = min(total, max(int(round(self.keep * total)), (L * H if self.unit == "head" else L) * ntail))
+        m = min(total, max(int(round(self._keep_at(nbody + nsink) * total)), (L * H if self.unit == "head" else L) * ntail))
         keep = torch.zeros(total, dtype=torch.bool, device=dev)
         keep[flat.argsort(descending=True)[:m]] = True
         return keep.view(L, H, nbody) if self.unit == "head" else keep.view(L, nbody)
@@ -1767,3 +1768,9 @@
             checked = [t.numel() if t is not None and t.dtype == torch.int8 else 0 for t in norm]
             print(f"v10 norm_zero_kv={zero_rows.tolist()} norm_checked_kv={checked}")
         return out
+
+    def _keep_at(self, n):
+        a, b, c = self.keep_rule          # keep at 4096, 8192 and 16384 tokens; linear in n, held at the ends
+        if n <= 4096: return a
+        if n >= 16384: return c
+        return a + (b - a) * (n - 4096) / (8192 - 4096) if n <= 8192 else b + (c - b) * (n - 8192) / (16384 - 8192)
```

It is lossy: the mask differs from #758's, so the decoded K/V are not bit-identical and the archive bytes alone do not
tell you whether P holds. A round-trip pass means the file runs; nothing more.

### 3.3 `L8B64` — the stack

Both diffs applied to the same source, nothing else. Below 4096 tokens the length rule is flat at 0.20, so this is
byte-for-byte `B64` there; the two changes touch disjoint code (`_select`/`_keep_at` vs the ctx table), so the stack is
additive by construction. Its value is B64's saving on top of L8's.

```diff
--- a/compress.py
+++ b/compress.py
@@ -216,10 +216,10 @@
 SINK = 4  # first tokens: v8's 4-bit row quantiser, outside the transform
 TAIL = int('128')  # last tokens: always kept, coded with a smaller step
 NGRP = 50  # 25 groups per vector kind: clamp(bin, -4, 20) + 4, plus 25 for V
-CTX_U_BUCKETS = int('16')
+CTX_U_BUCKETS = int('64')
 CTX_SCALE_BUCKETS = int('1')
 CTX_BUCKETS = CTX_U_BUCKETS * CTX_SCALE_BUCKETS
-CTX_GROUPS = NGRP * CTX_BUCKETS
+CTX_GROUPS = 2 * NGRP * CTX_BUCKETS  # body rows and tail rows own separate tables
 CTX_726 = (False, 8, 1)  # previous layer, prediction buckets, scale buckets
 CTX_ALPHA = 31  # 63 signed symbols and one int16 escape
 CTX_SYMBOLS = 2 * CTX_ALPHA + 2
@@ -495,7 +495,7 @@
         tables = torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(blob.device)
         if obj.get("pred") == "ctx":
             _, u_buckets, scale_buckets = obj.get("ctx_spec", CTX_726)
-            groups = NGRP * u_buckets * scale_buckets
+            groups = 2 * NGRP * u_buckets * scale_buckets
             end = groups * 4
             rans["sizes"] = tables[:end].view(torch.int32)
             if tables.numel() > end:
@@ -574,7 +574,7 @@
 
 def _ctx_bucket(u):
     center = CTX_U_BUCKETS // 2
-    resolution = 2 if CTX_U_BUCKETS == 8 else 4
+    resolution = 2 if CTX_U_BUCKETS == 8 else (8 if CTX_U_BUCKETS == 64 else 4)
     return (resolution * u).round().clamp_(1 - center, center - 1).short() + center
 
 
@@ -924,6 +924,7 @@
             raise ValueError("KVH_SCORE must be kvzap, kvzip, kvzip+ or union")
         self.model, self.tok = model, tokenizer
         self.keep = float('0.2')
+        self.keep_rule = (0.2, 0.17, 0.20)
         self.step = (float('1.6'), float('1.5'))
         self.tailstep = float('0.5')
         tiers = ''
@@ -977,7 +978,7 @@
             if self.ctx_pred:
                 policy = 'archive'
                 self.ctx_spec = (self.pred["previous"], CTX_U_BUCKETS, CTX_SCALE_BUCKETS)
-                if (self.pred["order"] != "VK" or CTX_U_BUCKETS not in (8, 16, 32)
+                if (self.pred["order"] != "VK" or CTX_U_BUCKETS not in (8, 16, 32, 64)
                         or CTX_SCALE_BUCKETS not in (1, 2, 4)):
                     raise ValueError("invalid ctx predictor order or bucket count")
                 if CTX_SCALE_BUCKETS > 1 and "ctx_scale" not in self.pred:
@@ -1127,7 +1128,7 @@
         # layer: one budget for (layer, token), the score being the strongest head's, so a whole layer keeps a token.
         flat = body.reshape(-1) if self.unit == "head" else body.amax(1).reshape(-1)
         total = flat.numel()
-        m = min(total, max(int(round(self.keep * total)), (L * H if self.unit == "head" else L) * ntail))
+        m = min(total, max(int(round(self._keep_at(nbody + nsink) * total)), (L * H if self.unit == "head" else L) * ntail))
         keep = torch.zeros(total, dtype=torch.bool, device=dev)
         keep[flat.argsort(descending=True)[:m]] = True
         return keep.view(L, H, nbody) if self.unit == "head" else keep.view(L, nbody)
@@ -1313,7 +1314,7 @@
                 body_group = torch.where(rec["high"][a:m, None], rec["gh"][h], body_group)
             body_rows = m - a
             ids[:body_rows] += body_group.short() * CTX_BUCKETS
-            ids[body_rows:] += rec["gt"][h].short() * CTX_BUCKETS
+            ids[body_rows:] += (rec["gt"][h].short() + NGRP) * CTX_BUCKETS
             for part, gap in _ctx_passes(self.ctx_passes):
                 if gap:
                     weights = self._pred["ctx_temporal"][l, j, h, gap - 1]
@@ -1767,3 +1768,9 @@
             checked = [t.numel() if t is not None and t.dtype == torch.int8 else 0 for t in norm]
             print(f"v10 norm_zero_kv={zero_rows.tolist()} norm_checked_kv={checked}")
         return out
+
+    def _keep_at(self, n):
+        a, b, c = self.keep_rule          # keep at 4096, 8192 and 16384 tokens; linear in n, held at the ends
+        if n <= 4096: return a
+        if n >= 16384: return c
+        return a + (b - a) * (n - 4096) / (8192 - 4096) if n <= 8192 else b + (c - b) * (n - 8192) / (16384 - 8192)
```

---

## 4. What we have measured, and what we have not

Read this before you believe any number. We had no access to `assets.pt`, so **no candidate has ever been run with
#758's real assets, and no candidate has a measured P.**

**L8, lossy.** On a fixed 129-item dev panel (78 RULER, 24 MRCR, 27 LongBench), scored per item against a constant
keep of .20 on the same panel: RULER 1 win / 1 loss, MRCR 0 / 0, LongBench 1 win / 0 loss, bytes 0.956 of the
reference. The same panel with a constant .19 gave RULER 0 wins / 4 losses. Separately, the official record says the
keep axis costs roughly **0.2–0.5 P per 1 % of bytes saved** (#687 with a constant .18: −10 % bytes, −5.3 P). L8
saves 4.4 % of bytes against #758's 2.8 P margin, so **we estimate roughly a 45 % chance it passes**. That is a
guess with a wide error bar, not a measurement.

**B64, lossless.** Bit-identical decode on three captured items (4k, a 4k window of a 16k item, 16k), 1.24–1.34 %
fewer bytes, with the stand-in predictor described above. This proves the patch is correct against #758's *code*; it
does not prove the saving against #758's *assets*.

**Both.** No GPU timing at all: the added cost is a CPU measurement. The judge's 60 s per question has ~26 s of slack
at the current 34 s maximum, and the only new one-off cost is the 105 MB lookup table, but we have not measured it on
the judge's hardware.

**A warning from the official record.** #1335 and #985 differ from #758 only by a lossless side-stream container with
a size-dependent permutation switch, and the official result was 7.4 P lower. A change that is provably lossless at
the byte level can still cost P. That is why every candidate here must be round-tripped at boundary lengths
(`1000, 4097, 12345`) and not only at the three scored sizes, and why we ask for a bit-identity comparison rather
than a spot check.

---

## 5. What `verify.py` does

```
(a) assets gate     sha256 and byte size must be #758's, or it stops with an error and prints both.
(b) round trip      one captured prefill; ref and candidate each: compress -> torch.save -> load -> decompress.
(c) comparison      archive bytes each side and the ratio; bit-identity of K, V and mask layer by layer;
                    cache length, mask shape, kept count, finiteness; compress and decompress seconds.
(d) lengths         4096, 8192, 16384 plus the boundaries 1000, 4097, 12345 (defaults; --lengths overrides).
```

It loads each `compress.py` in a temporary directory with `assets.pt` symlinked beside it, because the module resolves
its assets relative to `__file__`. Your originals are never written to. It uses `torch` and `transformers` only — no
new dependency, nothing to install. It writes one JSON file and exits 0 on pass, 2 on fail.

`--prefill` chooses the prefill:

| value | needs | what it uses |
|---|---|---|
| `harness` (default if `kvhack/harness.py` is found) | the repo's harness + dev data | one dev item's context, tiled or truncated to each length |
| `text` | `--text FILE` | that file's tokens, tiled or truncated |
| `random` | nothing | seeded token ids |
| `synthetic` | nothing, no model | a seeded cache with the assets' shapes and a fixed stride score — plumbing tests only |

At the three scored lengths the prefill is the same content, so the byte comparison is like for like. One caveat we
know of: with `harness`/`random`/`text` the scorer is fed from hidden states captured during a plain prefill, which is
what the judge does during prefill, but we could not confirm the two paths produce identical scores without the
assets — if a `harness` run and a `synthetic` run disagree on bit-identity for `B64`, tell us, that is a bug in the
verification, not in the candidate.

### 5.1 `verify.py` has never run on real assets

We are stating this plainly: **`verify.py` has not been executed against #758's `assets.pt`.** What we did run, on a
CPU, no GPU, in seconds to a minute each:

* the assets gate: a wrong file is refused with both hashes printed;
* the full codec path — module load with a symlinked assets file, compress, `torch.save`, `torch.load`, decompress,
  bit comparison, timing, JSON, verdict — for all three candidates against `ref758/compress.py`, on a **stand-in
  assets file** (an 84 MB predictor refitted on our two captures) with a synthetic cache, at n = 256, 1000 and 4097;
* the results were consistent with the code: `B64` decoded bit-identically at every length and shrank the archive at
  n ≥ 1000 (+1.76 % at 1000 on that stand-in); at n = 256 the 6400-row table cost more than it saved, and the
  verdict correctly failed the run (`archive did not shrink`). `L8` was byte-identical to the reference at n = 1000,
  where the rule is flat, and differed at n = 4097 exactly as the rule intends: 9 fewer kept slots, 448 fewer bytes
  (0.004 %), 15 of 108 tensors off, reported as a per-layer mismatch (layer 0, `k`, max |diff| 0.31). `L8B64` at
  n = 1000 was byte-identical to `B64`.

Not exercised: the model prefill paths (`harness`, `text`, `random`), any GPU code path, and the assets gate on the
real file. Those are the parts most likely to need one small fix on your side; if something fails there, send us the
traceback and the command line rather than patching the candidates.

If `verify.py` fails for a reason you believe is environmental, run the same command with `--prefill synthetic` at
n = 1000: if that passes, the codec and the container are fine and the problem is the prefill wiring.

---

## 6. Decision rules

**`B64` — send if all three hold, otherwise do not send:**

1. decoded K, V and mask are **bit-identical** to `ref758` at **every** length, including 1000, 4097 and 12345;
2. the archive is **smaller** at every scored length (4096, 8192, 16384) — a growth at a boundary length is
   acceptable only if it is below a few hundred bytes and the scored lengths are all smaller;
3. compress + decompress costs **less than 1 s more per question** than `ref758`.

If (1) holds, the official P is identical to #758's by construction — a lossless container cannot change the score.
If (1) fails, **do not send it**, whatever the byte saving is: report which length, which layer, which field.

**`L8` and `L8B64` — a round-trip pass is necessary and not sufficient.** They change the mask, so they cannot be
bit-identical; `verify.py` only proves they run, decode to finite values, and return cache length n with a mask of the
right shape. The decision needs P from the panel or the official judge. If you have panel capacity, a per-item paired
comparison against `ref758` on the same items is what we would run; a single aggregate P is not enough to see a
one-item difference.

**Byte growth at short lengths is expected, not a bug.** The bigger table is a fixed cost (~740 KB raw, ~30 KB after
zlib) and at n = 1000 the payload is small. Do not reject `B64` for a boundary-length growth unless it also happens at
4096, 8192 and 16384.

**A worked boundary number.** On our stand-in assets, `L8` against the reference at n = 4097 kept 9 slots fewer of
236,909 (0.20078 → 0.20077) and wrote 448 bytes fewer. That is what the top of the length rule looks like: a rounding
change, not a behaviour change. Expect the same shape at 4097 on the real assets, and a real difference only from
8192 upward.

---

## 7. What we would like back

Per candidate, one JSON file from `verify.py` (`--out`) and four lines:

```
candidate:      B64 | L8 | L8B64
sha256 seen:    <the sha256 verify.py printed for --cand>
verdict:        send | do not send | needs P
the rule that  e.g. "bit-identical at all six lengths, saved 1.31-1.36%, added 0.7 s" /
decided it:    "not bit-identical at 4097: layer 12, mask, 3 positions"
```

Please also send, if you have them cheaply: the assets sha256 `verify.py` printed (so we know it was #758's), and for
`L8`/`L8B64` any panel P with the per-item win/loss counts against `ref758`. If a candidate is rejected, the failing
number is worth more to us than the verdict.

Then say in **issue #16** what you measured and which candidate you propose; the person who submits takes it from
there.

---

## 8. Provenance

| what | where it came from |
|---|---|
| `ref758/compress.py` | our rebuild of #758's source, sha256 `2b3e83b3553c…` |
| `L8/compress.py` | branch `search/f8-pack`, commit `3b513df` (file built at commit `8a7a192`'s tree) |
| `B64/compress.py` | branch `search/g3-tables`, commit `4f5441a` |
| `L8B64/compress.py` | branch `search/g3-tables`, working tree after `4f5441a` (not committed there; the stack of the two diffs above, and the sha is the authority) |
| `verify.py` | merged from our `f8_control.py`, `f8_check.py`, `g2_accept.py` and `g3_accept.py`; this file is the authority, not those |

If a candidate and its diff ever disagree, the sha256 in §3 wins and the diff is stale — tell us.

No token, account, project or cluster identifier is in this directory, and none should be added: the archive is
shared.
