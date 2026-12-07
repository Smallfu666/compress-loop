# Task (practice): compress the KV cache

Replaced on 12/11 when the real problem is announced (skill `task-day`).

- **Input:** the KV cache a small model builds for a 256-token prefix, float32 array `[layer, 2 (key, value), head, token, channel]`.
- **You write** `solution/codec.py`: `encode(kv) -> bytes` and `decode(blob) -> kv` with the same shape.
- **Score, higher is better:** BF16 size of all caches / (compressed bytes + every non-`.py` file in `solution/`).
- **Valid only if:**
  - the model continues the text from the decoded cache with a finite mean NLL at most 0.01 worse than from the
    original, and no single text is more than 0.05 worse;
  - encode and decode each take at most 30 s per text;
  - the decoder returns finite values of the right shape;
  - the code in `solution/` is at most 200 kB.
- **Any shape, not only this one:** the tests marked `solution` in `tests/` roundtrip the same 5-d array at other
  layer, head, token and channel counts — down to `[1, 2, 1, 1, 1]` and up to the task's channel width — and `./x land`
  runs them on the merged tree before scoring. A codec that only works at `[28, 2, 8, 256, 128]` cannot land.
- **What counts as size:** only files a commit of `solution/` would carry. Files git ignores (`__pycache__/`,
  `.venv/`, `*.key`, …) are not counted and are not copied into the sandbox either, so `dev` and `gate` count the
  same files and a codec cannot read a table it does not pay for. `.py` files count only toward the 200 kB cap.
- **How it is run:** encode and decode are separate processes, each in a sandbox: its own fresh copy of `solution/`,
  an empty HOME and TMPDIR, reads only from the interpreter and that copy, writes only in its working directory, no
  sockets and no new processes. Decode starts with only the blob; the input file is deleted before it starts. Threads
  and torch are allowed inside the codec, and it inherits the thread limits of the shell that ran `./x`
  (`OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `NUMEXPR_NUM_THREADS`).
- **What the sandbox is worth:** it stops an eager agent, not native code written to evade it.
- **Device:** the judge runs on the device named in `task/task.json` (`cpu` here) and never picks CUDA by itself; naming
  a CUDA device on a machine without one is a judge error, not a score. The judge's `--device` (dev only) tries
  another device; the gate refuses `--device`, and the result's `device` is the one actually used.
- **Invalid results:** `failure` is `algorithmic` (a quality limit), `contract` (shape, NaN, size, a codec error, no
  output) or `resource` (timeout, out of memory), and `stage` says where (`size`, `encode`, `decode`, `quality`); both
  are null when the result is valid. A codec that breaks gives an invalid result; a judge that breaks exits non-zero.
- **Splits:** `dev` is yours to tune on, and `./x eval --items` prints its per-text values. `gate` is scored only by
  `./x land` and reports totals, not single texts.
- `min_gain` 0.5 %: a smaller improvement on `gate` does not land. **Repair:** if main itself fails the `solution`
  tests and your try passes them, it may land without `min_gain`, as long as it is valid and its `gate` score is at
  most `min_gain` below the best; its result file says `repair`.

Limits: one small model, 6 short texts per split. A good score here says little about other models.
