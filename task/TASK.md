# Task (practice): compress the KV cache

Replaced on 12/11 when the real problem is announced (skill `task-day`).

- **Input:** the KV cache a small model builds for a 256-token prefix, float32 array `[layer, 2 (key, value), head, token, channel]`.
- **You write** `solution/codec.py`: `encode(kv) -> bytes` and `decode(blob) -> kv` with the same shape.
- **Score, higher is better:** BF16 size of all caches / (compressed bytes + every non-`.py` file in `solution/`).
- **Valid only if:**
  - the model continues the text from the decoded cache with a mean NLL at most 0.01 worse than from the original,
    and no single text is more than 0.05 worse;
  - encode and decode each take at most 30 s per text;
  - the decoder returns finite values of the right shape;
  - the code in `solution/` is at most 200 kB.
- **How it is run:** encode and decode are separate processes, each in a sandbox: its own fresh copy of `solution/`,
  an empty HOME and TMPDIR, reads only from the interpreter and that copy, writes only in its working directory, no
  sockets and no new processes. Decode starts with only the blob; the input file is deleted before it starts.
- **What the sandbox is worth:** it stops an eager agent, not native code written to evade it.
- **Splits:** `dev` is yours to tune on. `gate` is scored only by `./x land` and reports totals, not single texts.
- `min_gain` 0.5 %: a smaller improvement on `gate` does not land.

Limits: one small model, 6 short texts per split. A good score here says little about other models.
