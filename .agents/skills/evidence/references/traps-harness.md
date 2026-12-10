# Traps: harness scripts, guards, log parsers, status files, scoring

## Parsers and classifiers

- **A pattern that passes its own selftest can still match the wrong line on a real log.** The unanchored `Xid` matched
  base64 PNG lines a failing test prints; `CUDA not available` matched the `skipif` decorator echoed with the test
  source; a first-exception parser took another process's line; a `+TRACEBACK` flag fired on teardown tracebacks.
  Anchor each pattern to the process's own error lines, test every grep on real output, and commit a mutation the
  selftest must catch.
- **`splitlines()` also splits on `\r`**, so a window taken that way is shifted from the `wc -l` marks. Split on `\n`.
- **A regex frozen from one machine's log wording could not establish another's.** Test the pattern on every log you
  will score, and test the whole scorer against a recorded real output or the real tool before freezing a criterion
  (2026-10-22, 2026-11-20): synthetic inputs gave wrong verdicts, a raw few-shot prompt gave 72% empty answers, and a
  mock missed hashed JIT names and a stale gauge.

## Status files and markers

- **Two concurrent arms appending to one status file lost a line** (2026-09-18): both finished in the same second, each
  did `echo … >> status.txt`, and the classifier read one arm as "no status line". Write one file per arm and merge at
  a serial point, or `flock`, then selftest two arms in parallel.
- **A classifier called before the EXIT trap writes the marker reads "marker absent"**: run it from the trap, after.
- **A smoke must take every path the real run takes** (2026-12-01): a gate matching one log line closed a whole lane,
  and a one-worker smoke missed a rule only the two-worker log printed.

## Guards

- **A freeze/compare pair must round-trip once in a sandbox**: write, read, compare → PASS, and each clause disturbed
  alone → FAIL. A missing newline glued the hash to the command line and the compare reported a false mismatch.
- **`exec "$@"` cannot run a shell function**: run steps as `( cd "$DIR" && "$@" )` and selftest with a function.
- **Check the file, not the exit code.** `git apply` reported clean and landed in the wrong cell; a patch that wrote
  nothing passed `bash -n` and `shellcheck`.
