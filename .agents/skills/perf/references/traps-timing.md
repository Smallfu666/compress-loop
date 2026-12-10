# Traps: measurement contamination

- **Windows in a timing A/B use distinct inputs, or the report says the reuse is on purpose; profiled requests go
  after all measured ones** (2026-11-12): one input set reused across windows let a cache skip a stage from window 2,
  so the step coincided with three events and the run had to be repeated.
- **Never run two jobs at once on one shared cache directory** (2026-10-13): the second job's tables were written
  during the first job's measurement and the checker scored a false positive. Give each concurrent job its own
  directory, or scope the check to its own key.
- **Derive a local server's port from the job id and assert the listening PID is yours** (2026-11-11): two servers on
  bases 200 apart collided, and a SIGTERM to the wrapper left the python process listening for the next job's client.
  READY after 1 s is the symptom: check the PID before measuring.
- **Assert every setting the arm relies on, printed from the run itself** (2026-11-20): a smoke must take every path
  the real run takes, and the parsed settings are the only proof of what actually ran.
- **Give the job enough CPUs** (2026-11-22): a job submitted without a CPU request got one, and loading took 268 s
  instead of 62.
