# Where the time goes

Use when the score includes speed and you need the one change worth an A/B. The mechanics are BBuf's
`llm-torch-profiler-analysis` (kernel attribution, overlap and fusion tables), `llm-pipeline-analysis` (layer and
kernel timings) and `torch-profiler-layer-track` (layer guides); `model-compute-simulation` gives FLOPs and bytes.
This file is only the judgement: which evidence, in what shape, and what it may not say.

## Before capturing: choose the evidence

- A timeline question needs a trace; a single kernel's resource use needs counters, which serialise the stream and say
  nothing about overlap; a memory question is a calculation, not a capture. Write the question down first — "where does
  the step time go", "why is there a gap", "which worker waits" — then choose the evidence that answers it.

## Capture shape

- Capture the stages separately with sizes from the slow case, drop mixed steps using the per-stage markers, and
  **count the windows you actually got** — two windows are not a distribution.
- One output directory per capture, and a gate that the report holds the event types you asked for; a profiler that
  writes only on stop hangs a harness that waits before stopping it.
- **Never keep a profiler attached while timing.** Profile in a separate run, or take the profiled request after all
  measured ones: one profiled request left a server ~12.5 % slower for life. Profiled numbers stay out of timing tables.

## Interpret

- Kernel time can be waiting — a scheduling dependency, not work — so read every worker's trace before calling skew;
  counts are not time, and a table that excludes graph-internal kernels is not utilisation.
- Before calling a fusion or a caching win, read the dispatch source and check the upstream history.

## Bound it

Turn the finding into a ceiling for `.agents/skills/perf/SKILL.md`; below the bar, say so — that is a result.
