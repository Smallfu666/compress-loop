---
name: nano4
description: >
  The nano4 Slurm cluster for one person with their own project account: logging in once, partitions and billing, the
  repo's ./x gpu runner and X_EVAL_ON=nano4, the environment a job gets on /work, triaging a job that failed, hung,
  finished in seconds or stays PENDING, and hygiene. Use before any ./x gpu run, and when a job or a login misbehaves.
---

# nano4

Facts below carry the date they were observed. Your account, your caps, your jobs.

## 1. Access: one attempt, then a person

- `ssh nano4` with one persistent connection (ControlMaster); keep commands short, always `< /dev/null`, no
  interactive session. Probe once: `timeout 25 ssh -o BatchMode=yes nano4 echo ok < /dev/null`.
- `Permission denied (keyboard-interactive)` means the socket expired and MFA is needed: log in yourself, once — a
  retry loop once burned 50 min for nothing (~2026-08-27). `./x gpu` says the same: one try only.
- Silent hangs precede expiry: send ssh output to a file, not a pipe, and probe with `timeout -k 5 100` (2026-10-21).
- `scp` fails (sftp disabled), and bulk or binary data on ssh stdin kills the socket (2026-09-07). Send a file as a
  base64 argument and compare `sha256sum` at both ends; bring results back on stdout.
- A file over ~100 KB exceeds the argument limit: split the base64, append each part remotely, `sha256sum -c`. Chain
  deploy, check and `sbatch` with `&&`, never `;` — a `;` chain once submitted a job against an older manifest (2026-10-30).
- `slurmctld` can be down while `sacct` still answers (2026-10-22/23). Do not submit until `scontrol ping` says UP.

## 2. Partitions and billing

- H200 (x86_64, sm_90), 8 GPUs per node, 143,771 MiB each. From 2026-11-17: `dev` 16-32 GPUs / 1 h / 1 running + 1
  pending per user; `8gpus` 1-8 / 48 h; `16gpus` 9-16 / 48 h; `32gpus` 17-32 / 36 h; `64gpus` 33-64 / 36 h. Under 8
  GPUs goes to `8gpus`, not `dev`. Per GPU at most 12 CPUs and 200 GB RAM.
- GB200 (aarch64, sm_100), 4 GPUs per node, 189,471 MiB each: `gb200-dev` 1-2 / 2 h, `gb200-r1` 16-32 / 24 h,
  `gb200-r2` 32-72 / 12 h; 3-15 GB200 GPUs cannot be requested anywhere (2026-09-07) and `gb200-dev` allows 2 per
  project account (2026-10-21). Choose H200 unless you need sm_100.
- Billing is allocated GPU-seconds × rate: H200 60, GB200 100 SU per GPU-hour; CPUs, memory and hour rounding do not
  count (verified against `wallet`, 2026-10-18). `wallet` lags hours and can read 0 for 5-30 min, so budget from
  `sacct` `ElapsedRaw`: `SU = GPUs × seconds / 3600 × rate`, with margin only in `--time`.
- `/work` is billed daily (~0.07 SU/GB-day at the government-project rate; 500 GB ≈ 35 SU/day): delete weights when
  done. Quota with `hfsquota` on the login node, never `df`. Never delete `/work/$USER/.cache` wholesale — the HF token
  lives there (2026-10-19); delete named subdirectories.
- Check the queue before a submit: `sinfo -p <part>`, `squeue -p <part> -t PD`, `squeue --start`. Skip or resize when
  the wait looks over ~6 h.

## 3. ./x gpu, and the caps

- `./x gpu [--gpus N] [--time HH:MM:00] [--partition P] [--pull DIR] [--dry-run] -- <command...>` ships the committed
  HEAD, runs the command in a fresh copy, and pulls `out/` back. Default 1 GPU, 00:30:00, `8gpus`, results in
  `.runs/gpu-<jobid>/`; the log is `out/run.log`. The command must write its results under `out/`.
- Commit first: a dirty tracked tree is refused. `--dry-run` goes through the login, the upload and the caps, then
  stops before `sbatch`. `NANO4_WAIT_MIN` (default 600) is the wait budget.
- Exit 0 means the job finished with rc 0; 9 means your own caps refused it before submitting; 7 means it is still
  running and nothing was pulled — continue later with `./x gpu --resume <jobid>`.
- `X_EVAL_ON=nano4 ./x eval` runs `python task/eval.py --solution solution --split dev --out out/result.json` as the
  job (override the job with `X_GPU_ARGS`). Note it is `python`, not `uv run`: the job needs the dependencies from
  `NANO4_SETUP` or `NANO4_RUN`.
- Your caps live in `~/.config/compress-loop/nano4.env` (mode 600, never in the repo): `CAP_SU`, `PER_DAY_SU`,
  `PER_JOB_SU`, `PERIOD_START`, `NAME_PREFIX`. The worst case, GPUs × time limit × rate × tasks, is priced before the
  submit and refused if it breaks one; three submits of one job name per day, then it asks you to find out why it fails.
- The job writes `marker.json` from its EXIT trap, `rc_main.txt` and `out/run.log`; the verdict comes from those files,
  never from `sacct` State — `sacct` once said COMPLETED 0:0 while three of four arms had failed (2026-10-20). A
  finished job's remote directory is removed; a failed one is kept so you can look.

## 4. Inside the job

- The job starts with `HF_HOME`, `XDG_CACHE_HOME` and `PIP_CACHE_DIR` under `/work/$USER/.cache`,
  `TMPDIR=/work/$USER/tmp/$SLURM_JOB_ID`, and `PYTHONNOUSERSITE=1`. Keep weights and caches on `/work`, never `$HOME`.
- Apptainer does not bind `/work` by default (2026-11-04): pass `--bind /work/$USER:/work/$USER` and assert the module
  path. It mounts `$HOME`; pass `--env PYTHONNOUSERSITE=1` (2026-08-28: `~/.local` packages shadowed the image's and
  killed five arms). `HOME` cannot be set with `--env`; use `--home`.
- H200 nodes run strict overcommit (`CommitLimit` ≈ 1.68 TB): compare ranks × checkpoint bytes with it (2026-10-15).
- First steps, seconds cheap: `command -v` every tool; GPU count equals the allocation (2026-10-14); a real CUDA
  context. Log the raw `nvidia-smi` output and fail only on a successful reading (2026-10-23). Time that gate: a node
  ~9× slower voided an 8 GPU-h job (2026-10-15).
- Whole minutes in `--time` (Slurm rounds seconds up), absolute paths (`$(dirname "$0")` is Slurm's spool copy), and
  `--mem` always — without it the job asks for the whole node and looks queued (2026-09-15).
- Waiting: never idle-wait in an agent turn (the prompt cache expires after 5 min); one background wait, `sacct` every
  ≥5 min, never a `squeue`/`watch` loop. On ssh rc 255 or `Permission denied`, stop and say so.

## 5. Triage and hygiene

- `sacct -j <id> -o JobID,State,ExitCode,ElapsedRaw,NodeList -P` first (`seff` is broken here).
- `FAILED 0:53`, elapsed 0, no `.out`: node fault before the script ran — re-run once, then stop. `Killed` with rc 137
  on the login node is the 20 GiB per-user cap (2026-10-21). `Cannot allocate memory` at model load is overcommit.
  Triton/Inductor `CUDA driver error: file not found`: node-local `TRITON_CACHE_DIR`/`TORCHINDUCTOR_CACHE_DIR`, once.
- Infra VOID: re-run once; twice means find the cause. Never resubmit a config whose deterministic failure you have
  seen, and never cancel a running job because the plan changed.
- Never `pkill -f` or `killall` by pattern — it killed other sessions' wait loops and the ssh shell itself
  (2026-10-21). Stop only PIDs you recorded. The account is shared: never touch a job, file or config you did not create.
- No real username, account ID, node hostname or someone else's job ID in any repo file, commit or note; use `<USER>`,
  `<PROJECT_ACCOUNT>` and your own job IDs. `./x gpu` already redacts both from its output.
