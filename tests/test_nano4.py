"""gpu.sh end to end against a fake cluster: ssh runs locally, sbatch runs the job at once."""
import datetime as dt
import json
import os
import pathlib
import shutil
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not shutil.which("sha256sum") or os.uname().sysname != "Linux", reason="needs GNU tools")


@pytest.fixture
def cluster(tmp_path):
    work, bin_ = tmp_path / "work", tmp_path / "bin"
    bin_.mkdir()
    stubs = {
        "ssh": 'for c; do :; done\n[ -n "${FAKE_BANNER:-}" ] && printf \'%s\\n\' "$FAKE_BANNER"\n'
               'case "${FAKE_SSH_FAIL:-}" in\n'
               '  pull) case "$c" in *"tar czf"*) echo "tar: out: Cannot open" >&2; exit 1;; esac ;;\n'
               'esac\n'
               'exec bash -c "${c//\\/work\\//$FAKE_WORK/}"',
        "sbatch": 'for s; do :; done\n'
                  'if [ -n "${FAKE_SBATCH_FAIL:-}" ]; then echo "$FAKE_SBATCH_FAIL" >&2; exit 1; fi\n'
                  'sed -i "s#/work/#$FAKE_WORK/#g" "$s"\n'
                  'echo "$@" > "$FAKE_WORK/args"\n'
                  'SLURM_JOB_ID=4242 bash "$s" >/dev/null 2>&1\necho 4242',
        "sacct": 'if [ -n "${FAKE_SACCT_OUT:-}" ]; then printf \'%s\\n\' "$FAKE_SACCT_OUT"; exit "${FAKE_SACCT_RC:-0}"; fi\n'
                 'case "$*" in\n'
                 '  *-S*) echo "4242|cl-x|COMPLETED|8gpus|60|30|gres/gpu=1|gres/gpu=1|2026-12-01T10:00:00"; exit 0;;\n'
                 '  *-j*JobID,State*) echo "4242|${FAKE_STATE:-COMPLETED}";;\n'
                 '  *-j*) echo "${FAKE_STATE:-COMPLETED}|1|30";;\n'
                 'esac',
        "nvidia-smi": 'echo "GPU 0: fake"',
        "squeue": 'printf "%s" "${FAKE_SQUEUE:-}"',
    }
    for n, body in stubs.items():
        (bin_ / n).write_text("#!/bin/bash\n" + body + "\n")
        (bin_ / n).chmod(0o755)
    work.mkdir()
    conf = tmp_path / "nano4.env"
    conf.write_text("NANO4_ACCOUNT=acct-x\nNAME_PREFIX=cl-\nCAP_SU=100\nPER_DAY_SU=100\nPER_JOB_SU=40\n"
                    "PERIOD_START=2026-12-01T00:00:00\nNANO4_SETUP='export GREETING=hi'\n")
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", repo], check=True)
    (repo / "hello.txt").write_text("from HEAD")
    subprocess.run("git add . && git -c user.name=t -c user.email=t@t commit -qm x", cwd=repo, shell=True, check=True)
    base = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "FAKE_WORK": str(work), "FAKE_BANNER": "login banner",
            "NANO4_CONF": str(conf), "NANO4_STATE": str(tmp_path / "state"), "USER": "someone"}

    def gpu(*args, **env):
        cwd = env.pop("cwd", repo)
        return subprocess.run(["bash", ROOT / "tools/nano4/gpu.sh", *args], cwd=cwd, env={**base, **env},
                              text=True, capture_output=True)

    return gpu, tmp_path


def remote_dirs(tmp):
    return [p for p in (tmp / "work/someone/compress-loop").glob("*") if p.is_dir()]


def test_ships_head_runs_and_pulls(cluster):
    gpu, tmp = cluster
    p = gpu("--pull", str(tmp / "got"), "--", "bash", "-c", 'echo "$GREETING $(cat hello.txt)" > out/r.txt')
    assert p.returncode == 0, p.stdout + p.stderr
    assert (tmp / "got/r.txt").read_text() == "hi from HEAD\n"
    assert "acct-x" not in p.stdout + p.stderr and "someone" not in p.stdout + p.stderr
    assert "--account=acct-x" in (tmp / "work/args").read_text()


def test_job_failure_is_reported_with_its_log(cluster):
    gpu, tmp = cluster
    p = gpu("--pull", str(tmp / "got"), "--", "bash", "-c", "echo boom; exit 5")
    assert p.returncode == 1 and "boom" in p.stdout


def test_cap_refuses_before_submitting(cluster):
    gpu, tmp = cluster
    p = gpu("--gpus", "1", "--time", "01:00:00", "--", "true")
    assert p.returncode == 9 and "per-job cap" in p.stdout + p.stderr and not (tmp / "work/args").exists()


def test_max_jobs_counts_every_job_of_the_login(cluster):
    gpu, tmp = cluster
    with open(tmp / "nano4.env", "a") as f:
        f.write("MAX_JOBS=4\n")
    p = gpu("--", "true", FAKE_SQUEUE="11\n12\n13\n14\n")
    assert p.returncode == 9 and "MAX_JOBS 4" in p.stdout + p.stderr and not (tmp / "work/args").exists()
    p = gpu("--pull", str(tmp / "got"), "--", "true", FAKE_SQUEUE="11\n12\n13\n")
    assert p.returncode == 0, p.stdout + p.stderr


def test_pull_works_without_a_banner(cluster):
    gpu, tmp = cluster
    p = gpu("--pull", str(tmp / "got"), "--", "bash", "-c", 'echo hi > out/r.txt', FAKE_BANNER="")
    assert p.returncode == 0, p.stdout + p.stderr
    assert (tmp / "got/r.txt").read_text() == "hi\n"


def test_pull_works_with_a_banner(cluster):
    gpu, tmp = cluster
    p = gpu("--pull", str(tmp / "got"), "--", "bash", "-c", 'echo hi > out/r.txt', FAKE_BANNER="Welcome\nbanner")
    assert p.returncode == 0, p.stdout + p.stderr
    assert (tmp / "got/r.txt").read_text() == "hi\n"


def test_remote_user_must_be_one_clean_line(cluster):
    gpu, tmp = cluster
    p = gpu("--pull", str(tmp / "got"), "--", "true", FAKE_BANNER="N4USER:eviluser")
    assert p.returncode == 3 and "login check" in p.stdout + p.stderr
    p = gpu("--pull", str(tmp / "got"), "--", "true", FAKE_BANNER="N4USER:other_user")
    assert p.returncode == 3 and "login check" in p.stdout + p.stderr


def test_a_banner_cannot_inject_a_command(cluster):
    gpu, tmp = cluster
    pwned = tmp / "pwned"
    p = gpu("--pull", str(tmp / "got"), "--", "bash", "-c", "echo hi > out/r.txt",
            FAKE_BANNER=f"N4USER:x; touch {pwned}")
    assert not pwned.exists(), p.stdout + p.stderr
    assert p.returncode == 0


def test_no_user_name_or_account_in_any_output(cluster):
    gpu, tmp = cluster
    p = gpu("--pull", str(tmp / "got"), "--", "bash", "-c", 'echo "HF=$HF_HOME"; exit 5')
    assert p.returncode == 1
    assert "someone" not in p.stdout + p.stderr and "acct-x" not in p.stdout + p.stderr
    p = gpu("--pull", str(tmp / "got2"), "--", "true", FAKE_SSH_FAIL="pull")
    assert p.returncode == 3
    assert "someone" not in p.stdout + p.stderr and "acct-x" not in p.stdout + p.stderr


def test_unparsable_sacct_is_refused(cluster):
    gpu, tmp = cluster
    p = gpu("--gpus", "1", "--time", "00:30:00", "--", "true", FAKE_SACCT_OUT="slurm_load_jobs error: boom")
    assert p.returncode == 4 and "cannot read" in p.stdout + p.stderr
    assert not (tmp / "work/args").exists()


def test_a_local_submit_sacct_does_not_show_counts(cluster):
    gpu, tmp = cluster
    state = tmp / "state"
    state.mkdir(parents=True, exist_ok=True)
    ts = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    (state / "submits.jsonl").write_text(json.dumps(
        dict(ts=ts, jobid=777, name="cl-old", gpus=1, time="02:00:00", array="", partition="8gpus")) + "\n")
    p = gpu("--gpus", "1", "--time", "00:30:00", "--", "true")
    assert p.returncode == 9 and "REFUSED" in p.stdout + p.stderr and "committed" in p.stdout + p.stderr
    assert not (tmp / "work/args").exists()


def test_wait_timeout_exits_7_and_saves_the_job(cluster):
    gpu, tmp = cluster
    p = gpu("--pull", str(tmp / "got"), "--", "true", FAKE_STATE="RUNNING", NANO4_WAIT_MIN="0",
            WAIT_JOBS_INTERVAL_FOR_TESTS="0")
    assert p.returncode == 7, p.stdout + p.stderr
    assert "4242" in p.stdout and "--resume 4242" in p.stdout
    info = (tmp / "repo/.runs/gpu-4242/job").read_text()
    assert "jobid=4242" in info and "remote=/work/" in info
    assert len(remote_dirs(tmp)) == 1


def test_resume_waits_checks_and_pulls(cluster):
    gpu, tmp = cluster
    job = tmp / "work/someone/compress-loop/abc-1-2"
    (job / "out").mkdir(parents=True)
    remote = f"/work/{'someone'}/compress-loop/abc-1-2"
    (job / "out/r.txt").write_text("done\n")
    (job / "marker.json").write_text('{"job_id":"4242","exit_status":0}')
    (job / "rc_main.txt").write_text("0")
    (tmp / "repo/.runs/gpu-4242").mkdir(parents=True)
    (tmp / "repo/.runs/gpu-4242/job").write_text(f"jobid=4242\nremote={remote}\nuser=someone\nsha=abc\n")
    p = gpu("--resume", "4242")
    assert p.returncode == 0, p.stdout + p.stderr
    assert (tmp / "repo/.runs/gpu-4242/r.txt").read_text() == "done\n"
    assert "someone" not in p.stdout + p.stderr
    assert not job.exists()


def test_successful_job_removes_the_remote_directory(cluster):
    gpu, tmp = cluster
    p = gpu("--pull", str(tmp / "got"), "--", "bash", "-c", "echo hi > out/r.txt")
    assert p.returncode == 0
    assert remote_dirs(tmp) == []
    assert "someone" not in p.stdout + p.stderr


def test_failed_job_keeps_the_remote_directory_without_naming_it(cluster):
    gpu, tmp = cluster
    p = gpu("--pull", str(tmp / "got"), "--", "bash", "-c", "exit 5")
    assert p.returncode == 1
    assert len(remote_dirs(tmp)) == 1
    assert "kept the remote directory" in p.stdout
    assert "someone" not in p.stdout + p.stderr


def test_the_real_sbatch_error_is_shown(cluster):
    gpu, tmp = cluster
    p = gpu("--", "true", FAKE_SBATCH_FAIL="sbatch: error: Invalid account or partition combination (acct-x)")
    assert p.returncode == 5
    assert "Invalid account" in p.stdout + p.stderr
    assert "acct-x" not in p.stdout + p.stderr


def test_dry_run_hides_the_node_list(cluster):
    gpu, tmp = cluster
    with open(tmp / "nano4.env", "a") as f:
        f.write("NANO4_EXCLUDE=node-a,node-b\n")
    p = gpu("--time", "00:08:00", "--dry-run", "--", "true")
    assert p.returncode == 0 and "--exclude=<your list>" in p.stdout and "node-" not in p.stdout + p.stderr


def test_a_try_needs_criteria_before_a_job(cluster):
    gpu, tmp = cluster
    repo = tmp / "repo"
    git = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=repo, check=True)
    git("checkout", "-qb", "try/ann/big-sweep")
    (repo / "notes").mkdir()
    (repo / "notes/big-sweep.md").write_text("Ceiling: 4.0\nCriteria: \n")
    git("add", "notes")
    git("commit", "-qm", "notes")
    p = gpu("--dry-run", "--", "echo", "hi")
    assert p.returncode == 2 and "Criteria:" in p.stderr, p.stdout + p.stderr
    (repo / "notes/big-sweep.md").write_text("Ceiling: 4.0\nCriteria:\n- success: dev score above 4.0, valid\n")
    git("commit", "-qam", "criteria")
    p = gpu("--dry-run", "--", "echo", "hi")
    assert p.returncode == 0, p.stdout + p.stderr



def test_a_job_keeps_its_state_outside_the_worktree_that_submitted_it(cluster):
    gpu, tmp = cluster
    repo, wt = tmp / "repo", tmp / "wt"
    subprocess.run(["git", "-C", str(repo), "worktree", "add", "-q", "--detach", str(wt)], check=True)
    p = gpu("--", "bash", "-c", "echo hi > out/r.txt", cwd=wt)
    assert p.returncode == 0, p.stdout + p.stderr
    assert (repo / ".runs/gpu-4242/job").is_file(), "the job record must outlive the worktree that submitted it"
    assert not (wt / ".runs/gpu-4242/job").exists()
    assert (wt / ".runs/gpu-4242/r.txt").read_text() == "hi\n", "results still land in the tree that asked"
