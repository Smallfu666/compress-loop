"""gpu.sh end to end against a fake cluster: ssh runs locally, sbatch runs the job at once."""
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
        "ssh": 'for c; do :; done\necho "login banner"\nexec bash -c "${c//\\/work\\//$FAKE_WORK/}"',
        "sbatch": 'for s; do :; done\nsed -i "s#/work/#$FAKE_WORK/#g" "$s"\necho "$@" > "$FAKE_WORK/args"\n'
                  'SLURM_JOB_ID=4242 bash "$s" >/dev/null 2>&1\necho 4242',
        "sacct": 'case "$*" in *-j*JobID,State*) echo "4242|COMPLETED";; *-j*) echo "COMPLETED|1|30";; esac',
        "nvidia-smi": 'echo "GPU 0: fake"',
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
    env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "FAKE_WORK": str(work), "NANO4_CONF": str(conf),
           "NANO4_STATE": str(tmp_path / "state"), "USER": "someone"}

    def gpu(*args):
        return subprocess.run(["bash", ROOT / "tools/nano4/gpu.sh", *args], cwd=repo, env=env, text=True, capture_output=True)

    return gpu, tmp_path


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
    assert p.returncode == 9 and "per-job cap" in p.stderr and not (tmp / "work/args").exists()
