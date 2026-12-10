"""Landing rules: task version, push races, cancelled lands, no repeated scoring, undoing a landing."""
import json
import os
import pathlib
import shutil
import signal
import subprocess
import sys
import tempfile
import time

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
FAKE_EVAL = """
import argparse, json, os, pathlib, time
ap = argparse.ArgumentParser()
for o in ("--solution", "--split", "--out"): ap.add_argument(o)
a = ap.parse_args()
s = pathlib.Path(a.solution)
if os.environ.get("X_TEST_COUNT"):
    open(os.environ["X_TEST_COUNT"], "a").write(a.split + "\\n")
mode = s / "mode.txt"
if mode.exists() and mode.read_text().strip().startswith("sleep"):
    time.sleep(float(mode.read_text().split()[1]))
score = float((s / "score.txt").read_text())
pathlib.Path(a.out).write_text(json.dumps(dict(score=score, valid=score > 0, reasons=[] if score > 0 else ["bad"], metrics={})))
"""


def run(cwd, *cmd, ok=True, **env):
    p = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, env={**os.environ, **env})
    assert (p.returncode == 0) == ok, p.stdout + p.stderr
    return p.stdout + p.stderr


@pytest.fixture
def team(tmp_path, monkeypatch):
    for k, v in dict(GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t").items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", str(pathlib.Path(sys.prefix)))
    run(tmp_path, "git", "init", "-q", "--bare", "-b", "main", "hub.git")
    a = tmp_path / "ann"
    run(tmp_path, "git", "clone", "-q", "hub.git", "ann")
    for f in ("x", "pyproject.toml", "uv.lock", ".gitignore"):
        shutil.copy(ROOT / f, a / f)
    shutil.copytree(ROOT / ".githooks", a / ".githooks")
    shutil.copytree(ROOT / "tools", a / "tools", ignore=shutil.ignore_patterns("__pycache__"))
    for d in ("task", "solution", "results"):
        (a / d).mkdir()
    (a / "results/.gitkeep").touch()
    (a / "task/eval.py").write_text(FAKE_EVAL)
    (a / "task/task.json").write_text('{"min_gain": 0.01}')
    (a / "task/TASK.md").write_text("practice task\n")
    (a / "solution/score.txt").write_text("1.0")
    run(a, "git", "checkout", "-q", "-B", "main")
    run(a, "git", "config", "core.hooksPath", ".githooks")
    run(a, "git", "add", ".")
    run(a, "git", "commit", "-q", "-m", "init")
    run(a, "git", "push", "-q", "origin", "main", X_HUMAN="1")
    run(tmp_path, "git", "clone", "-q", "hub.git", "bob")
    for w in ("ann", "bob"):
        run(tmp_path / w, "git", "config", "compressloop.who", w)
        run(tmp_path / w, "git", "config", "core.hooksPath", ".githooks")
    return tmp_path


def attempt(team, who, slug, files):
    run(team / who, "./x", "new", slug, f"idea of {slug}")
    wt = team / f"{who}-wt" / slug
    for name, text in files.items():
        (wt / name).parent.mkdir(exist_ok=True)
        (wt / name).write_text(text)
    run(wt, "git", "add", ".")
    run(wt, "git", "commit", "-q", "-m", slug)
    return wt


def on_main(team, path):
    return run(team / "hub.git", "git", "show", f"main:{path}")


def records(team):
    names = run(team / "hub.git", "git", "ls-tree", "--name-only", "main", "results/").split()
    return [json.loads(on_main(team, n)) for n in names if n.endswith(".json")]


def test_a_task_doc_change_keeps_the_baseline(team):
    run(attempt(team, "ann", "best", {"solution/score.txt": "2.0"}), "./x", "land")
    run(team / "ann", "git", "fetch", "-q")
    run(team / "ann", "git", "reset", "-q", "--hard", "origin/main")
    (team / "ann/task/TASK.md").write_text("typo fixed\n")
    run(team / "ann", "git", "commit", "-qam", "doc")
    run(team / "ann", "git", "push", "-q", "origin", "main", X_HUMAN="1")
    out = run(attempt(team, "bob", "worse", {"solution/score.txt": "1.5"}), "./x", "land", ok=False)
    assert "REJECTED" in out, out
    assert on_main(team, "solution/score.txt") == "2.0"


def test_a_push_race_is_judged_again(team):
    hub = team / "hub.git"
    run(team / "ann", "git", "fetch", "-q")
    run(team / "ann", "git", "reset", "-q", "--hard", "origin/main")
    (team / "ann/solution/extra.txt").write_text("concurrent\n")
    run(team / "ann", "git", "add", "solution/extra.txt")
    run(team / "ann", "git", "commit", "-qm", "concurrent land")
    race = run(team / "ann", "git", "rev-parse", "HEAD").strip()
    run(team / "ann", "git", "push", "-q", "origin", "HEAD:refs/heads/race")
    once = team / "once"
    (hub / "hooks").mkdir(exist_ok=True)
    run(hub, "git", "config", "core.hooksPath", str(hub / "hooks"))
    hook = hub / "hooks/pre-receive"
    hook.write_text(f"""#!/bin/sh
while read -r old new ref; do
  if [ "$ref" = refs/heads/main ] && [ ! -e {once} ]; then
    touch {once}
    unset GIT_QUARANTINE_PATH GIT_OBJECT_DIRECTORY GIT_ALTERNATE_OBJECT_DIRECTORIES
    git -C {hub} update-ref refs/heads/main {race}
    echo "pre-receive: simulated concurrent land" >&2
    exit 1
  fi
done
exit 0
""")
    hook.chmod(0o755)
    out = run(attempt(team, "bob", "slow", {"solution/score.txt": "2.0"}), "./x", "land")
    assert "main moved" in out and "LANDED" in out, out
    assert on_main(team, "solution/score.txt") == "2.0"


def test_a_cancelled_land_lands_nothing(team):
    wt = attempt(team, "ann", "slow", {"solution/score.txt": "2.0", "solution/mode.txt": "sleep 6"})
    p = subprocess.Popen(["./x", "land"], cwd=wt, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         env=os.environ.copy())
    time.sleep(3)
    p.send_signal(signal.SIGTERM)
    out = p.communicate(timeout=90)[0]
    time.sleep(14)
    assert on_main(team, "solution/score.txt") == "1.0", out
    assert "x-land-" not in run(team / "ann", "git", "worktree", "list")


def test_land_prunes_worktrees_of_dead_lands(team):
    p = subprocess.Popen(["true"])
    p.wait()
    left = pathlib.Path(tempfile.mkdtemp(prefix=f"x-land-{p.pid}-"))
    run(team / "ann", "git", "worktree", "add", "-q", "--detach", str(left / "wt"), "origin/main")
    assert "x-land-" in run(team / "ann", "git", "worktree", "list")
    run(attempt(team, "ann", "tiny", {"solution/score.txt": "0.5"}), "./x", "land")
    assert "x-land-" not in run(team / "ann", "git", "worktree", "list")
    assert not left.exists()


def test_a_rejected_sha_is_not_judged_again(team):
    run(attempt(team, "ann", "best", {"solution/score.txt": "2.0"}), "./x", "land")
    wt = attempt(team, "bob", "worse", {"solution/score.txt": "0.5"})
    assert "REJECTED" in run(wt, "./x", "land", ok=False)
    out = run(wt, "./x", "land", ok=False)
    assert "already rejected" in out and "commit a change first" in out, out
    assert len([r for r in records(team) if r["verdict"] == "rejected"]) == 1


def test_a_person_can_revert_a_landing(team):
    run(attempt(team, "ann", "one", {"solution/score.txt": "2.0"}), "./x", "land")
    run(attempt(team, "ann", "two", {"solution/score.txt": "2.1"}), "./x", "land")
    landing = run(team / "hub.git", "git", "log", "--first-parent", "-1", "--format=%H", "main").strip()
    run(team / "bob", "git", "fetch", "-q")
    run(team / "bob", "git", "reset", "-q", "--hard", "origin/main")
    run(team / "bob", "git", "revert", "--no-edit", "-m", "1", landing)
    run(team / "bob", "git", "push", "-q", "origin", "main", X_HUMAN="1")
    assert on_main(team, "solution/score.txt") == "2.0"
    assert "2.0000" in run(team / "bob", "./x", "board")
    assert "LANDED" in run(attempt(team, "bob", "three", {"solution/score.txt": "2.05"}), "./x", "land")


def test_an_invalid_result_is_never_recorded_as_a_score(team):
    run(attempt(team, "ann", "best", {"solution/score.txt": "2.0"}), "./x", "land")
    run(attempt(team, "bob", "broken", {"solution/score.txt": "-1"}), "./x", "land", ok=False)
    rec = [r for r in records(team) if r["slug"] == "broken"][0]
    assert rec["dev"]["score"] is None and rec["dev"]["metrics"]["score_if_valid"] == -1.0, rec


def push_as_person(team, rec, files=None):
    """A person's commit straight to main: a hand-written record, the way a reverted or edited one arrives."""
    run(team / "ann", "git", "fetch", "-q")
    run(team / "ann", "git", "reset", "-q", "--hard", "origin/main")
    for name, text in (files or {}).items():
        (team / "ann" / name).parent.mkdir(parents=True, exist_ok=True)
        (team / "ann" / name).write_text(text)
    path = team / "ann/results" / f"{rec['id']}.json"
    path.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    run(team / "ann", "git", "add", "-A")
    run(team / "ann", "git", "commit", "-q", "-m", "a person writes a record")
    run(team / "ann", "git", "push", "-q", "origin", "main", X_HUMAN="1")


def v1_record(task, slug, gate, when):
    """A record from before v2: no v, attempt, failure, stage, measure key, env or gate count."""
    scored = {"score": gate, "valid": True, "reasons": [], "metrics": {}}
    return dict(id=f"{when[:10]}-{slug}", time=when, who="ann", slug=slug, branch=f"try/ann/{slug}",
                sha="0" * 40, main="0" * 40, task=task, verdict="landed", dev=dict(scored), gate=dict(scored),
                reason=f"gate 0.0000 -> {gate:.4f}")


def test_the_best_is_the_latest_in_history_not_the_latest_clock(team):
    run(attempt(team, "ann", "one", {"solution/score.txt": "2.0"}), "./x", "land")
    run(attempt(team, "bob", "two", {"solution/score.txt": "2.1"}), "./x", "land")
    task = [r for r in records(team) if r["slug"] == "two"][0]["task"]
    push_as_person(team, v1_record(task, "hand-written", 3.0, "2020-01-01T00:00:00+00:00"))
    board = run(team / "bob", "./x", "board")
    assert "gate 3.0000" in board and "hand-written" in board, board
    out = run(attempt(team, "bob", "almost", {"solution/score.txt": "3.01"}), "./x", "land", ok=False)
    assert "REJECTED" in out and "vs best 3.0000" in out, out
    assert on_main(team, "solution/score.txt") == "2.1"


def test_a_hand_edited_solution_without_a_record_stops_the_land(team):
    run(attempt(team, "ann", "one", {"solution/score.txt": "2.0"}), "./x", "land")
    run(team / "ann", "git", "fetch", "-q")
    run(team / "ann", "git", "reset", "-q", "--hard", "origin/main")
    (team / "ann/solution/score.txt").write_text("2.5")
    run(team / "ann", "git", "commit", "-qam", "a person edits solution/ without a record")
    run(team / "ann", "git", "push", "-q", "origin", "main", X_HUMAN="1")
    count = team / "count"
    out = run(attempt(team, "bob", "after", {"solution/score.txt": "2.6"}), "./x", "land", ok=False,
              X_TEST_COUNT=str(count))
    assert "matches no landed record" in out and "a person" in out, out
    assert not count.exists(), count.read_text()
