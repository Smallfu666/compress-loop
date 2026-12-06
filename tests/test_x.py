"""The landing rules, on throwaway clones with a fake evaluator that reads solution/score.txt."""
import json
import os
import pathlib
import shutil
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
FAKE_EVAL = """
import argparse, json, pathlib
ap = argparse.ArgumentParser()
for o in ("--solution", "--split", "--out"): ap.add_argument(o)
a = ap.parse_args()
s = float(pathlib.Path(a.solution, "score.txt").read_text())
hook = pathlib.Path(a.solution, "race.sh")
if hook.exists() and a.split == "gate":
    import subprocess; subprocess.run(["bash", str(hook.resolve())], check=True)
pathlib.Path(a.out).write_text(json.dumps(dict(score=s, valid=s > 0, reasons=[] if s > 0 else ["bad"], metrics={})))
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
    (a / "solution/score.txt").write_text("1.0")
    run(a, "git", "checkout", "-q", "-B", "main")
    run(a, "git", "add", ".")
    run(a, "git", "commit", "-q", "-m", "init")
    run(a, "git", "push", "-q", "origin", "main")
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


def verdicts(team):
    names = run(team / "hub.git", "git", "ls-tree", "--name-only", "main", "results/").split()
    return {r["slug"]: r["verdict"] for r in (json.loads(on_main(team, n)) for n in names if n.endswith(".json"))}


def test_land_reject_and_small_gain(team):
    assert "LANDED" in run(attempt(team, "ann", "first", {"solution/score.txt": "2.0"}), "./x", "land")
    assert "REJECTED" in run(attempt(team, "bob", "worse", {"solution/score.txt": "1.5"}), "./x", "land", ok=False)
    assert "REJECTED" in run(attempt(team, "bob", "tiny", {"solution/score.txt": "2.01"}), "./x", "land", ok=False)
    assert "REJECTED" in run(attempt(team, "bob", "broken", {"solution/score.txt": "-1"}), "./x", "land", ok=False)
    assert on_main(team, "solution/score.txt") == "2.0"
    assert verdicts(team) == dict(first="landed", worse="rejected", tiny="rejected", broken="rejected")


@pytest.mark.parametrize("path", ["task/eval.py", "task/task.json", "x", "results/fake.json", "tools/leak_scan.py"])
def test_a_try_cannot_touch_the_judge(team, path):
    wt = attempt(team, "ann", "cheat", {"solution/score.txt": "9.0", path: "{}"})
    if path == "x":
        shutil.copy(ROOT / "x", wt / "x")
        (wt / "x").write_text((wt / "x").read_text().replace('EDITABLE = ("solution/"', 'EDITABLE = ("", "solution/"'))
        run(wt, "git", "commit", "-qam", "loosen")
    assert "may only change" in run(wt, "./x", "land", ok=False)
    assert on_main(team, "solution/score.txt") == "1.0"


def test_second_lander_is_judged_on_the_new_main(team):
    race = f"cd {team}/ann-wt/fast && [ -e {team}/once ] || {{ touch {team}/once; ./x land; }}"
    attempt(team, "ann", "fast", {"solution/score.txt": "3.0"})
    slow = attempt(team, "bob", "slow", {"solution/score.txt": "3.0", "solution/race.sh": race})
    out = run(slow, "./x", "land", ok=False)
    assert "main moved" in out and "REJECTED" in out
    assert verdicts(team) == dict(fast="landed", slow="rejected")


def test_claims_drop_and_direct_push(team):
    wt = attempt(team, "ann", "idea-one", {"solution/score.txt": "1.1"})
    assert "already used" in run(team / "bob", "./x", "new", "idea-one", "same", ok=False)
    assert "idea of idea-one" in run(team / "bob", "./x", "board")
    run(wt, "./x", "drop", "entropy is already at the bound")
    board = run(team / "bob", "./x", "board")
    assert "entropy is already at the bound" in board and "try/ann/idea-one" not in board
    # drop pushed the record, so ann's main is behind: catch up, or git rejects the push as
    # non-fast-forward before the hook is reached and this test proves nothing about the hook.
    run(team / "ann", "git", "fetch", "-q")
    run(team / "ann", "git", "reset", "-q", "--hard", "origin/main")
    run(team / "ann", "git", "commit", "-q", "--allow-empty", "-m", "direct")
    assert "only moves through" in run(team / "ann", "git", "push", "origin", "main", ok=False)


def test_eval_fetches_and_names_the_commit(team):
    run(attempt(team, "ann", "one", {"solution/score.txt": "2.0"}), "./x", "land")
    run(attempt(team, "bob", "two", {"solution/score.txt": "2.5"}), "./x", "land")
    out = run(team / "ann", "./x", "eval")
    main = run(team / "ann", "git", "rev-parse", "--short", "origin/main").strip()
    head = run(team / "ann", "git", "rev-parse", "--short", "HEAD").strip()
    assert f"at {main}" in out and "2.5000" in out, out
    assert f"HEAD {head}" in out, out


def test_eval_warns_about_a_dirty_tree(team):
    wt = attempt(team, "ann", "one", {"solution/score.txt": "1.5"})
    assert "uncommitted" not in run(wt, "./x", "eval")
    (wt / "solution/score.txt").write_text("1.7")
    out = run(wt, "./x", "eval")
    assert "uncommitted" in out and "land will refuse" in out, out
