"""`land` runs the tests that concern solution/ on the merged tree, and a repair may land without min_gain."""
import json
import os
import pathlib
import shutil
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
FAKE_EVAL = """
import argparse, json, os, pathlib
ap = argparse.ArgumentParser()
for o in ("--solution", "--split", "--out"): ap.add_argument(o)
ap.add_argument("--item"); ap.add_argument("--refcache")
a = ap.parse_args()
if os.environ.get("X_TEST_COUNT"):
    open(os.environ["X_TEST_COUNT"], "a").write(a.split + "\\n")
s = float(pathlib.Path(a.solution, "score.txt").read_text())
pathlib.Path(a.out).write_text(json.dumps(dict(score=s, valid=s > 0, reasons=[] if s > 0 else ["bad"], metrics={})))
"""
CONTRACT = """
import pathlib, pytest
pytestmark = pytest.mark.solution
ROOT = pathlib.Path(__file__).resolve().parents[1]
def test_the_codec_works_on_a_small_cache():
    assert not (ROOT / "solution/broken.txt").exists(), "broken on a (2, 2, 3, 5, 7) cache"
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
    for d in ("task", "solution", "results", "tests"):
        (a / d).mkdir()
    (a / "results/.gitkeep").touch()
    (a / "task/eval.py").write_text(FAKE_EVAL)
    (a / "task/task.json").write_text('{"min_gain": 0.01}')
    (a / "solution/score.txt").write_text("1.0")
    (a / "tests/test_contract.py").write_text(CONTRACT)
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


def attempt(team, who, slug, files=(), delete=()):
    run(team / who, "./x", "new", slug, f"idea of {slug}")
    wt = team / f"{who}-wt" / slug
    for name in delete:
        (wt / name).unlink()
    for name, text in dict(files).items():
        (wt / name).parent.mkdir(parents=True, exist_ok=True)
        (wt / name).write_text(text)
    run(wt, "git", "add", "-A")
    run(wt, "git", "commit", "-q", "-m", slug)
    return wt


def on_main(team, path):
    return run(team / "hub.git", "git", "show", f"main:{path}")


def records(team):
    names = run(team / "hub.git", "git", "ls-tree", "--name-only", "main", "results/").split()
    return [json.loads(on_main(team, n)) for n in names if n.endswith(".json")]


def break_main(team):
    run(team / "ann", "git", "fetch", "-q")
    run(team / "ann", "git", "reset", "-q", "--hard", "origin/main")
    (team / "ann/solution/broken.txt").write_text("main is broken\n")
    run(team / "ann", "git", "add", "solution/broken.txt")
    run(team / "ann", "git", "commit", "-qm", "a landed codec that fails the contract test")
    run(team / "ann", "git", "push", "-q", "origin", "main", X_HUMAN="1")


def test_a_try_that_breaks_a_solution_test_is_refused_and_the_test_is_named(team):
    run(attempt(team, "ann", "best", {"solution/score.txt": "2.0"}), "./x", "land")
    wt = attempt(team, "bob", "breaks-it", {"solution/score.txt": "9.0", "solution/broken.txt": "x\n"})
    out = run(wt, "./x", "land", ok=False)
    assert "REJECTED" in out and "test_the_codec_works_on_a_small_cache" in out, out
    assert on_main(team, "solution/score.txt") == "2.0"
    assert not (team / "hub.git/solution/broken.txt").exists()
    rec = [r for r in records(team) if r["slug"] == "breaks-it"][0]
    assert rec["verdict"] == "rejected" and "test_the_codec_works_on_a_small_cache" in rec["reason"], rec


def test_a_try_that_breaks_a_test_is_not_judged_twice(team):
    wt = attempt(team, "bob", "breaks-it", {"solution/score.txt": "9.0", "solution/broken.txt": "x\n"})
    run(wt, "./x", "land", ok=False)
    out = run(wt, "./x", "land", ok=False)
    assert "already rejected" in out and "commit a change first" in out, out


def test_a_repair_lands_without_min_gain(team):
    run(attempt(team, "ann", "best", {"solution/score.txt": "2.0"}), "./x", "land")
    break_main(team)
    wt = attempt(team, "bob", "repair", {"solution/score.txt": "1.99"}, delete=["solution/broken.txt"])
    out = run(wt, "./x", "land")
    assert "LANDED" in out and "repair" in out.lower(), out
    assert on_main(team, "solution/score.txt") == "1.99"
    assert not (team / "hub.git/solution/broken.txt").exists()
    rec = [r for r in records(team) if r["slug"] == "repair"][0]
    assert rec["verdict"] == "repair", rec
    assert rec["tests"]["failed"] == [] and rec["tests"]["passed"] >= 1, rec


def test_a_repair_more_than_min_gain_below_the_best_is_refused(team):
    run(attempt(team, "ann", "best", {"solution/score.txt": "2.0"}), "./x", "land")
    break_main(team)
    wt = attempt(team, "bob", "too-slow", {"solution/score.txt": "1.9"}, delete=["solution/broken.txt"])
    out = run(wt, "./x", "land", ok=False)
    assert "REJECTED" in out and "repair" in out, out
    assert on_main(team, "solution/score.txt") == "2.0"
    rec = [r for r in records(team) if r["slug"] == "too-slow"][0]
    assert rec["verdict"] == "rejected", rec


def test_repair_is_not_a_way_round_min_gain_when_main_passes(team):
    run(attempt(team, "ann", "best", {"solution/score.txt": "2.0"}), "./x", "land")
    wt = attempt(team, "bob", "slightly-worse", {"solution/score.txt": "2.005"})
    out = run(wt, "./x", "land", ok=False)
    assert "REJECTED" in out and "needs +1.0%" in out, out
    assert on_main(team, "solution/score.txt") == "2.0"


def test_a_repair_that_is_invalid_does_not_land(team):
    run(attempt(team, "ann", "best", {"solution/score.txt": "2.0"}), "./x", "land")
    break_main(team)
    wt = attempt(team, "bob", "bad-repair", {"solution/score.txt": "-1"}, delete=["solution/broken.txt"])
    out = run(wt, "./x", "land", ok=False)
    assert "REJECTED" in out and "INVALID" in out, out
    assert on_main(team, "solution/score.txt") == "2.0"


def test_a_repair_does_not_need_min_gain_but_needs_a_solution_change(team):
    run(attempt(team, "ann", "best", {"solution/score.txt": "2.0"}), "./x", "land")
    break_main(team)
    wt = attempt(team, "bob", "notes-only", {"notes/why.md": "because\n"})
    out = run(wt, "./x", "land", ok=False)
    assert "nothing in solution/ changed" in out, out
    assert on_main(team, "solution/score.txt") == "2.0"


def test_repair_needs_a_marked_test_to_fail_on_main(team):
    run(attempt(team, "ann", "best", {"solution/score.txt": "2.0"}), "./x", "land")
    run(team / "ann", "git", "fetch", "-q")
    run(team / "ann", "git", "reset", "-q", "--hard", "origin/main")
    (team / "ann/tests/test_other.py").write_text("def test_other():\n    assert False\n")
    run(team / "ann", "git", "add", "tests/test_other.py")
    run(team / "ann", "git", "commit", "-qm", "an unmarked test main fails")
    run(team / "ann", "git", "push", "-q", "origin", "main", X_HUMAN="1")
    wt = attempt(team, "bob", "worse", {"solution/score.txt": "1.99"})
    out = run(wt, "./x", "land", ok=False)
    assert "REJECTED" in out and "needs +1.0%" in out and "repair" not in out, out


def test_a_try_that_does_not_fix_main_is_refused_and_the_test_is_named(team):
    break_main(team)
    wt = attempt(team, "bob", "no-fix", {"solution/score.txt": "9.0"})
    out = run(wt, "./x", "land", ok=False)
    assert "REJECTED" in out and "test_the_codec_works_on_a_small_cache" in out, out
    assert not (team / "hub.git/solution/broken.txt").exists()


def test_restoring_the_best_solution_is_a_repair_not_a_no_op(team):
    run(attempt(team, "ann", "best", {"solution/score.txt": "2.0"}), "./x", "land")
    break_main(team)
    wt = attempt(team, "bob", "restore", delete=["solution/broken.txt"])
    assert "already the best on main" not in run(wt, "./x", "eval")
    out = run(wt, "./x", "land")
    assert "LANDED" in out and "repair" in out.lower(), out
    assert not (team / "hub.git/solution/broken.txt").exists()
    assert [r for r in records(team) if r["slug"] == "restore"][0]["verdict"] == "repair"


def test_a_repair_does_not_move_the_anchor_so_repairs_cannot_slide(team):
    run(attempt(team, "ann", "one", {"solution/score.txt": "2.0"}), "./x", "land")
    break_main(team)
    out = run(attempt(team, "bob", "two", {"solution/score.txt": "1.99"}, delete=["solution/broken.txt"]),
              "./x", "land")
    assert "repair" in out.lower(), out
    assert "LANDED" in run(attempt(team, "ann", "three", {"solution/score.txt": "2.02"}), "./x", "land")
    break_main(team)
    out = run(attempt(team, "bob", "four", {"solution/score.txt": "2.01"}, delete=["solution/broken.txt"]),
              "./x", "land")
    assert "repair" in out.lower(), out
    break_main(team)
    out = run(attempt(team, "bob", "five", {"solution/score.txt": "1.995"}, delete=["solution/broken.txt"]),
              "./x", "land", ok=False)
    assert "REJECTED" in out and "anchor 2.0200" in out and "must stay within 1.9998" in out, out
    assert on_main(team, "solution/score.txt") == "2.01"


def test_a_repair_that_also_gains_is_a_landing_and_raises_the_anchor(team):
    run(attempt(team, "ann", "one", {"solution/score.txt": "2.0"}), "./x", "land")
    break_main(team)
    out = run(attempt(team, "bob", "two", {"solution/score.txt": "3.0"}, delete=["solution/broken.txt"]), "./x", "land")
    assert "LANDED" in out and "also a repair" in out, out
    break_main(team)
    out = run(attempt(team, "bob", "three", {"solution/score.txt": "1.99"}, delete=["solution/broken.txt"]),
              "./x", "land", ok=False)
    assert "REJECTED" in out and "anchor 3.0000" in out, out


def push_test(team, name, body):
    run(team / "ann", "git", "fetch", "-q")
    run(team / "ann", "git", "reset", "-q", "--hard", "origin/main")
    (team / "ann/tests" / name).write_text("import pathlib\nimport pytest\npytestmark = pytest.mark.solution\n" + body)
    run(team / "ann", "git", "add", f"tests/{name}")
    run(team / "ann", "git", "commit", "-qm", f"set {name}")
    run(team / "ann", "git", "push", "-q", "origin", "main", X_HUMAN="1")


def test_a_gain_over_a_repaired_best_raises_the_anchor(team):
    run(attempt(team, "ann", "one", {"solution/score.txt": "2.0"}), "./x", "land")
    break_main(team)
    run(attempt(team, "bob", "two", {"solution/score.txt": "1.99"}, delete=["solution/broken.txt"]), "./x", "land")
    push_test(team, "test_new.py", "def test_new():\n    assert pathlib.Path('solution/score.txt').read_text() != '1.99'\n")
    run(attempt(team, "bob", "three", {"solution/score.txt": "2.015"}), "./x", "land")
    assert [r for r in records(team) if r["slug"] == "three"][0]["verdict"] == "landed"
    break_main(team)
    out = run(attempt(team, "bob", "four", {"solution/score.txt": "1.985"}, delete=["solution/broken.txt"]),
              "./x", "land", ok=False)
    assert "REJECTED" in out and "anchor 2.0150" in out, out


def test_a_tests_only_rejection_does_not_hide_an_earlier_measurement(team):
    run(attempt(team, "ann", "best", {"solution/score.txt": "2.0"}), "./x", "land")
    count = team / "count"
    wt = attempt(team, "bob", "small", {"solution/score.txt": "2.001"})
    run(wt, "./x", "land", ok=False, X_TEST_COUNT=str(count))
    rule = "def test_new():\n    assert pathlib.Path('solution/score.txt').read_text() != '2.001'\n"
    push_test(team, "test_new.py", rule)
    assert "test_new" in run(wt, "./x", "land", ok=False, X_TEST_COUNT=str(count))
    push_test(team, "test_new.py", "def test_new():\n    pass\n")
    assert "needs +1.0%" in run(wt, "./x", "land", ok=False, X_TEST_COUNT=str(count))
    assert count.read_text().split() == ["dev", "gate"]


def test_a_changed_test_unblocks_a_contract_rejection_without_a_stale_verdict(team):
    run(attempt(team, "ann", "best", {"solution/score.txt": "2.0"}), "./x", "land")
    count = team / "count"
    wt = attempt(team, "bob", "breaks-it", {"solution/score.txt": "9.0", "solution/broken.txt": "x\n"})
    out = run(wt, "./x", "land", ok=False, X_TEST_COUNT=str(count))
    assert "REJECTED" in out and "test_the_codec_works_on_a_small_cache" in out, out
    assert not count.exists(), "a failing test must stop the land before it scores"
    rec = [r for r in records(team) if r["slug"] == "breaks-it"][0]
    assert rec["failure"] == "contract" and rec["stage"] == "tests", rec
    run(team / "ann", "git", "fetch", "-q")
    run(team / "ann", "git", "reset", "-q", "--hard", "origin/main")
    (team / "ann/tests/test_contract.py").unlink()
    run(team / "ann", "git", "add", "-A")
    run(team / "ann", "git", "commit", "-qm", "a person drops the test")
    run(team / "ann", "git", "push", "-q", "origin", "main", X_HUMAN="1")
    out = run(wt, "./x", "land", X_TEST_COUNT=str(count))
    assert "already rejected" not in out and "LANDED" in out, out
    assert count.read_text().split() == ["dev", "gate"], count.read_text()
