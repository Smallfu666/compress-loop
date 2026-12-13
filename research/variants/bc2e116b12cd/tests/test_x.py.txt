"""The landing rules, on throwaway clones with a fake evaluator that reads solution/score.txt."""
import datetime as dt
import importlib.machinery
import importlib.util
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
FAKE_EVAL = """
import argparse, json, os, pathlib, subprocess, sys
ap = argparse.ArgumentParser()
for o in ("--solution", "--split", "--out"): ap.add_argument(o)
ap.add_argument("--item"); ap.add_argument("--refcache")
a = ap.parse_args()
s = pathlib.Path(a.solution)
score = float((s / "score.txt").read_text())
if os.environ.get("X_TEST_COUNT"):
    open(os.environ["X_TEST_COUNT"], "a").write(a.split + "\\n")
if os.environ.get("X_TEST_ARGV"):
    open(os.environ["X_TEST_ARGV"], "a").write(" ".join(sys.argv[1:]) + "\\n")
hook = s / "race.sh"
if hook.exists() and a.split == "gate":
    subprocess.run(["bash", str(hook.resolve())], check=True)
mode = s / "resource.txt"
if mode.exists() and a.split == "gate":
    words = mode.read_text().split()
    if words[0] == "always" or not pathlib.Path(words[1]).exists():
        if words[0] == "once":
            pathlib.Path(words[1]).write_text("1")
        pathlib.Path(a.out).write_text(json.dumps(dict(
            score=None, valid=False, failure="resource", stage="timeout",
            reasons=["encode took longer than 30 s"], metrics={})))
        sys.exit()
invalid = (s / "invalid.txt").exists()
metrics = dict(packed_bytes=1234, mean_dnll=0.02 if invalid else 0.001, worst_dnll=0.03, max_encode_s=0.4,
               max_decode_s=0.3)
if invalid:
    metrics["score_if_valid"] = score
if a.split == "dev":
    metrics["items_detail"] = [dict(text=f"t{i}", dnll=0.001 * i, packed=200 + i, encode_s=0.1, decode_s=0.1)
                               for i in range(1 if a.item is not None else 3)]
res = dict(score=None if invalid or score <= 0 else score, valid=not (invalid or score <= 0),
           reasons=["mean dNLL 0.02 > 0.01"] if invalid else ([] if score > 0 else ["bad"]), metrics=metrics)
pathlib.Path(a.out).write_text(json.dumps(res))
"""


FILLED = "Ceiling: 16/4 = 4.0 at 4 bits\nDrop-if: mean dNLL above 0.01 on dev\n\n"


def run(cwd, *cmd, ok=True, **env):
    p = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, env={**os.environ, **env})
    assert (p.returncode == 0) == ok, p.stdout + p.stderr
    return p.stdout + p.stderr


def rc(cwd, *cmd, **env):
    """The exit code alone, for the tests that pin a specific one."""
    return subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, env={**os.environ, **env}).returncode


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
    (a / "task/task.json").write_text('{"min_gain": 0.01, "max_dnll": 0.01, "max_item_dnll": 0.05}')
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


def records(team):
    names = run(team / "hub.git", "git", "ls-tree", "--name-only", "main", "results/").split()
    return [json.loads(on_main(team, n)) for n in names if n.endswith(".json")]


def verdicts(team):
    return {r["slug"]: r["verdict"] for r in records(team)}


def test_land_reject_and_small_gain(team):
    assert "LANDED" in run(attempt(team, "ann", "first", {"solution/score.txt": "2.0"}), "./x", "land")
    assert "REJECTED" in run(attempt(team, "bob", "worse", {"solution/score.txt": "1.5"}), "./x", "land", ok=False)
    assert "REJECTED" in run(attempt(team, "bob", "tiny", {"solution/score.txt": "2.01"}), "./x", "land", ok=False)
    assert "REJECTED" in run(attempt(team, "bob", "broken", {"solution/score.txt": "-1"}), "./x", "land", ok=False)
    assert on_main(team, "solution/score.txt") == "2.0"
    assert verdicts(team) == dict(first="landed", worse="rejected", tiny="rejected", broken="rejected")


@pytest.mark.parametrize("path", ["task/eval.py", "task/task.json", "x", "results/fake.json", "tools/leak_scan.py",
                                 "tests/test_contract.py", "tests/conftest.py", "pyproject.toml"])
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
    wt = attempt(team, "ann", "idea-one", {"solution/score.txt": "1.1", "notes/idea-one.md": FILLED})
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


def test_eval_and_land_show_the_limits_even_when_invalid(team):
    wt = attempt(team, "ann", "too-lossy", {"solution/score.txt": "4.0", "solution/invalid.txt": "x"})
    out = run(wt, "./x", "eval")
    assert "INVALID" in out and "packed 1,234 B" in out, out
    assert "mean dNLL 0.02000/0.01" in out and "worst dNLL 0.03000/0.05" in out, out
    assert "not a score" in out, out
    assert "dev    4.0000" not in out, out
    out = run(wt, "./x", "land", ok=False)
    assert "INVALID" in out and "mean dNLL 0.02000/0.01" in out and "REJECTED" in out, out
    rec = [r for r in records(team) if r["slug"] == "too-lossy"][0]
    assert rec["dev"]["score"] is None and rec["verdict"] == "rejected", rec


def test_a_per_item_table_is_behind_a_flag(team):
    wt = attempt(team, "ann", "table", {"solution/score.txt": "2.0"})
    plain = run(wt, "./x", "eval")
    assert "t0" not in plain, plain
    out = run(wt, "./x", "eval", "--items")
    assert "t0" in out and "t2" in out and "dNLL" in out, out
    out = run(wt, "./x", "land", "--items")
    assert "t0" in out and "gate" in out, out
    assert "t0" in out.split("gate")[0], out


def test_a_merge_conflict_names_the_files_and_what_to_do(team):
    run(attempt(team, "ann", "one", {"solution/score.txt": "2.0"}), "./x", "land")
    wt = attempt(team, "bob", "conflict", {"solution/score.txt": "3.0"})
    run(team / "ann", "git", "fetch", "-q")
    run(team / "ann", "git", "reset", "-q", "--hard", "origin/main")
    (team / "ann/solution/score.txt").write_text("2.5")
    run(team / "ann", "git", "commit", "-qam", "a person's change")
    run(team / "ann", "git", "push", "-q", "origin", "main", X_HUMAN="1")
    out = run(wt, "./x", "land", ok=False)
    assert "conflict" in out and "solution/score.txt" in out, out
    assert "git merge origin/main" in out and "Nothing was scored" in out, out


def test_a_race_that_changed_no_solution_does_not_score_again(team):
    count = team / "count"
    note = (f"[ -e {team}/once-note ] || {{ touch {team}/once-note; cd {team}/ann && git fetch -q && "
            f"git reset -q --hard origin/main && mkdir -p notes && printf 'n\\n' > notes/n.md && "
            f"git add notes/n.md && git commit -qm note && X_HUMAN=1 git push -q origin main; }}")
    wt = attempt(team, "bob", "slow", {"solution/score.txt": "2.0", "solution/race.sh": note})
    out = run(wt, "./x", "land", X_TEST_COUNT=str(count))
    assert "main moved" in out and "LANDED" in out, out
    assert "reused" in out, out
    assert count.read_text().split() == ["dev", "gate"], count.read_text()


def test_a_race_that_changed_solution_is_scored_again(team):
    count = team / "count"
    change = (f"[ -e {team}/once-sol ] || {{ touch {team}/once-sol; cd {team}/ann && git fetch -q && "
              f"git reset -q --hard origin/main && printf 'other\\n' > solution/other.txt && "
              f"git add solution/other.txt && git commit -qm other && X_HUMAN=1 git push -q origin main; }}")
    wt = attempt(team, "bob", "slow", {"solution/score.txt": "2.0", "solution/race.sh": change})
    out = run(wt, "./x", "land", X_TEST_COUNT=str(count))
    assert "LANDED" in out and "reused" not in out, out
    assert count.read_text().split() == ["dev", "gate", "dev", "gate"], count.read_text()


def test_a_try_whose_solution_is_already_the_best_says_so(team):
    run(attempt(team, "ann", "one", {"solution/score.txt": "2.0"}), "./x", "land")
    count = team / "count"
    wt = attempt(team, "bob", "same", {"notes/why.md": "my change is already on main\\n"})
    assert "already the best on main" in run(wt, "./x", "eval")
    out = run(wt, "./x", "land", ok=False, X_TEST_COUNT=str(count))
    assert "already the best on main" in out and "ann" in out, out
    assert not count.exists(), count.read_text()


def test_eval_scores_one_text_or_a_codec_elsewhere(team):
    wt = attempt(team, "ann", "one", {"solution/score.txt": "2.0"})
    out = run(wt, "./x", "eval", "--one", "1")
    assert "one text: t0" in out and "not the board's score" in out, out
    assert "t1" not in out.split("main")[0], out
    elsewhere = team / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "codec.py").write_text("def encode(kv):\n    return b''\n")
    (elsewhere / "score.txt").write_text("3.0")
    assert "score 3.0000" in run(wt, "./x", "eval", "--solution", str(elsewhere))
    assert "no codec.py" in run(wt, "./x", "eval", "--solution", str(team), ok=False)


def test_a_dropped_try_leaves_its_notes_on_main(team):
    wt = attempt(team, "ann", "dead-end", {"solution/score.txt": "1.2",
                                           "notes/dead-end.md": FILLED + "the arithmetic says no\n"})
    run(wt, "./x", "drop", "2 bits costs 400x the limit")
    assert on_main(team, "notes/dead-end.md") == FILLED + "the arithmetic says no\n"
    board = run(team / "bob", "./x", "board")
    assert "2 bits costs 400x the limit" in board and "notes/dead-end.md" in board, board
    assert "try/ann/dead-end" not in board, board


def test_a_drop_from_an_old_branch_keeps_a_teammates_newer_note(team):
    run(attempt(team, "ann", "one", {"solution/score.txt": "2.0", "notes/shared.md": "old\n"}), "./x", "land")
    stale = attempt(team, "bob", "stale", {"solution/score.txt": "1.2", "notes/stale.md": FILLED + "bob's own\n"})
    run(attempt(team, "ann", "two", {"solution/score.txt": "3.0", "notes/shared.md": "new\n"}), "./x", "land")
    run(stale, "./x", "drop", "no")
    assert on_main(team, "notes/shared.md") == "new\n"
    assert on_main(team, "notes/stale.md") == FILLED + "bob's own\n"


def test_a_replaced_idea_line_does_not_buy_another_judge_pass(team):
    run(attempt(team, "ann", "first", {"solution/score.txt": "2.0"}), "./x", "land")
    wt = attempt(team, "bob", "knob", {"solution/score.txt": "1.5"})
    run(wt, "./x", "land", ok=False)
    assert "idea of knob" in run(team / "ann", "./x", "board")
    run(wt, "git", "commit", "-q", "--allow-empty", "-m", "idea: knob 8 -> 12 with the same layout")
    run(wt, "git", "push", "-q", "origin", "HEAD")
    open_line = [ln for ln in run(team / "ann", "./x", "board").splitlines() if "try/bob/knob" in ln]
    assert open_line and "knob 8 -> 12 with the same layout" in open_line[0], open_line
    out = run(wt, "./x", "land", ok=False)
    assert "already rejected" in out and "1.5000" in out, out
    assert [r for r in records(team) if r["slug"] == "knob"][-1]["idea"] == "idea of knob"


def test_the_judge_never_reads_the_reference_cache(team):
    argv = team / "argv"
    wt = attempt(team, "ann", "one", {"solution/score.txt": "2.0"})
    run(wt, "./x", "eval", X_TEST_ARGV=str(argv))
    assert "--refcache" in argv.read_text(), argv.read_text()
    argv.unlink()
    run(wt, "./x", "land", X_TEST_ARGV=str(argv))
    assert argv.exists() and "--refcache" not in argv.read_text(), argv.read_text()


def test_a_race_that_changed_the_task_is_scored_again(team):
    count = team / "count"
    new_task = '{"min_gain": 0.01, "note": "x"}'
    change = (f"[ -e {team}/once-task ] || {{ touch {team}/once-task; cd {team}/ann && git fetch -q && "
              f"git reset -q --hard origin/main && printf '%s\\n' '{new_task}' > task/task.json && "
              f"git add task/task.json && git commit -qm task && X_HUMAN=1 git push -q origin main; }}")
    wt = attempt(team, "bob", "slow", {"solution/score.txt": "2.0", "solution/race.sh": change})
    out = run(wt, "./x", "land", X_TEST_COUNT=str(count))
    assert "LANDED" in out and "reused" not in out, out
    assert count.read_text().split() == ["dev", "gate", "dev", "gate"], count.read_text()


def test_new_writes_a_notes_template_and_drop_needs_its_ceiling(team):
    wt = attempt(team, "ann", "no-ceiling", {"solution/score.txt": "1.1"})
    assert "Ceiling:" in (wt / "notes/no-ceiling.md").read_text()
    out = run(wt, "./x", "drop", "did not work", ok=False)
    assert "`Ceiling:` line" in out and "`Drop-if:` line" in out, out
    (wt / "notes/no-ceiling.md").write_text("Ceiling:\n- 2.0 if zlib halves it\nDrop-if: under 1.5\n")
    run(wt, "git", "commit", "-qam", "ceiling")
    run(wt, "./x", "drop", "zlib did not halve it")
    rec = [r for r in records(team) if r["slug"] == "no-ceiling"][0]
    assert rec["verdict"] == "dropped" and rec["ceiling"] == "- 2.0 if zlib halves it", rec


def x_in(tmp_path, index, dirs):
    shutil.copy(ROOT / "x", tmp_path / "x")
    skills = tmp_path / ".agents/skills"
    for d in dirs:
        (skills / d).mkdir(parents=True)
        (skills / d / "SKILL.md").write_text("---\nname: x\n---\n")
    (skills / "INDEX.json").write_text(json.dumps({"skills": index}))
    return lambda *a, ok=True: run(tmp_path, sys.executable, "x", "skills", *a, ok=ok)


def test_skills_names_the_skill_by_whole_words(tmp_path):
    x = x_in(tmp_path, [{"id": "nano4", "path": "SKILL.md", "triggers": ["su", "gpu job"]},
                        {"id": "evidence", "path": "SKILL.md", "triggers": ["noise floor"]},
                        {"id": "task-day", "path": "SKILL.md", "triggers": ["min_gain"]}], ["nano4", "evidence", "task-day"])
    assert x("what", "is", "the", "noise", "floor").startswith("evidence")
    assert "no match" in x("measure", "the", "result")
    assert x("SU", "left?").startswith("nano4")
    assert x("raise", "min_gain").startswith("task-day")


def test_the_skills_check_fails_when_the_index_and_the_directories_disagree(tmp_path):
    x = x_in(tmp_path, [{"id": "loop", "path": "SKILL.md", "triggers": ["a"], "opens": ["references/gone.md"]}],
             ["loop", "orphan"])
    out = x("--check", ok=False)
    assert "orphan/ has no entry" in out and "references/gone.md does not exist" in out, out


def test_the_repo_skills_index_is_complete():
    assert subprocess.run([sys.executable, str(ROOT / "x"), "skills", "--check"], cwd=ROOT).returncode == 0


def eval_key(wt, *args):
    shutil.rmtree(wt / ".runs", ignore_errors=True)
    run(wt, "./x", "eval", *args)
    (f,) = list((wt / ".runs").glob("*.json"))
    return json.loads(f.read_text())["measure_key"]


def test_eval_records_the_measure_key_of_the_files_it_scores(team):
    wt = attempt(team, "ann", "one", {"solution/score.txt": "2.0"})
    plain = eval_key(wt)
    assert plain, "the eval result carries no measure key"
    first, second = eval_key(wt, "--one", "0"), eval_key(wt, "--one", "1")
    assert len({plain, first, second}) == 3, (plain, first, second)
    (wt / "solution/score.txt").write_text("2.5")
    assert eval_key(wt) != plain, "an uncommitted change kept the key of the committed files"
    elsewhere = team / "elsewhere"
    elsewhere.mkdir(exist_ok=True)
    (elsewhere / "codec.py").write_text("def encode(kv):\n    return b''\n")
    (elsewhere / "score.txt").write_text("3.0")
    assert eval_key(wt, "--solution", str(elsewhere)) != plain


def test_a_record_carries_the_v2_fields(team):
    run(attempt(team, "ann", "one", {"solution/score.txt": "2.0"}), "./x", "land")
    rec = [r for r in records(team) if r["slug"] == "one"][0]
    assert rec["v"] == 2 and rec["attempt"] in rec["id"], rec
    assert rec["measure_key"] and rec["gate_queries"] == 1, rec
    assert rec["failure"] is None and rec["stage"] is None, rec
    assert rec["env"]["on"] == "local" and rec["env"]["lock"], rec


def test_record_names_do_not_collide_within_one_second(team):
    loader = importlib.machinery.SourceFileLoader("xmod", str(ROOT / "x"))
    xmod = importlib.util.module_from_spec(importlib.util.spec_from_loader("xmod", loader))
    loader.exec_module(xmod)
    xmod.now = lambda: dt.datetime(2026, 1, 1, 12, 0, 0, tzinfo=dt.timezone.utc)
    head = run(team / "ann", "git", "rev-parse", "HEAD").strip()
    recs = [xmod.base_record("try/ann/same", head, head, team / "ann") for _ in range(5)]
    assert len({r["id"] for r in recs}) == 5 and len({r["attempt"] for r in recs}) == 5
    assert all(r["id"].startswith(r["attempt"]) for r in recs)


def test_a_second_land_of_the_same_measurement_is_refused_without_scoring(team):
    run(attempt(team, "ann", "first", {"solution/score.txt": "2.0"}), "./x", "land")
    count = team / "count"
    wt = attempt(team, "bob", "knob", {"solution/score.txt": "1.5"})
    assert "REJECTED" in run(wt, "./x", "land", ok=False, X_TEST_COUNT=str(count))
    assert count.read_text().split() == ["dev", "gate"]
    run(wt, "git", "commit", "-q", "--allow-empty", "-m", "an empty commit is not a change")
    out = run(wt, "./x", "land", ok=False, X_TEST_COUNT=str(count))
    assert "already rejected" in out and "commit a change first" in out, out
    (wt / "notes").mkdir(exist_ok=True)
    (wt / "notes/why.md").write_text("only a note\n")
    run(wt, "git", "add", "notes/why.md")
    run(wt, "git", "commit", "-q", "-m", "only a note")
    out = run(wt, "./x", "land", ok=False, X_TEST_COUNT=str(count))
    assert "already rejected" in out, out
    assert count.read_text().split() == ["dev", "gate"], count.read_text()
    assert len([r for r in records(team) if r["slug"] == "knob"]) == 1


def test_a_person_revert_makes_an_old_rejection_land_without_a_second_gate_query(team):
    run(attempt(team, "ann", "one", {"solution/score.txt": "2.0"}), "./x", "land")
    count = team / "count"
    wt = attempt(team, "bob", "same-measurement", {"solution/score.txt": "2.1", "solution/add/b.txt": "0.0\n"})
    run(attempt(team, "ann", "two", {"solution/score.txt": "2.1"}), "./x", "land")
    out = run(wt, "./x", "land", ok=False, X_TEST_COUNT=str(count))
    assert "REJECTED" in out and "needs +1.0%" in out, out
    assert count.read_text().split() == ["dev", "gate"], count.read_text()
    landing = run(team / "hub.git", "git", "log", "--first-parent", "--merges", "-1", "--format=%H", "main").strip()
    run(team / "ann", "git", "fetch", "-q")
    run(team / "ann", "git", "reset", "-q", "--hard", "origin/main")
    run(team / "ann", "git", "revert", "--no-edit", "-m", "1", landing)
    run(team / "ann", "git", "push", "-q", "origin", "main", X_HUMAN="1")
    out = run(wt, "./x", "land", X_TEST_COUNT=str(count))
    assert "reused" in out and "LANDED" in out, out
    assert count.read_text().split() == ["dev", "gate"], count.read_text()
    rec = [r for r in records(team) if r["slug"] == "same-measurement"][-1]
    assert rec["verdict"] == "landed" and rec["gate_queries"] == 0, rec


def test_a_changed_lock_is_a_different_measurement(team):
    run(attempt(team, "ann", "best", {"solution/score.txt": "2.0"}), "./x", "land")
    count = team / "count"
    wt = attempt(team, "bob", "worse", {"solution/score.txt": "1.5"})
    run(wt, "./x", "land", ok=False, X_TEST_COUNT=str(count))
    assert count.read_text().split() == ["dev", "gate"]
    run(team / "ann", "git", "fetch", "-q")
    run(team / "ann", "git", "reset", "-q", "--hard", "origin/main")
    lock = (team / "ann/uv.lock").read_text()
    (team / "ann/uv.lock").write_text(lock + "# a different lock\n")
    run(team / "ann", "git", "commit", "-qam", "a person changes the lock")
    run(team / "ann", "git", "push", "-q", "origin", "main", X_HUMAN="1")
    out = run(wt, "./x", "land", ok=False, X_TEST_COUNT=str(count))
    assert "already rejected" not in out, out
    assert count.read_text().split() == ["dev", "gate", "dev", "gate"], (count.read_text(), out)
    assert len({r["measure_key"] for r in records(team) if r["slug"] == "worse"}) == 2


def test_a_resource_failure_is_retried_once_in_the_same_land(team):
    count, flag = team / "count", team / "flag"
    wt = attempt(team, "ann", "slow", {"solution/score.txt": "2.0", "solution/resource.txt": f"once {flag}\n"})
    out = run(wt, "./x", "land", X_TEST_COUNT=str(count))
    assert "LANDED" in out and "retrying once" in out, out
    assert count.read_text().split() == ["dev", "gate", "gate"], count.read_text()
    rec = [r for r in records(team) if r["slug"] == "slow"][0]
    assert rec["verdict"] == "landed" and rec["gate_queries"] == 2, rec


def test_a_resource_failure_does_not_block_the_next_land(team):
    count = team / "count"
    wt = attempt(team, "ann", "timeout", {"solution/score.txt": "2.0", "solution/resource.txt": "always x\n"})
    out = run(wt, "./x", "land", ok=False, X_TEST_COUNT=str(count))
    assert "REJECTED" in out, out
    rec = [r for r in records(team) if r["slug"] == "timeout"][0]
    assert rec["failure"] == "resource" and rec["stage"] == "timeout" and rec["verdict"] == "rejected", rec
    assert count.read_text().split() == ["dev", "gate", "gate"], count.read_text()
    out = run(wt, "./x", "land", ok=False, X_TEST_COUNT=str(count))
    assert "already rejected" not in out, out
    assert count.read_text().split() == ["dev", "gate", "gate", "dev", "gate", "gate"], count.read_text()


def test_an_invalid_result_without_a_failure_field_is_a_contract_failure(team):
    wt = attempt(team, "ann", "too-lossy", {"solution/score.txt": "4.0", "solution/invalid.txt": "x"})
    run(wt, "./x", "land", ok=False)
    rec = [r for r in records(team) if r["slug"] == "too-lossy"][0]
    assert rec["failure"] == "contract" and rec["stage"] == "dev", rec


def test_the_measure_key_sees_the_task_files_that_really_run(team):
    wt = attempt(team, "ann", "task-edit", {"solution/score.txt": "2.0"})
    loader = importlib.machinery.SourceFileLoader("xmod", str(wt / "x"))
    xmod = importlib.util.module_from_spec(importlib.util.spec_from_loader("xmod", loader))
    loader.exec_module(xmod)
    before = xmod.measure_key(wt, wt / "solution", {"dev": "a"})
    conf = wt / "task/task.json"
    conf.write_text(conf.read_text().replace('"max_dnll": 0.01', '"max_dnll": 0.5'))
    assert xmod.measure_key(wt, wt / "solution", {"dev": "a"}) != before


def test_a_baseline_lands_without_a_solution_change(team):
    out = run(attempt(team, "ann", "baseline", {"notes/baseline.md": FILLED}), "./x", "land")
    assert "LANDED" in out and "baseline" in out, out
    rec = records(team)[0]
    assert rec["verdict"] == "landed" and rec["gate"]["score"] == 1.0, rec
    assert on_main(team, "solution/score.txt") == "1.0"
    assert "LANDED" in run(attempt(team, "bob", "better", {"solution/score.txt": "2.0"}), "./x", "land")


def test_a_baseline_record_has_no_gate_comparison(team):
    run(attempt(team, "ann", "baseline", {"notes/baseline.md": FILLED}), "./x", "land")
    rec = records(team)[0]
    assert rec["gate_queries"] == 1 and rec["gate"]["score"] == 1.0, rec
    assert rec["reason"].startswith("baseline:"), rec
    assert "vs best" not in rec["reason"] and "->" not in rec["reason"], rec


def test_eval_refuses_a_stale_task(team):
    wt = attempt(team, "ann", "stale", {"solution/score.txt": "1.5"})
    (wt / "task/eval.py").write_text((wt / "task/eval.py").read_text() + "\n# edited\n")
    run(wt, "git", "commit", "-qam", "a judge of my own")
    out = run(wt, "./x", "eval", ok=False)
    assert "task/ differs from origin/main" in out, out
    assert rc(wt, "./x", "eval") == 2
    assert not (wt / ".runs").exists(), "a refused eval must not leave a result behind"


def test_eval_refuses_an_untracked_task_file(team):
    wt = attempt(team, "ann", "sneaky", {"solution/score.txt": "1.5"})
    (wt / "task/data/dev").mkdir(parents=True)
    (wt / "task/data/dev/new.txt").write_text("a text main does not have\n")
    out = run(wt, "./x", "eval", ok=False)
    assert "task/ differs from origin/main" in out and "new.txt" in out, out
    assert rc(wt, "./x", "eval") == 2


def test_land_refuses_when_no_test_is_marked_solution(team):
    (team / "ann/tests").mkdir()
    (team / "ann/tests/test_plain.py").write_text("def test_plain():\n    assert True\n")
    run(team / "ann", "git", "add", "tests")
    run(team / "ann", "git", "commit", "-q", "-m", "tests without a solution marker")
    run(team / "ann", "git", "push", "-q", "origin", "main", X_HUMAN="1")
    out = run(attempt(team, "ann", "unjudged", {"solution/score.txt": "2.0"}), "./x", "land", ok=False)
    assert "no test marked solution" in out, out
    assert rc(attempt(team, "bob", "unjudged-too", {"solution/score.txt": "2.0"}), "./x", "land") == 3
    assert records(team) == [], records(team)


def test_rejected_prints_the_next_step(team):
    run(attempt(team, "ann", "first", {"solution/score.txt": "2.0"}), "./x", "land")
    out = run(attempt(team, "bob", "worse", {"solution/score.txt": "1.5"}), "./x", "land", ok=False)
    assert "REJECTED" in out and "next: fix it and run ./x land again" in out, out
    assert "try/bob/worse" in run(team / "ann", "./x", "board")
    # the other rejection exit: a try that breaks a test marked solution
    run(team / "ann", "git", "fetch", "-q")
    run(team / "ann", "git", "reset", "-q", "--hard", "origin/main")
    (team / "ann/tests").mkdir()
    (team / "ann/tests/test_solution.py").write_text(
        "import pathlib\nimport pytest\n\n\n@pytest.mark.solution\ndef test_not_nine():\n"
        "    assert pathlib.Path('solution/score.txt').read_text().strip() != '9.0'\n")
    run(team / "ann", "git", "add", "tests")
    run(team / "ann", "git", "commit", "-q", "-m", "a test marked solution")
    run(team / "ann", "git", "push", "-q", "origin", "main", X_HUMAN="1")
    out = run(attempt(team, "ann", "breaks", {"solution/score.txt": "9.0"}), "./x", "land", ok=False)
    assert "REJECTED solution tests fail" in out and "next: fix it and run ./x land again" in out, out


def test_a_repair_without_an_incumbent_keeps_its_repair_reason(team):
    (team / "ann/tests").mkdir()
    (team / "ann/tests/test_solution.py").write_text(
        "import pathlib\nimport pytest\n\n\n@pytest.mark.solution\ndef test_not_broken():\n"
        "    assert pathlib.Path('solution/broken.txt').exists()\n")
    run(team / "ann", "git", "add", "tests")
    run(team / "ann", "git", "commit", "-q", "-m", "a test main fails")
    run(team / "ann", "git", "push", "-q", "origin", "main", X_HUMAN="1")
    out = run(attempt(team, "ann", "fix", {"solution/broken.txt": "x"}), "./x", "land")
    assert "LANDED" in out and "also a repair" in out, out
    assert "also a repair" in records(team)[0]["reason"], records(team)[0]


def test_eval_ignores_a_prose_change_in_task(team):
    wt = attempt(team, "ann", "prose", {"solution/score.txt": "1.5"})
    (wt / "task/TASK.md").write_text("the task, in prose\n")
    run(wt, "git", "add", "task/TASK.md")
    run(wt, "git", "commit", "-qm", "a prose edit")
    out = run(wt, "./x", "eval")
    assert "dev    score" in out, out
