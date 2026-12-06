#!/usr/bin/env python3
"""The one entry point. `./x help` lists the commands."""
import argparse
import datetime as dt
import hashlib
import json
import os
import pathlib
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent
EDITABLE = ("solution/", "notes/")
STALE_HOURS = 6
RACE = 10
TEST_TIMEOUT = 900
PARENT = os.getppid()


def die(msg, code=1):
    print(f"x: {msg}", file=sys.stderr)
    sys.exit(code)


def git(*args, cwd=ROOT, check=True, env=None):
    p = subprocess.run(["git", *args], cwd=cwd, text=True, capture_output=True, env={**os.environ, **(env or {})})
    if check and p.returncode:
        die(f"git {' '.join(args)}\n{p.stderr.strip()}")
    return p.stdout.strip() if check else p


def now():
    return dt.datetime.now(dt.timezone.utc)


def who():
    w = git("config", "--get", "compressloop.who", check=False).stdout.strip()
    return w or die("run `./x setup --who <your-short-name>` first")


def task_hash(ref, cwd=ROOT):
    """The task version: the tracked files under task/ except prose, as path and blob id."""
    rows = [r for r in git("ls-tree", "-r", ref, "task/", cwd=cwd).splitlines()
            if not r.rsplit("\t", 1)[-1].endswith(".md")]
    return hashlib.sha256("\n".join(rows).encode()).hexdigest()


def task_conf(root):
    return json.loads((root / "task/task.json").read_text())


def records(ref="origin/main", cwd=ROOT):
    out = []
    for name in git("ls-tree", "--name-only", ref, "results/", cwd=cwd).splitlines():
        if name.endswith(".json"):
            out.append(json.loads(git("show", f"{ref}:{name}", cwd=cwd)))
    return sorted(out, key=lambda r: r["time"])


def best(recs, task):
    landed = [r for r in recs if r["verdict"] in ("landed", "repair") and r["task"] == task]
    return landed[-1] if landed else None


def venv_env():
    """Every worktree uses the main clone's .venv; a try cannot change the dependencies anyway."""
    common = pathlib.Path(git("rev-parse", "--path-format=absolute", "--git-common-dir")).parent
    return {"UV_PROJECT_ENVIRONMENT": str(common / ".venv"), **os.environ}


def evaluate(root, split, out):
    """Run the evaluator in `root` on `root`/solution. X_EVAL_ON=nano4 runs the committed HEAD of `root` on the cluster."""
    out = pathlib.Path(out).resolve()
    cmd = ["task/eval.py", "--solution", "solution", "--split", split, "--out"]
    if os.environ.get("X_EVAL_ON") == "nano4":
        gpu = shlex.split(os.environ.get("X_GPU_ARGS", "--gpus 1 --time 00:30:00"))
        with tempfile.TemporaryDirectory() as d:
            p = subprocess.run(["bash", "tools/nano4/gpu.sh", *gpu, "--pull", d, "--", "python", *cmd, "out/result.json"], cwd=root)
            if p.returncode == 0:
                shutil.copy(pathlib.Path(d) / "result.json", out)
    else:
        p = subprocess.run(["uv", "run", "--frozen", "python", *cmd, str(out)], cwd=root, env=venv_env())
    if p.returncode or not out.exists():
        die(f"the evaluator itself failed on split {split} (rc={p.returncode}); this is not a score", 3)
    return json.loads(out.read_text())


def slug_branch(branch):
    m = re.fullmatch(r"try/([a-z0-9-]+)/([a-z0-9-]+)", branch)
    return m.groups() if m else die(f"not a try/<who>/<slug> branch: {branch}")


def fmt(r):
    return "INVALID: " + "; ".join(r["reasons"]) if not r["valid"] else f"{r['score']:.4f}  {json.dumps(r['metrics'])}"


def cmd_setup(a):
    if not re.fullmatch(r"[a-z0-9]{2,12}", a.who):
        die("--who: 2-12 characters, a-z and 0-9")
    git("config", "compressloop.who", a.who)
    git("config", "core.hooksPath", ".githooks")
    if subprocess.run(["uv", "sync", "--frozen"], cwd=ROOT).returncode:
        die("uv sync failed")
    print(f"ready as {a.who}; next: ./x check")


def cmd_new(a):
    if not re.fullmatch(r"[a-z0-9-]{3,40}", a.slug):
        die("slug: 3-40 characters, a-z, 0-9 and -")
    me = who()
    git("fetch", "-q", "--prune", "origin")
    taken = [b for b in git("for-each-ref", "--format=%(refname:lstrip=3)", "refs/remotes/origin/try").splitlines()
             if b.endswith("/" + a.slug)]
    if taken:
        die(f"slug already used: {taken[0]}. See ./x board")
    branch = f"try/{me}/{a.slug}"
    common = pathlib.Path(git("rev-parse", "--path-format=absolute", "--git-common-dir")).parent
    wt = common.parent / f"{common.name}-wt" / a.slug
    git("worktree", "add", "-q", "--no-track", "-b", branch, str(wt), "origin/main")
    git("commit", "-q", "--allow-empty", "-m", f"idea: {a.idea}", cwd=wt)
    git("push", "-q", "-u", "origin", branch, cwd=wt)
    print(f"claimed {branch}\nwork in: {wt}")


def short(ref):
    p = git("rev-parse", "--short", ref, check=False)
    return p.stdout.strip() if p.returncode == 0 else "?"


def full(ref):
    p = git("rev-parse", ref, check=False)
    return p.stdout.strip() if p.returncode == 0 else ""


def cmd_eval(a):
    git("fetch", "-q", "--prune", "origin")
    if git("diff", "--name-only", "origin/main", "--", "task", check=False).stdout.strip():
        print("x: task/ differs from origin/main; merge main or undo your edit. `land` will use main's copy.", file=sys.stderr)
    runs = ROOT / ".runs"
    runs.mkdir(exist_ok=True)
    out = runs / f"{now():%Y%m%dT%H%M%S}-{git('rev-parse', '--short', 'HEAD')}.json"
    task = task_hash("origin/main")
    b = best(records(), task)
    r = evaluate(ROOT, "dev", out)
    print(f"dev    {fmt(r)}")
    print(f"scored HEAD {short('HEAD')} (solution {short('HEAD:solution')}) on task {task[:10]}")
    if b:
        print(f"main   gate {b['gate']['score']:.4f}  dev {b['dev']['score']:.4f}  {b['slug']} ({b['who']})  at {short('origin/main')}")
        if b.get("solution") and b["solution"] == full("HEAD:solution"):
            print("x: this solution/ is already the best on main; a land of it changes nothing.", file=sys.stderr)
    else:
        print(f"main   no landed record on this task version yet  at {short('origin/main')}")
    dirty = git("status", "--porcelain", "--untracked-files=all", check=False).stdout.splitlines()
    if dirty:
        print(f"x: uncommitted changes ({len(dirty)} files); land will refuse this tree, so this number is not landable",
              file=sys.stderr)


def write_record(wt, rec, message):
    path = wt / "results" / f"{rec['id']}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(rec, indent=1, sort_keys=True, allow_nan=False) + "\n")
    git("add", str(path.relative_to(wt)), cwd=wt)
    return message


def push_main(wt, judged):
    """True on a push, False when main moved since `judged` (a race, whatever git printed), else die."""
    if os.getppid() != PARENT:
        die("the process that started this judge is gone; nothing was pushed", 6)
    p = git("push", "-q", "origin", "HEAD:main", cwd=wt, check=False, env={"X_LAND": "1"})
    if p.returncode == 0:
        return True
    git("fetch", "-q", "origin", cwd=wt)
    if git("rev-parse", "origin/main", cwd=wt) != judged:
        return False
    die(f"push to main failed:\n{p.stderr.strip()}")


def push_record(wt, rec):
    for _ in range(10):
        git("fetch", "-q", "origin", cwd=wt)
        git("reset", "-q", "--hard", "origin/main", cwd=wt)
        base = git("rev-parse", "HEAD", cwd=wt)
        msg = write_record(wt, rec, f"{rec['verdict']} {rec['slug']}: {rec['reason']}")
        git("commit", "-q", "-m", msg, cwd=wt)
        if push_main(wt, base):
            return
    die("could not push the record to main after 10 tries")


def base_record(branch, sha, main, cwd):
    owner, slug = slug_branch(branch)
    ideas = git("log", "--format=%s", "--grep=^idea: ", f"{main}..{sha}", cwd=cwd).splitlines()
    t = now()
    return dict(id=f"{t:%Y%m%dT%H%M%SZ}-{owner}-{slug}", time=t.isoformat(timespec="seconds"), who=owner, slug=slug,
                branch=branch, sha=sha, main=main, task=task_hash(main, cwd),
                idea=ideas[-1].removeprefix("idea: ") if ideas else "")


class MainWorktree:
    """A throwaway checkout of origin/main, so the judge is main's code and never the candidate's."""

    def __enter__(self):
        git("fetch", "-q", "--prune", "origin")
        self.tmp = tempfile.mkdtemp(prefix=f"x-land-{os.getpid()}-")
        self.path = pathlib.Path(self.tmp) / "wt"
        git("worktree", "add", "-q", "--detach", str(self.path), "origin/main")
        return self.path

    def __exit__(self, *_):
        git("worktree", "remove", "--force", str(self.path), check=False)
        shutil.rmtree(self.tmp, ignore_errors=True)


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def prune_land_worktrees():
    """Remove worktrees of a land that died: ours by name, and only when the owning process is gone."""
    tmp = pathlib.Path(tempfile.gettempdir())
    for line in git("worktree", "list", "--porcelain", check=False).stdout.splitlines():
        if not line.startswith("worktree "):
            continue
        path = pathlib.Path(line[9:])
        m = re.fullmatch(r"x-land-(\d+)-.+", path.parent.name)
        if path.name != "wt" or not m or path.parent.parent != tmp or alive(int(m.group(1))):
            continue
        git("worktree", "remove", "--force", str(path), check=False)
        shutil.rmtree(path.parent, ignore_errors=True)


def _stop(signum, _frame):
    raise SystemExit(128 + signum)


def run_judge(wt, branch, sha):
    """Run the judge in its own session so a signal here takes its whole tree down with it."""
    p = subprocess.Popen([sys.executable, str(wt / "x"), "_judge", branch, sha], cwd=wt, start_new_session=True)
    try:
        return p.wait()
    except BaseException:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        p.wait()
        raise


def current_try():
    branch = git("rev-parse", "--abbrev-ref", "HEAD")
    slug_branch(branch)
    if git("status", "--porcelain"):
        die("commit your changes first")
    git("push", "-q", "origin", branch)
    return branch, git("rev-parse", "HEAD")


def cmd_land(a):
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, _stop)
    branch, sha = current_try()
    prune_land_worktrees()
    for _ in range(5):
        with MainWorktree() as wt:
            rc = run_judge(wt, branch, sha)
        if rc != RACE:
            sys.exit(rc)
        print("x: main moved while judging; judging again on the new main")
    die("main kept moving; run ./x land again")


def run_solution_tests(root):
    """The repo's own tests that concern solution/, run on `root`'s tree. None when the repo has none.

    A test failure is a verdict (the try is refused); the tests not running at all is not, so it exits 3.
    """
    if not (root / "tests").is_dir():
        return None
    try:
        p = subprocess.run(["uv", "run", "--frozen", "python", "-m", "pytest", "-q", "-m", "solution", "tests"],
                           cwd=root, env=venv_env(), capture_output=True, text=True, timeout=TEST_TIMEOUT)
    except subprocess.TimeoutExpired:
        die(f"the tests that concern solution/ did not finish in {TEST_TIMEOUT} s; not a score", 3)
    out = p.stdout + p.stderr
    if p.returncode == 5:
        return None
    if p.returncode not in (0, 1):
        print(out[-3000:], file=sys.stderr)
        die(f"the tests that concern solution/ could not run (pytest rc={p.returncode}); not a score", 3)
    failed = re.findall(r"^(?:FAILED|ERROR) (\S+)", out, re.M)
    passed = re.search(r"(\d+) passed", out)
    return {"passed": int(passed.group(1)) if passed else 0, "failed": failed, "output": out}


def cmd_judge(a):
    """Runs from main's checkout. Merges the candidate, scores the merged tree, then lands or rejects it."""
    main = git("rev-parse", "HEAD")
    rec = base_record(a.branch, a.sha, main, ROOT)
    recs = records(main)
    same = [r for r in recs if r.get("sha") == a.sha and r.get("task") == rec["task"]
            and r["verdict"] == "rejected"]
    if same:
        die(f"{a.sha[:12]} was already rejected on this task version ({same[-1]['reason']}); commit a change first")
    b = best(recs, rec["task"])
    main_tests = run_solution_tests(ROOT)
    if main_tests and main_tests["failed"]:
        print(f"main   tests failing: {', '.join(main_tests['failed'])}")
    if git("merge", "-q", "--no-ff", "-m", f"land {rec['slug']}", a.sha, check=False).returncode:
        die("merge conflict with main: merge origin/main into your branch, rerun ./x eval, then ./x land")
    changed = git("diff", "--no-renames", "--name-only", main, "HEAD").splitlines()
    outside = [p for p in changed if not p.startswith(EDITABLE)]
    if outside:
        die(f"a try may only change {', '.join(EDITABLE)}; it also changes: {', '.join(outside)}")
    if not any(p.startswith("solution/") for p in changed) and b:
        die("nothing in solution/ changed")
    tests = run_solution_tests(ROOT)
    if tests is not None:
        rec["tests"] = {"passed": tests["passed"], "failed": tests["failed"]}
        if tests["failed"]:
            rec.update(verdict="rejected", reason="solution tests fail: " + ", ".join(tests["failed"]))
            push_record(ROOT, rec)
            print(f"REJECTED {rec['reason']}")
            sys.exit(4)
        print(f"tests  {tests['passed']} passed")
    repair = bool(main_tests and main_tests["failed"])
    rec["solution"] = full("HEAD:solution")
    with tempfile.TemporaryDirectory() as d:
        for split in ("dev", "gate"):
            rec[split] = evaluate(ROOT, split, pathlib.Path(d) / f"{split}.json")
            print(f"{split:<6} {fmt(rec[split])}")
            if not rec[split]["valid"]:
                break
    dirty = git("status", "--porcelain", "--untracked-files=no")
    if dirty:
        die(f"the evaluation modified tracked files, so its score does not count:\n{dirty}")
    rec["merged"] = git("rev-parse", "HEAD")
    gain = task_conf(ROOT)["min_gain"]
    failed = next((s for s in ("dev", "gate") if s in rec and not rec[s]["valid"]), None)
    if failed:
        rec.update(verdict="rejected", reason=f"{failed} invalid: {'; '.join(rec[failed]['reasons'])}")
    elif b and rec["gate"]["score"] < b["gate"]["score"] * (1 + gain):
        if repair and rec["gate"]["score"] >= b["gate"]["score"] * (1 - gain):
            rec.update(verdict="repair", repaired=main_tests["failed"],
                       reason=f"repair: main fails {', '.join(main_tests['failed'])}, this passes them; "
                              f"gate {rec['gate']['score']:.4f} vs best {b['gate']['score']:.4f}")
        else:
            rec.update(verdict="rejected", reason=f"gate {rec['gate']['score']:.4f} vs best {b['gate']['score']:.4f}, "
                                                  f"needs +{gain:.1%}" + (f"; a repair must stay within "
                                                  f"{b['gate']['score'] * (1 - gain):.4f}" if repair else ""))
    else:
        rec.update(verdict="landed", reason=f"gate {b['gate']['score'] if b else 0:.4f} -> {rec['gate']['score']:.4f}"
                                             + (f"; also a repair for {', '.join(main_tests['failed'])}"
                                                if repair else ""))
    if rec["verdict"] == "rejected":
        push_record(ROOT, rec)
        print(f"REJECTED {rec['reason']}")
        sys.exit(4)
    msg = write_record(ROOT, rec, f"land {rec['slug']}: {rec['reason']}")
    git("commit", "-q", "--amend", "-m", msg)
    if not push_main(ROOT, main):
        sys.exit(RACE)
    print(f"LANDED {rec['reason']}")


def cmd_drop(a):
    branch, sha = current_try()
    with MainWorktree() as wt:
        rec = base_record(branch, sha, git("rev-parse", "HEAD", cwd=wt), wt)
        rec.update(verdict="dropped", reason=a.reason)
        push_record(wt, rec)
    print(f"dropped {rec['slug']}: {a.reason}")


def cmd_board(a):
    git("fetch", "-q", "--prune", "origin")
    recs, task = records(), task_hash("origin/main")
    b = best(recs, task)
    print(f"task {task[:10]}  best " + (f"gate {b['gate']['score']:.4f}  dev {b['dev']['score']:.4f}  {b['slug']} ({b['who']})" if b else "none yet"))
    closed = {r["branch"] for r in recs if r["verdict"] in ("landed", "repair", "dropped")}
    print("\nopen tries (read before you start something):")
    fmtref = "--format=%(refname:lstrip=3)|%(committerdate:unix)"
    for line in git("for-each-ref", fmtref, "refs/remotes/origin/try").splitlines():
        name, ts = line.split("|")
        if name in closed:
            continue
        hours = (now().timestamp() - int(ts)) / 3600
        idea = git("log", "--format=%s", "--grep=^idea: ", f"origin/main..origin/{name}").splitlines()
        stale = "  STALE, free to take over under a new slug" if hours > STALE_HOURS else ""
        print(f"  {name}  {hours:.1f}h idle  {idea[-1].removeprefix('idea: ') if idea else ''}{stale}")
    print("\nresults, newest first:")
    for r in reversed(recs[-a.n:]):
        old = "" if r["task"] == task else "  [older task version, not comparable]"
        print(f"  {r['time'][5:16]}  {r['verdict']:<8} {r['slug']} ({r['who']}): {r['reason']}{old}\n{'':16}idea: {r['idea']}")


def cmd_check(a):
    for c in (["uv", "run", "--frozen", "python", "-m", "pytest", "-q", "tests"], [sys.executable, "tools/leak_scan.py"]):
        if subprocess.run(c, cwd=ROOT, env=venv_env()).returncode:
            die(f"failed: {' '.join(c)}")


def cmd_gpu(a):
    sys.exit(subprocess.run(["bash", str(ROOT / "tools/nano4/gpu.sh"), *a.rest], cwd=ROOT).returncode)


def main():
    if sys.argv[1:2] == ["gpu"]:
        cmd_gpu(argparse.Namespace(rest=sys.argv[2:]))
    ap = argparse.ArgumentParser(prog="./x")
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="command")
    p = sub.add_parser("setup", help="once per clone: your short name, git hooks, Python environment")
    p.add_argument("--who", required=True)
    p = sub.add_parser("board", help="current best, open tries, every past result and dead end")
    p.add_argument("-n", type=int, default=20)
    p = sub.add_parser("new", help="claim an idea: pushes a try/ branch and makes a worktree")
    p.add_argument("slug")
    p.add_argument("idea", help="one sentence: what changes and why the score should move")
    sub.add_parser("eval", help="score this worktree on the dev split; no limit on use")
    sub.add_parser("land", help="judge the merged result on dev + gate with main's evaluator; lands only if better")
    p = sub.add_parser("drop", help="close a try and tell everyone why it failed")
    p.add_argument("reason")
    sub.add_parser("check", help="tests and the secrets scan")
    sub.add_parser("gpu", help="run one command on nano4 under your own account: ./x gpu --help")
    p = sub.add_parser("_judge")
    p.add_argument("branch")
    p.add_argument("sha")
    if sys.argv[1:] in ([], ["help"]):
        ap.print_help()
        return
    a = ap.parse_args()
    if not shutil.which("uv"):
        die("uv is not installed: https://docs.astral.sh/uv/")
    if a.cmd not in ("setup", "check") and git("remote", "get-url", "origin", check=False).returncode:
        die("this clone has no remote called origin; see README.md")
    globals()[f"cmd_{a.cmd.lstrip('_')}"](a)


if __name__ == "__main__":
    main()
