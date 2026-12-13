#!/usr/bin/env python3
"""The one entry point. `./x help` lists the commands."""
import argparse
import datetime as dt
import hashlib
import json
import os
import pathlib
import re
import secrets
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


def solution_tree(commit, cwd=ROOT):
    return git("rev-parse", f"{commit}:solution", cwd=cwd, check=False).stdout.strip()


def added_at(ref, cwd=ROOT):
    """The first-parent commit that added each record still on `ref`, and its place in that history."""
    present = {pathlib.Path(n).stem for n in
               git("ls-tree", "--name-only", ref, "results/", cwd=cwd).splitlines() if n.endswith(".json")}
    where, pos, commit = {}, -1, ""
    for line in git("log", "--first-parent", "--reverse", "--format=%H", "--name-status", "--diff-filter=A",
                    "--diff-merges=first-parent", ref, "--", "results/", cwd=cwd).splitlines():
        if re.fullmatch(r"[0-9a-f]{40}", line):
            pos, commit = pos + 1, line
        elif line.startswith("A\t") and pathlib.Path(line[2:]).stem in present:
            where[pathlib.Path(line[2:]).stem] = (pos, commit)
    return where


def history(ref="origin/main", cwd=ROOT):
    """Every record still on `ref` with the commit that added it, oldest first along main's first-parent history.

    The order is the history's, not a record's `time`: three machines' clocks do not decide the best.
    """
    where = added_at(ref, cwd)
    out = []
    for name in git("ls-tree", "--name-only", ref, "results/", cwd=cwd).splitlines():
        if name.endswith(".json"):
            pos, commit = where.get(pathlib.Path(name).stem, (-1, ""))
            out.append((pos, commit, json.loads(git("show", f"{ref}:{name}", cwd=cwd))))
    return [(commit, rec) for _, commit, rec in sorted(out, key=lambda r: r[0])]


def standing(hist, task, solution):
    """The best record for `solution` on this task version, and the anchor a repair is measured against.

    The anchor is the highest landing still on main: a repair does not raise it and a revert takes its record
    off main, so a repair and a landing in turn cannot walk the score down.
    """
    scored = [(c, r) for c, r in hist if r.get("task") == task and r.get("verdict") in ("landed", "repair")]
    gates = [(r.get("gate") or {}).get("score") for _, r in scored if r["verdict"] == "landed"]
    match = [r for c, r in scored if solution_tree(c) == solution]
    return (match[-1] if match else None), max([g for g in gates if g is not None], default=None)


def orphaned(hist, task, b):
    """This task version has scores but main's solution/ is none of them: a person has to say what the best is."""
    return b is None and any(r.get("task") == task and r.get("verdict") in ("landed", "repair") for _, r in hist)


FAILURES = ("algorithmic", "contract", "infrastructure", "resource", "inconclusive")


def tree_hash(ref, path, cwd=ROOT):
    """The tree object at `path` in `ref`: a fingerprint of every file under it."""
    return git("rev-parse", f"{ref}:{path}", cwd=cwd, check=False).stdout.strip() or "none"


def reusable(r):
    """An infrastructure, resource or cancelled attempt may succeed next time: its numbers are not reused."""
    return r.get("failure") not in ("infrastructure", "resource", "inconclusive")


def earlier(hist, key):
    """The dev and gate results of an earlier attempt that measured exactly the same thing."""
    out = {}
    for _, r in reversed(hist):
        if r.get("measure_key") == key and reusable(r):
            for s in ("dev", "gate"):
                if s in r:
                    out.setdefault(s, r[s])
    return out


def already_answered(hist, key, elig):
    """The earlier rejection this land would repeat, when the same rules would judge it the same way."""
    for _, r in reversed(hist):
        f = r.get("failure")
        f = "contract" if f not in FAILURES and f is not None else f
        if r.get("measure_key") != key or r.get("verdict") != "rejected" or not reusable(r):
            continue
        was = r.get("eligibility") or {}
        if f == "algorithmic":
            return r
        if f == "contract" and was.get("tests") == elig["tests"]:
            return r
        if f is None and was == elig:
            return r
    return None


def file_hash(path):
    """One file's content, by hash. A missing file is not the same as an empty one."""
    p = pathlib.Path(path)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else "none"


def shipped(sol):
    """The files eval.py copies into the sandbox: git's view when `sol` is in a repo, else the directory."""
    sol = pathlib.Path(sol)
    p = git("ls-files", "-z", "--cached", "--others", "--exclude-standard", cwd=sol, check=False)
    names = [n for n in p.stdout.split("\0") if n] if p.returncode == 0 else None
    if names is None:
        names = [str(q.relative_to(sol)) for q in sol.rglob("*") if "__pycache__" not in q.parts]
    return sorted(n for n in names if (sol / n).is_file() or (sol / n).is_symlink())


def judged_items(root, split, one):
    """What a split judges: the dev texts `--one` picks; the gate's names are never listed."""
    if split != "dev":
        return "*"
    names = sorted(p.stem for p in (root / "task/data/dev").glob("*.txt"))
    if one is None:
        return names
    return [names[int(one)] if one.isdigit() and int(one) < len(names) else one]


def task_drift(root):
    """The task files this tree would judge with that origin/main does not have: edited and new ones, prose aside.

    `.md` is left out because it is left out everywhere else: `task_hash` names a task version by the other files,
    and `task_content` measures the same ones, so a prose edit cannot change a score.
    """
    changed = git("diff", "--name-only", "origin/main", "--", "task", cwd=root, check=False).stdout.split()
    new = git("ls-files", "--others", "--exclude-standard", "--", "task", cwd=root, check=False).stdout.split()
    return sorted(n for n in set(changed) | set(new) if not n.endswith(".md"))


def task_content(root):
    """The task files as they are on disk, prose aside; the gate by its tree object, so its texts are not read."""
    rows = [[n, file_hash(root / "task" / n)] for n in shipped(root / "task")
            if not n.endswith(".md") and not n.startswith("data/gate/")]
    return [rows, tree_hash("HEAD", "task/data/gate", root)]


def measure_key(root, solution, judged):
    """What a score depends on: the shipped files, the task and judge, the environment, and what is judged.

    Read from the files themselves, so an uncommitted change or a solution/ outside the repo gets its own key.
    """
    sol = pathlib.Path(solution)
    h = hashlib.sha256()
    for name in shipped(sol):
        p = sol / name
        h.update(name.encode() + b"\0" + (os.readlink(p) if p.is_symlink() else file_hash(p)).encode() + b"\n")
    h.update(json.dumps([task_content(root), file_hash(root / "x"), file_hash(root / "uv.lock"), file_hash(root / "pyproject.toml"),
                         "nano4" if os.environ.get("X_EVAL_ON") == "nano4" else "local", judged],
                        sort_keys=True).encode())
    return h.hexdigest()[:32]


def env_info(root):
    return {"on": "nano4" if os.environ.get("X_EVAL_ON") == "nano4" else "local",
            "device": task_conf(root).get("device"), "lock": file_hash(root / "uv.lock")[:12]}


def common_root():
    return pathlib.Path(git("rev-parse", "--path-format=absolute", "--git-common-dir")).parent


def venv_env():
    """Every worktree uses the main clone's .venv; a try cannot change the dependencies anyway."""
    return {"UV_PROJECT_ENVIRONMENT": str(common_root() / ".venv"), **os.environ}


def evaluate(root, split, out, solution="solution", extra=()):
    """Run the evaluator in `root` on `solution`. X_EVAL_ON=nano4 runs the committed HEAD of `root` on the cluster."""
    out = pathlib.Path(out).resolve()
    cmd = ["task/eval.py", "--solution", solution, "--split", split, "--out"]
    if os.environ.get("X_EVAL_ON") == "nano4":
        gpu = shlex.split(os.environ.get("X_GPU_ARGS", "--gpus 1 --time 00:30:00"))
        with tempfile.TemporaryDirectory() as d:
            p = subprocess.run(["bash", "tools/nano4/gpu.sh", *gpu, "--pull", d, "--", "python", *cmd,
                                "out/result.json", *extra], cwd=root)
            if p.returncode == 0:
                shutil.copy(pathlib.Path(d) / "result.json", out)
    else:
        p = subprocess.run(["uv", "run", "--frozen", "python", *cmd, str(out), *extra], cwd=root, env=venv_env())
    if p.returncode or not out.exists():
        die(f"the evaluator itself failed on split {split} (rc={p.returncode}); this is not a score", 3)
    return json.loads(out.read_text())


def slug_branch(branch):
    m = re.fullmatch(r"try/([a-z0-9-]+)/([a-z0-9-]+)", branch)
    return m.groups() if m else die(f"not a try/<who>/<slug> branch: {branch}")


def fmt(r, conf):
    """One line: the score, the bytes, and every quality limit next to what was measured."""
    m = r.get("metrics") or {}
    parts = []
    if m.get("packed_bytes") is not None:
        parts.append(f"packed {m['packed_bytes']:,} B")
    for label, key, limit in (("mean dNLL", "mean_dnll", "max_dnll"), ("worst dNLL", "worst_dnll", "max_item_dnll")):
        if m.get(key) is not None:
            parts.append(f"{label} {m[key]:.5f}/{conf.get(limit, '?')}")
    if m.get("max_encode_s") is not None:
        parts.append(f"enc {m['max_encode_s']} s  dec {m['max_decode_s']} s")
    if r["valid"]:
        return "  ".join([f"score {r['score']:.4f}" if r.get("score") is not None else "valid"] + parts)
    score = m.get("score_if_valid", r.get("score"))
    if score is not None:
        parts.append(f"(score {score:.4f} if it were valid, not a score)")
    return "  ".join(["INVALID"] + parts + ["reasons: " + "; ".join(r["reasons"])])


def print_items(r, split):
    """The per-text table, dev only: gate reports totals."""
    rows = (r.get("metrics") or {}).get("items_detail") or []
    if not rows:
        print(f"x: no per-text values for {split}", file=sys.stderr)
        return
    print(f"  {'#':>2}  {'text':<16}{'packed B':>12}{'dNLL':>10}{'enc s':>7}{'dec s':>7}")
    for i, it in enumerate(rows):
        print(f"  {i:>2}  {it['text'][:16]:<16}{it['packed']:>12,}{it['dnll']:>10.5f}{it['encode_s']:>7.2f}{it['decode_s']:>7.2f}")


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
    notes = wt / "notes" / f"{a.slug}.md"
    if not notes.exists():
        notes.parent.mkdir(exist_ok=True)
        notes.write_text(NOTES_TEMPLATE.format(slug=a.slug, idea=a.idea))
        git("add", str(notes.relative_to(wt)), cwd=wt)
    git("commit", "-q", "--allow-empty", "-m", f"idea: {a.idea}", cwd=wt)
    git("push", "-q", "-u", "origin", branch, cwd=wt)
    print(f"claimed {branch}\nwork in: {wt}")
    hits = skill_hits(f"{a.slug.replace('-', ' ')} {a.idea}", 1)
    if hits:
        print(f"read first: .agents/skills/{hits[0]['id']}/{hits[0]['path']}  (./x skills <words> for more)")


def short(ref):
    p = git("rev-parse", "--short", ref, check=False)
    return p.stdout.strip() if p.returncode == 0 else "?"


def full(ref):
    p = git("rev-parse", ref, check=False)
    return p.stdout.strip() if p.returncode == 0 else ""


def cmd_eval(a):
    git("fetch", "-q", "--prune", "origin")
    drift = task_drift(ROOT)
    if drift:
        shown = ", ".join(drift[:3]) + (f" and {len(drift) - 3} more" if len(drift) > 3 else "")
        die(f"task/ differs from origin/main ({shown}): merge main or undo your edit and run ./x eval again. "
            f"A score from another task version is not comparable, and `land` judges main's copy", 2)
    runs = ROOT / ".runs"
    runs.mkdir(exist_ok=True)
    out = runs / f"{now():%Y%m%dT%H%M%S}-{git('rev-parse', '--short', 'HEAD')}.json"
    task = task_hash("origin/main")
    hist = history()
    b, _ = standing(hist, task, solution_tree("origin/main"))
    extra = ["--item", a.one] if a.one else []
    solution = "solution"
    if a.solution:
        solution = str(pathlib.Path(a.solution).resolve())
        if not (pathlib.Path(solution) / "codec.py").is_file():
            die(f"{a.solution} has no codec.py")
    if os.environ.get("X_EVAL_ON") == "nano4":
        if a.one or a.solution:
            die("--one and --solution are local only: nano4 gets a fresh copy of HEAD and its own solution/")
    else:
        cache = common_root() / ".runs/refcache"
        extra += ["--refcache", str(cache)]
    key = measure_key(ROOT, solution, {"dev": judged_items(ROOT, "dev", a.one)})
    r = evaluate(ROOT, "dev", out, solution, extra)
    out.write_text(json.dumps({**r, "measure_key": key}, indent=1, sort_keys=True, allow_nan=False) + "\n")
    print(f"dev    {fmt(r, task_conf(ROOT))}")
    if a.one:
        name = ((r.get("metrics") or {}).get("items_detail") or [{}])[0].get("text", a.one)
        print(f"one text: {name}; this ratio is that text's, not the board's score")
    if a.items:
        print_items(r, "dev")
    print(f"scored HEAD {short('HEAD')} (solution {solution if a.solution else short('HEAD:solution')}) on task "
          f"{task[:10]}, measure {key[:10]}")
    if b:
        print(f"main   gate {b['gate']['score']:.4f}  dev {b['dev']['score']:.4f}  {b['slug']} ({b['who']})  at {short('origin/main')}")
        if not a.solution and solution_tree("HEAD") == solution_tree("origin/main"):
            print("x: this solution/ is already the best on main; a land of it changes nothing.", file=sys.stderr)
    else:
        print(f"main   no landed record on this task version yet  at {short('origin/main')}")
        if orphaned(hist, task, b):
            print("x: main's solution/ matches no landed record on this task version; a person has to look at it",
                  file=sys.stderr)
    dirty = git("status", "--porcelain", "--untracked-files=all", check=False).stdout.splitlines()
    if dirty:
        print(f"x: uncommitted changes ({len(dirty)} files); land will refuse this tree, so this number is not landable",
              file=sys.stderr)


def seal(rec):
    """An invalid result keeps its numbers, but never as a score, whatever the evaluator returned."""
    for split in ("dev", "gate"):
        r = rec.get(split)
        if r and not r.get("valid") and r.get("score") is not None:
            r.setdefault("metrics", {})["score_if_valid"] = r["score"]
            r["score"] = None


def reject(rec):
    """Print the verdict and what to do next: a rejected try is still open, so every exit says so."""
    print(f"REJECTED {rec['reason']}")
    print('next: fix it and run ./x land again, or close the try with ./x drop "<what killed it>"')
    sys.exit(4)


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


def own_notes(wt, sha):
    """The notes the try wrote, minus any that main changed since: a stale branch must not undo a teammate's note."""
    base = git("merge-base", "HEAD", sha, cwd=wt)

    def changed(ref, kinds):
        return set(git("diff", "--no-renames", "--name-only", f"--diff-filter={kinds}", base, ref, "--", "notes/",
                       cwd=wt).splitlines())
    return sorted(changed(sha, "AM") - changed("HEAD", "AMD"))


def push_record(wt, rec, notes_from=None):
    for _ in range(10):
        git("fetch", "-q", "origin", cwd=wt)
        git("reset", "-q", "--hard", "origin/main", cwd=wt)
        if notes_from:
            for path in own_notes(wt, notes_from):
                git("checkout", notes_from, "--", path, cwd=wt)
        base = git("rev-parse", "HEAD", cwd=wt)
        msg = write_record(wt, rec, f"{rec['verdict']} {rec['slug']}: {rec['reason']}")
        git("commit", "-q", "-m", msg, cwd=wt)
        if push_main(wt, base):
            return
    die("could not push the record to main after 10 tries")


NOTES_TEMPLATE = """# {slug}

Idea: {idea}
Ceiling: 
Drop-if: 
Criteria: 

## Numbers

## What it taught
"""


def notes_fields(sha, slug, cwd=ROOT):
    """`Key: value` lines of the try's notes; a key left empty may continue on the lines below it."""
    p = git("show", f"{sha}:notes/{slug}.md", cwd=cwd, check=False)
    out, key = {}, None
    for line in (p.stdout if p.returncode == 0 else "").splitlines():
        m = re.match(r"^(Ceiling|Drop-if|Criteria):\s*(.*?)\s*$", line)
        if m:
            key = m.group(1)
            out[key] = m.group(2)
        elif key and not out[key] and line.strip() and not line.startswith("#"):
            out[key] = line.strip()
        elif not line.strip() or line.startswith("#"):
            key = None
    return out


def base_record(branch, sha, main, cwd):
    owner, slug = slug_branch(branch)
    ideas = git("log", "--format=%s", "--grep=^idea: ", f"{main}..{sha}", cwd=cwd).splitlines()
    t = now()
    attempt = f"{t:%Y%m%dT%H%M%S%f}-{secrets.token_hex(2)}"
    return dict(v=2, id=f"{attempt}-{owner}-{slug}", attempt=attempt, time=t.isoformat(timespec="seconds"),
                who=owner, slug=slug, branch=branch, sha=sha, main=main, task=task_hash(main, cwd),
                idea=ideas[0].removeprefix("idea: ") if ideas else "", failure=None, stage=None,
                measure_key=None, env=env_info(cwd), gate_queries=0,
                ceiling=notes_fields(sha, slug, cwd).get("Ceiling") or None)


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
    tmp = pathlib.Path(tempfile.gettempdir()).resolve()  # macOS: /var is a symlink to /private/var, git reports the real path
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


def run_judge(wt, branch, sha, prior, items):
    """Run the judge in its own session so a signal here takes its whole tree down with it."""
    extra = ["--prior", str(prior)] + (["--items"] if items else [])
    p = subprocess.Popen([sys.executable, str(wt / "x"), "_judge", branch, sha, *extra], cwd=wt, start_new_session=True)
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
    tmp = tempfile.mkdtemp(prefix=f"x-prior-{os.getpid()}-")
    prior = pathlib.Path(tmp) / "prior.json"
    try:
        for _ in range(5):
            with MainWorktree() as wt:
                sys.stdout.flush()
                rc = run_judge(wt, branch, sha, prior, a.items)
            if rc != RACE:
                sys.exit(rc)
            print("x: main moved while judging; judging again on the new main", flush=True)
        die("main kept moving; run ./x land again")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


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
        die(f"tests/ has no test marked solution, so a codec that breaks one would land unjudged. "
            f"Mark the tests that concern solution/ with @pytest.mark.solution, or remove tests/", 3)
    if p.returncode not in (0, 1):
        print(out[-3000:], file=sys.stderr)
        die(f"the tests that concern solution/ could not run (pytest rc={p.returncode}); not a score", 3)
    failed = re.findall(r"^(?:FAILED|ERROR) (\S+)", out, re.M)
    if p.returncode == 1 and not failed:
        failed = ["a test pytest did not name"]
    passed = re.search(r"(\d+) passed", out)
    return {"passed": int(passed.group(1)) if passed else 0, "failed": failed, "output": out}


def cmd_judge(a):
    """Runs from main's checkout. Merges the candidate, scores the merged tree, then lands or rejects it."""
    main = git("rev-parse", "HEAD")
    rec = base_record(a.branch, a.sha, main, ROOT)
    hist = history(main)
    main_tests = run_solution_tests(ROOT)
    repair = bool(main_tests and main_tests["failed"])
    if repair:
        print(f"main   tests failing: {', '.join(main_tests['failed'])}")
    b, anchor = standing(hist, rec["task"], solution_tree(main))
    merged = git("merge", "-q", "--no-ff", "-m", f"land {rec['slug']}", a.sha, check=False)
    if merged.returncode:
        files = git("diff", "--name-only", "--diff-filter=U", check=False).stdout.split()
        git("merge", "--abort", check=False)
        die(f"merge conflict with main in: {', '.join(files) or 'a path git could not name'}. Nothing was scored. "
            f"Fix it in your worktree: `git merge origin/main`, keep your own solution/ and main's results/ and notes/, "
            f"rerun `./x eval`, then `./x land` again")
    changed = git("diff", "--no-renames", "--name-only", main, "HEAD").splitlines()
    outside = [p for p in changed if not p.startswith(EDITABLE)]
    if outside:
        die(f"a try may only change {', '.join(EDITABLE)}; it also changes: {', '.join(outside)}")
    if orphaned(hist, rec["task"], b) and not repair:
        die("main's solution/ matches no landed record on this task version (a revert or a hand edit left it "
            "without one), so there is no best to compare with. Nothing was scored: a person has to say which "
            "record is the best, or land a baseline again", 3)
    touches_solution = any(p.startswith("solution/") for p in changed)
    baseline = b is None and not repair and not touches_solution
    if not touches_solution:
        if b:
            die(f"solution/ is already the best on main ({b['slug']} by {b['who']}, gate {b['gate']['score']:.4f}); "
                f"a teammate's landing contains your change, so there is nothing to land. Drop this try and take "
                f"another idea")
        if not baseline:
            die("nothing in solution/ changed")
    conf = task_conf(ROOT)
    rec["measure_key"] = measure_key(ROOT, ROOT / "solution",
                                     {"dev": judged_items(ROOT, "dev", None), "gate": "*"})
    elig = {"tests": tree_hash("HEAD", "tests"), "best": b["id"] if b else None, "anchor": anchor, "repair": repair}
    rec["eligibility"] = elig
    same = already_answered(hist, rec["measure_key"], elig)
    if same:
        die(f"{rec['slug']} was already rejected on this task version with the same measurement "
            f"({same.get('reason')}); commit a change first")
    tests = run_solution_tests(ROOT)
    if tests is not None:
        rec["tests"] = {"passed": tests["passed"], "failed": tests["failed"]}
        if tests["failed"]:
            rec.update(verdict="rejected", failure="contract", stage="tests",
                       reason="solution tests fail: " + ", ".join(tests["failed"]))
            push_record(ROOT, rec)
            reject(rec)
        print(f"tests  {tests['passed']} passed")
    rec["solution"] = full("HEAD:solution")
    prior = json.loads(a.prior.read_text()) if a.prior and a.prior.exists() else {}
    scores = earlier(hist, rec["measure_key"])
    if not scores and prior.get("measure_key") == rec["measure_key"] and reusable(prior):
        scores = {s: prior[s] for s in ("dev", "gate") if s in prior}
    if scores:
        rec.update(scores)
        print("reused the dev/gate scores of an earlier attempt with the same measurement key")
    todo = [s for s in ("dev", "gate") if s not in rec]
    if "dev" in rec and not rec["dev"]["valid"]:
        todo = []
    if todo:
        with tempfile.TemporaryDirectory() as d:
            for split in todo:
                out = pathlib.Path(d) / f"{split}.json"
                rec[split] = evaluate(ROOT, split, out)
                if split == "gate":
                    rec["gate_queries"] += 1
                if rec[split].get("failure") == "resource":
                    print(f"{split:<6} a resource failure; retrying once", flush=True)
                    rec[split] = evaluate(ROOT, split, out)
                    if split == "gate":
                        rec["gate_queries"] += 1
                if not rec[split]["valid"]:
                    break
    failed = next((s for s in ("dev", "gate") if s in rec and not rec[s]["valid"]), None)
    if failed:
        rec.update(failure=rec[failed].get("failure") if rec[failed].get("failure") in FAILURES else "contract",
                   stage=rec[failed].get("stage") or failed)
    if a.prior:
        a.prior.write_text(json.dumps({**{s: rec[s] for s in ("dev", "gate") if s in rec},
                                       "measure_key": rec["measure_key"], "failure": rec.get("failure")}))
    seal(rec)
    for split in ("dev", "gate"):
        if split in rec:
            print(f"{split:<6} {fmt(rec[split], conf)}")
            if a.items and split == "dev":
                print_items(rec[split], split)
    dirty = git("status", "--porcelain", "--untracked-files=no")
    if dirty:
        die(f"the evaluation modified tracked files, so its score does not count:\n{dirty}")
    rec["merged"] = git("rev-parse", "HEAD")
    gain = task_conf(ROOT)["min_gain"]
    bar = b["gate"]["score"] if b else anchor
    if failed:
        rec.update(verdict="rejected", reason=f"{failed} invalid: {'; '.join(rec[failed]['reasons'])}")
    elif repair and anchor is not None and rec["gate"]["score"] < anchor * (1 - gain):
        rec.update(verdict="rejected", reason=f"gate {rec['gate']['score']:.4f} vs anchor {anchor:.4f}; "
                                              f"a repair must stay within {anchor * (1 - gain):.4f}")
    elif bar is not None and rec["gate"]["score"] < bar * (1 + gain):
        if repair:
            rec.update(verdict="repair", repaired=main_tests["failed"],
                       reason=f"repair: main fails {', '.join(main_tests['failed'])}, this passes them; "
                              f"gate {rec['gate']['score']:.4f}")
        else:
            rec.update(verdict="rejected", reason=f"gate {rec['gate']['score']:.4f} vs best {bar:.4f}, needs +{gain:.1%}")
    else:
        suffix = f"; also a repair for {', '.join(main_tests['failed'])}" if repair else ""
        if baseline:
            reason = f"baseline: the first record on this task version, gate {rec['gate']['score']:.4f}{suffix}"
        elif bar is None:
            reason = (f"first landing on this task version, no baseline recorded: "
                      f"gate {rec['gate']['score']:.4f}{suffix}")
        else:
            reason = f"gate {bar:.4f} -> {rec['gate']['score']:.4f}{suffix}"
        rec.update(verdict="landed", reason=reason)
    if rec["verdict"] == "rejected":
        push_record(ROOT, rec)
        reject(rec)
    msg = write_record(ROOT, rec, f"land {rec['slug']}: {rec['reason']}")
    git("commit", "-q", "--amend", "-m", msg)
    if not push_main(ROOT, main):
        sys.exit(RACE)
    print(f"LANDED {rec['reason']}")


def cmd_drop(a):
    branch, sha = current_try()
    slug = slug_branch(branch)[1]
    fields = notes_fields(sha, slug)
    missing = [k for k in ("Ceiling", "Drop-if") if not fields.get(k)]
    if missing:
        die(f"notes/{slug}.md has no {' and no '.join(f'`{k}:` line' for k in missing)}. Write the best score the idea "
            f"could reach and what would have killed it, commit, then drop: the next agent reads these first", 5)
    with MainWorktree() as wt:
        rec = base_record(branch, sha, git("rev-parse", "HEAD", cwd=wt), wt)
        rec.update(verdict="dropped", reason=a.reason)
        push_record(wt, rec, notes_from=sha)
    print(f"dropped {rec['slug']}: {a.reason}")


def cmd_board(a):
    git("fetch", "-q", "--prune", "origin")
    hist, task = history(), task_hash("origin/main")
    recs = [rec for _, rec in hist]
    b, _ = standing(hist, task, solution_tree("origin/main"))
    if orphaned(hist, task, b):
        print("x: main's solution/ matches no landed record on this task version; a person has to look at it",
              file=sys.stderr)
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
        text = idea[0].removeprefix('idea: ') if idea else ''
        hits = skill_hits(text, 1)
        skill = f"  [skill {hits[0]['id']}]" if hits else ""
        print(f"  {name}  {hours:.1f}h idle  {text}{stale}{skill}")
    print("\nresults, newest first:")
    notes = set(git("ls-tree", "-r", "--name-only", "origin/main", "notes/").splitlines())
    for r in reversed(recs[-a.n:]):
        old = "" if r["task"] == task else "  [older task version, not comparable]"
        print(f"  {r['time'][5:16]}  {r['verdict']:<8} {r['slug']} ({r['who']}): {r['reason']}{old}"
              f"\n{'':16}idea: {r.get('idea', '')}")
        if f"notes/{r['slug']}.md" in notes:
            print(f"{'':16}notes/{r['slug']}.md")


SKILLS = ROOT / ".agents/skills"


def skills_index():
    return json.loads((SKILLS / "INDEX.json").read_text())["skills"]


def safe_index():
    try:
        return skills_index()
    except (OSError, ValueError, KeyError):
        return []


def skill_hits(text, n=3):
    """Skills whose triggers occur in `text` as whole words, best first: a lookup, never a gate."""
    q = " ".join(re.findall(r"[a-z0-9_+./-]+", text.lower()))
    scored = []
    for s in safe_index():
        hits = sum(bool(re.search(rf"(?<![a-z0-9_]){re.escape(t.lower())}(?![a-z0-9_])", q)) for t in s["triggers"])
        hits += s["id"] in q.split()
        if hits:
            scored.append((-hits, s["id"], s))
    return [s for _, _, s in sorted(scored)[:n]]


def skills_problems():
    try:
        index = skills_index()
    except (OSError, ValueError, KeyError) as e:
        return [f"INDEX.json unreadable: {e}"]
    ids = [s["id"] for s in index]
    dirs = sorted(p.name for p in SKILLS.iterdir() if p.is_dir())
    out = [f"{d}/ has no entry in INDEX.json" for d in dirs if d not in ids]
    out += [f"{i} is in INDEX.json twice" for i in set(ids) if ids.count(i) > 1]
    for s in index:
        for rel in [s["path"], *s.get("opens", [])]:
            if not (SKILLS / s["id"] / rel).is_file():
                out.append(f"{s['id']}: {rel} does not exist")
        if not s.get("triggers"):
            out.append(f"{s['id']}: no triggers")
    return out


def cmd_skills(a):
    if a.check:
        bad = skills_problems()
        for line in bad:
            print(f"skills: {line}", file=sys.stderr)
        sys.exit(1 if bad else 0)
    hits = skill_hits(" ".join(a.words))
    if not hits:
        print("no match; start with .agents/skills/loop/SKILL.md")
    for s in hits:
        path = SKILLS / s["id"] / s["path"]
        lines = len(path.read_text().splitlines()) if path.is_file() else 0
        opens = "".join(f"\n    then {(SKILLS / s['id'] / o).relative_to(ROOT)}" for o in s.get("opens", []))
        print(f"{s['id']:<28} {path.relative_to(ROOT)}  ({lines} lines){opens}")


def cmd_check(a):
    bad = skills_problems()
    if bad:
        die("skills index out of date: " + "; ".join(bad))
    for c in (["uv", "run", "--frozen", "python", "-m", "pytest", "-q", "tests"], [sys.executable, "tools/leak_scan.py"]):
        if subprocess.run(c, cwd=ROOT, env=venv_env()).returncode:
            die(f"failed: {' '.join(c)}")


def cmd_gpu(a):
    sys.exit(subprocess.run(["bash", str(ROOT / "tools/nano4/gpu.sh"), *a.rest], cwd=ROOT).returncode)


def main():
    sys.stdout.reconfigure(line_buffering=True)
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
    p = sub.add_parser("eval", help="score this worktree on the dev split; no limit on use")
    p.add_argument("--items", action="store_true", help="a per-text table for dev")
    p.add_argument("--one", metavar="TEXT", help="score one dev text only, by index or file stem")
    p.add_argument("--solution", metavar="DIR", help="score a codec outside solution/ (a sweep lives here)")
    p = sub.add_parser("land", help="judge the merged result on dev + gate with main's evaluator; lands only if better")
    p.add_argument("--items", action="store_true", help="a per-text table for dev; gate stays totals")
    p = sub.add_parser("drop", help="close a try and tell everyone why it failed")
    p.add_argument("reason")
    sub.add_parser("check", help="tests, the secrets scan and the skills index")
    p = sub.add_parser("skills", help="which skill to read for a problem: ./x skills noise floor")
    p.add_argument("words", nargs="*")
    p.add_argument("--check", action="store_true", help="the index and the skill directories agree")
    sub.add_parser("gpu", help="run one command on nano4 under your own account: ./x gpu --help")
    p = sub.add_parser("_judge")
    p.add_argument("branch")
    p.add_argument("sha")
    p.add_argument("--prior", type=pathlib.Path)
    p.add_argument("--items", action="store_true")
    if sys.argv[1:] in ([], ["help"]):
        ap.print_help()
        return
    a = ap.parse_args()
    if not shutil.which("uv"):
        die("uv is not installed: https://docs.astral.sh/uv/")
    if a.cmd not in ("setup", "check", "skills") and git("remote", "get-url", "origin", check=False).returncode:
        die("this clone has no remote called origin; see README.md")
    globals()[f"cmd_{a.cmd.lstrip('_')}"](a)


if __name__ == "__main__":
    main()
