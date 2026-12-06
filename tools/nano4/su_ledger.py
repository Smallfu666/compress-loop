"""SU accounting for nano4 research jobs.

ledger  : stdin = `sacct -X -n -P -o JobID,JobName,State,Partition,ElapsedRaw,TimelimitRaw,ReqTRES,AllocTRES,Submit`
request : --gpus N --time T [--array SPEC] [--partition P]  -> worst-case SU of one submit
Run with python3 -I. Standard library only.
"""
import argparse
import datetime as dt
import json
import pathlib
import re
import sys

GPU_RE = re.compile(r"gres/gpu(?::[^=,]+)?=(\d+)")
UNKNOWN_LIMIT_MIN = 1440


def rate(partition):
    return 100.0 if (partition or "").lower().startswith("gb200") else 60.0


def gpus_of(*tres):
    for t in tres:
        m = GPU_RE.findall(t or "")
        if m:
            return max(int(x) for x in m)
    return 0


def array_count(spec):
    spec = spec.split("%", 1)[0].strip("[]")
    n = 0
    for part in spec.split(","):
        if not part:
            continue
        step = 1
        if ":" in part:
            part, s = part.split(":", 1)
            step = int(s)
        if "-" in part:
            a, b = part.split("-", 1)
            n += len(range(int(a), int(b) + 1, step))
        else:
            n += 1
    return n


def jobid_count(jobid):
    m = re.search(r"_\[(.+)\]$", jobid)
    return array_count(m.group(1)) if m else 1


def time_minutes(t):
    days = 0
    if "-" in t:
        d, t = t.split("-", 1)
        days = int(d)
        parts = [int(x) for x in t.split(":")]
        h, m, s = (parts + [0, 0, 0])[:3]
    else:
        parts = [int(x) for x in t.split(":")]
        if len(parts) == 1:
            h, m, s = 0, parts[0], 0
        elif len(parts) == 2:
            h, m, s = 0, parts[0], parts[1]
        else:
            h, m, s = parts
    return days * 1440 + h * 60 + m + (1 if s else 0)


def limit_min(raw):
    return int(raw) if raw.isdigit() else UNKNOWN_LIMIT_MIN


def submits(path, period, seen):
    """Local submits since PERIOD_START that sacct does not show yet: the cap must count them too."""
    if not path or not period:
        return
    try:
        lines = pathlib.Path(path).read_text().splitlines()
    except OSError:
        return
    for line in lines:
        try:
            e = json.loads(line)
        except ValueError:
            continue
        jid = str(e.get("jobid", ""))
        if not jid or e.get("ts", "")[:10] < period[:10] or any(s == jid or s.startswith(jid + "_") for s in seen):
            continue
        yield e


def ledger(lines, prefix, today, submits_path="", period=""):
    out = dict(spent_su=0.0, committed_su=0.0, today_committed_su=0.0, jobs=0, pending=0, running=0,
               pending_submits=0)
    bad, seen = [], set()
    for line in lines:
        f = line.rstrip("\n").split("|")
        if len(f) < 9:
            if line.strip():
                bad.append(line.rstrip())
            continue
        seen.add(f[0])
        if not f[1].startswith(prefix):
            continue
        jobid, _, state, part, elapsed, tl, req, alloc, submit = f[:9]
        g, r, n = gpus_of(alloc, req), rate(part), jobid_count(jobid)
        state = state.split()[0]
        el = int(elapsed) if elapsed.isdigit() else 0
        worst = g * limit_min(tl) / 60.0 * r * n
        used = g * el / 3600.0 * r
        out["jobs"] += 1
        if state == "PENDING":
            out["pending"] += n
            committed = worst
        elif state in ("RUNNING", "REQUEUED", "RESIZING", "SUSPENDED", "CONFIGURING", "COMPLETING"):
            out["running"] += 1
            out["spent_su"] += used
            committed = max(worst, used)
        else:
            out["spent_su"] += used
            committed = used
        out["committed_su"] += committed
        if submit[:10] == today:
            out["today_committed_su"] += committed
    for e in submits(submits_path, period, seen):
        try:
            worst = float(e.get("gpus", 1)) * time_minutes(str(e.get("time", ""))) / 60.0 * rate(e.get("partition", ""))
        except (TypeError, ValueError):
            continue
        out["committed_su"] += worst
        out["pending_submits"] += 1
        if str(e.get("ts", ""))[:10] == today:
            out["today_committed_su"] += worst
    for k in ("spent_su", "committed_su", "today_committed_su"):
        out[k] = round(out[k], 2)
    return out, bad


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    lg = sub.add_parser("ledger")
    lg.add_argument("--prefix", required=True)
    lg.add_argument("--today", default=dt.date.today().isoformat())
    lg.add_argument("--submits", default="")
    lg.add_argument("--period", default="")
    rq = sub.add_parser("request")
    rq.add_argument("--gpus", type=int, required=True)
    rq.add_argument("--time", required=True)
    rq.add_argument("--array", default="")
    rq.add_argument("--partition", default="dev")
    a = ap.parse_args()
    if a.cmd == "ledger":
        out, bad = ledger(sys.stdin, a.prefix, a.today, a.submits, a.period)
        print(json.dumps(dict(out, bad=bad)))
    else:
        n = array_count(a.array) if a.array else 1
        su = a.gpus * time_minutes(a.time) / 60.0 * rate(a.partition) * n
        print(json.dumps(dict(request_su=round(su, 2), gpus=a.gpus, minutes=time_minutes(a.time), tasks=n)))


if __name__ == "__main__":
    main()
