"""E1 driver: fit one fixed global basis, pack it as real int8 / 4-bit bytes, then measure P on RULER r16 and LB dev.

One `./x gpu` job runs `python kvhack/tools/e1_run.py --step all`.  Steps, each also runnable alone:

  precheck  items and the committed identity baselines must match item for item (no model, no GPU)
  fit       tools/fit_basis.py, rank 2250, public text only (never RULER/LongBench/MRCR)
  pack      tools/e1_pack.py: arm A rank 1400 int8, arm B rank 2250 4-bit, both <= 100 MiB, unpack verified
  eval      four runs, two per GPU: arm x {RULER r16 26 items, LB dev 39 items}
  summary   P per arm per set, the frozen board score, and the verdict

Nothing is tuned on the evaluation items: the basis never sees them, and the decision line is in
notes/latent-e1.md, written before this file was committed.
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))          # kvhack/tools
KVH = os.path.dirname(HERE)                                # kvhack
ROOT = os.path.dirname(KVH)                                # repo root
OUT = os.path.join(ROOT, "out")
PY = sys.executable
REV = "b968826d9c46dd6066d109eabc6255188de91218"           # Qwen/Qwen3-8B, the baseline's protocol
RULER_REV = "24adceac8a0e6532936e8d721cd9e9084d2e4686"     # simonjegou/ruler
BASE_R = os.path.join(HERE, "e1_baselines", "ruler_r16_skip2.jsonl")
BASE_L = os.path.join(HERE, "e1_baselines", "lb_dev.jsonl")
BASIS = os.path.join(os.environ.get("TMPDIR", "/tmp"), "basis_e1.pt")  # 332 MB: kept off out/, never pulled
ARMS = {"A": os.path.join(OUT, "assets_e1a.pt"), "B": os.path.join(OUT, "assets_e1b.pt")}
BOARD = {"ruler": 0.66, "lb": 0.20, "mrcr": 0.14}
MRCR_P = 63.5  # #40's own-basis rank-1400 MRCR, substituted as instructed (not re-run)
RUNS = [  # (name, set, arm, gpu)
    ("ruler_A", "ruler", "A", 0), ("lb_B", "lb", "B", 0),
    ("ruler_B", "ruler", "B", 1), ("lb_A", "lb", "A", 1),
]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def env_base(**kw):
    e = dict(os.environ, TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="8", PYTHONNOUSERSITE="1")
    e.update(kw)
    return e


def sh(cmd, name, env=None, cwd=KVH):
    """Run one step, full output to out/<name>.log, tail on failure."""
    path = os.path.join(OUT, f"{name}.log")
    t0 = time.time()
    with open(path, "w") as f:
        rc = subprocess.run(cmd, cwd=cwd, env=env or env_base(), stdout=f, stderr=subprocess.STDOUT).returncode
    log(f"{name}: rc={rc} in {time.time() - t0:.0f}s -> {path}")
    if rc != 0:
        with open(path) as f:
            sys.stderr.write("".join(f.readlines()[-15:]))
    return rc


def data(offline=True):
    """RULER 16384 and the LongBench-QA dev split, both pinned by revision."""
    from huggingface_hub import snapshot_download
    d = snapshot_download("simonjegou/ruler", repo_type="dataset", revision=RULER_REV,
                          allow_patterns=["16384/*"], local_files_only=offline)
    assert os.path.exists(os.path.join(d, "16384", "test-00000-of-00001.parquet")), d
    os.environ["KVH_DATA"] = d
    if not os.path.exists(os.path.join(KVH, "data", "bench2", "bench2-dev.jsonl")):
        rc = sh([PY, "tools/make_bench2.py"], "make_bench2", env=env_base(HF_HUB_OFFLINE="0", KVH_DATA=d))
        if rc != 0:
            return None
    return d


def precheck():
    d = data()
    if d is None:
        return 1
    rc = sh([PY, "tools/bench2.py", "--check-only", "--split", "dev", "--baseline", BASE_L], "precheck_lb")
    if rc != 0:
        return rc
    code = f"""
import json, sys
sys.path.insert(0, {KVH!r})
import harness
from tools.compare import load_rows, match_identities
items = harness.load_items([16384], 2, "kvh", 2)
ids = [dict(id=it["id"], item_hash=harness.item_identity(it)) for it in items]
base, coverage = match_identities(load_rows({BASE_R!r}), ids)
print("ruler baseline matches:", coverage, "items:", len(ids))
"""
    return sh([PY, "-c", code], "precheck_ruler", env=env_base(KVH_DATA=d))


def fit():
    # Public text only; every 10th segment is held out whole.  TF32 is enough for a basis fit and 4x faster.
    return sh([PY, "tools/fit_basis.py", "--rank", "2250", "--segments", "24", "--per-segment", "2000",
               "--out", BASIS, "--dump", os.path.join(OUT, "fit_e1.json")],
              "fit", env=env_base(CUDA_VISIBLE_DEVICES="0", HF_HUB_OFFLINE="0",
                                  TORCH_ALLOW_TF32_CUBLAS_OVERRIDE="1"))


def pack():
    return sh([PY, "tools/e1_pack.py", "--basis", BASIS, "--out-dir", OUT,
               "--json", os.path.join(OUT, "e1_assets.json")], "pack")


def eval_runs():
    procs = {}
    for name, setname, arm, gpu in RUNS:
        out = os.path.join(OUT, f"{name}.jsonl")
        e = env_base(CUDA_VISIBLE_DEVICES=str(gpu), KVH_BASIS=ARMS[arm],
                     KVH_LOG=os.path.join(OUT, f"{name}.energy.jsonl"), HF_HUB_OFFLINE="1")
        if setname == "ruler":
            cmd = [PY, "harness.py", "solutions/e1.py", "--lengths", "16384", "--skip", "2", "--per-task", "2",
                   "--revision", REV, "--out", out, "--baseline", BASE_R]
        else:
            cmd = [PY, "tools/bench2.py", "--solution", "solutions/e1.py", "--split", "dev",
                   "--revision", REV, "--out", out, "--baseline", BASE_L]
        logf = open(os.path.join(OUT, f"{name}.log"), "w")
        procs[name] = (subprocess.Popen(cmd, cwd=KVH, env=e, stdout=logf, stderr=subprocess.STDOUT), logf)
        log(f"launched {name} on gpu {gpu}")
    for name, (p, logf) in procs.items():
        rc = p.wait()
        logf.close()
        log(f"{name}: rc={rc}")
    return 0


def read_rows(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(x) for x in f if x.strip()]


def summary():
    out = {"frozen_line": {"board": "0.66*RULER + 0.20*LB + 0.14*MRCR(#40 63.5)", "dead_below": 85,
                           "edge": "85-92", "alive_above": 92},
           "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "arms": {}, "runs": {}}
    for arm, path in ARMS.items():
        a = {"assets_bytes": os.path.getsize(path) if os.path.exists(path) else None}
        if a["assets_bytes"]:
            a["assets_MiB"] = round(a["assets_bytes"] / 2**20, 2)
        out["arms"][arm] = a
    if os.path.exists(os.path.join(OUT, "e1_assets.json")):
        with open(os.path.join(OUT, "e1_assets.json")) as f:
            out["packed"] = json.load(f)
    base = {"ruler": {r["id"]: r["score"] for r in read_rows(BASE_R)},
            "lb": {r["id"]: r["score"] for r in read_rows(BASE_L)}}
    for name, setname, arm, gpu in RUNS:
        rows = read_rows(os.path.join(OUT, f"{name}.jsonl"))
        if not rows:
            continue
        b = base[setname]
        hit = [r for r in rows if r["id"] in b]
        p = 100 * sum(r["score"] for r in hit) / max(1e-9, sum(b[r["id"]] for r in hit))
        by_task = {}
        for r in hit:
            g = by_task.setdefault(r["task"], [0.0, 0.0])
            g[0] += r["score"]
            g[1] += b[r["id"]]
        out["runs"][name] = dict(
            set=setname, arm=arm, items=len(hit), items_written=len(rows), P=round(p, 2),
            ratio=round(sum(r["orig"] for r in rows) / sum(r["nbytes"] for r in rows), 2),
            t_total_mean=round(sum(r["t_total"] for r in rows) / len(rows), 2),
            by_task={k: round(100 * v[0] / v[1], 1) if v[1] else None for k, v in sorted(by_task.items())})
        e = read_rows(os.path.join(OUT, f"{name}.energy.jsonl"))
        if e:
            out["runs"][name]["kept_energy"] = dict(
                k=round(sum(x["kept_k"] for x in e) / len(e), 4),
                v=round(sum(x["kept_v"] for x in e) / len(e), 4))
            out["runs"][name]["z_bits"] = 2
    P = {}
    for arm in ARMS:
        r = out["runs"].get(f"ruler_{arm}", {}).get("P")
        l = out["runs"].get(f"lb_{arm}", {}).get("P")
        if r is not None and l is not None:
            P[arm] = round(BOARD["ruler"] * r + BOARD["lb"] * l + BOARD["mrcr"] * MRCR_P, 2)
    out["board"] = P
    out["verdict"] = {a: ("dead" if v < 85 else "edge" if v <= 92 else "alive") for a, v in P.items()}
    with open(os.path.join(OUT, "e1_summary.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", default="all",
                    choices=("all", "precheck", "fit", "pack", "eval", "summary", "data"))
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.step == "data":
        return 0 if data(offline=False) else 1
    if a.step == "precheck":
        return precheck()
    if a.step == "fit":
        return fit()
    if a.step == "pack":
        return pack()
    if a.step == "eval":
        return eval_runs()
    if a.step == "summary":
        return summary()
    t0 = time.time()
    # Data prep and the fit are independent: the fit never looks at an evaluation item.
    prep = subprocess.Popen([PY, os.path.abspath(__file__), "--step", "data"],
                            cwd=ROOT, env=env_base(HF_HUB_OFFLINE="0"),
                            stdout=open(os.path.join(OUT, "data.log"), "w"), stderr=subprocess.STDOUT)
    rc = fit()
    if rc == 0:
        rc = pack()
    prep_rc = prep.wait()
    log(f"data prep rc={prep_rc}")
    if rc == 0:
        rc = precheck()
    if rc == 0:
        rc = eval_runs()
    summary()
    log(f"all done rc={rc} in {time.time() - t0:.0f}s")
    return rc


if __name__ == "__main__":
    sys.exit(main())
