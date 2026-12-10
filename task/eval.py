"""Frozen judge. Writes {score, valid, reasons, metrics, seconds}. Exit code 0 means "judged", also when invalid."""
import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
CONF = json.loads((HERE / "task.json").read_text())
THREAD_LIMITS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS")


class Invalid(ValueError):
    """A failure the candidate can cause: a result with `failure` and `stage`, not a crash of the judge."""

    def __init__(self, failure, stage, message):
        super().__init__(message)
        self.failure, self.stage = failure, stage


def counted(sol):
    """The files of `sol` that are counted and shipped: exactly what a commit of it would carry.

    Bytecode caches and anything else git ignores are out, so dev and gate count the same files and a codec
    cannot read a table it does not pay for.
    """
    sol = pathlib.Path(sol)
    try:
        p = subprocess.run(["git", "-C", str(sol), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                           capture_output=True, text=True)
        names = [n for n in p.stdout.split("\0") if n] if p.returncode == 0 else None
    except OSError:
        names = None
    if names is None:
        names = [str(q.relative_to(sol)) for q in sol.rglob("*") if "__pycache__" not in q.parts]
    out = []
    for name in sorted(names):
        path = sol / name
        if path.is_symlink():
            raise Invalid("contract", "size", f"symlink in solution/: {name}")
        if path.is_file():
            out.append(name)
    return out


def solution_bytes(sol):
    code = data = 0
    for name in counted(sol):
        n = (pathlib.Path(sol) / name).stat().st_size
        if pathlib.Path(name).suffix == ".py":
            code += n
        else:
            data += n
    return code, data


def ship(sol, dst):
    """Copy the counted files, and only those, into the sandbox."""
    dst = pathlib.Path(dst)
    dst.mkdir(parents=True)
    for name in counted(sol):
        target = dst / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pathlib.Path(sol) / name, target)


def run_half(mode, sol, src, dst, cwd):
    """One half in a sandbox: its own copy of solution/, an empty HOME and TMPDIR, writes only in cwd."""
    t0 = time.monotonic()
    limit = CONF["max_seconds_per_item"]
    cwd = pathlib.Path(cwd)
    ship(sol, cwd / "sol")
    home = cwd / "home"
    (home / ".cache").mkdir(parents=True)
    (cwd / "tmp").mkdir()
    env = {k: os.environ[k] for k in ("PATH", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", *THREAD_LIMITS)
           if k in os.environ}
    env.update(HOME=str(home), TMPDIR=str(cwd / "tmp"), XDG_CACHE_HOME=str(home / ".cache"),
               XDG_CONFIG_HOME=str(home / ".config"), XDG_DATA_HOME=str(home / ".local/share"),
               HF_HOME=str(home / ".cache/huggingface"), HF_HUB_CACHE=str(home / ".cache/huggingface/hub"),
               PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
    try:
        p = subprocess.run([sys.executable, str(HERE / "run_codec.py"), mode, str(cwd / "sol"), str(src), str(dst)],
                           cwd=cwd, env=env, capture_output=True, text=True, errors="replace", timeout=limit)
    except subprocess.TimeoutExpired:
        raise Invalid("resource", mode, f"{mode} took longer than {limit} s")
    if p.returncode:
        last = (p.stderr.strip().splitlines() or ["no message"])[-1][:200]
        if p.returncode in (44, -9):  # 44 is run_codec's MemoryError exit, -9 is SIGKILL by the OOM killer
            raise Invalid("resource", mode, f"{mode} ran out of memory: {last}")
        if p.returncode in (42, 43) or p.returncode < 0 or (cwd / "started").exists():
            raise Invalid("contract", mode, f"{mode} failed: {last}")
        raise RuntimeError(f"{mode} child failed with rc={p.returncode}: {last}")
    return time.monotonic() - t0


def roundtrip(kv, sol):
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        for sub in ("enc", "dec"):
            (d / sub).mkdir()
        np.save(d / "enc/in.npy", kv)
        te = run_half("encode", sol, d / "enc/in.npy", d / "enc/blob", d / "enc")
        try:
            size = (d / "enc/blob").stat().st_size
        except OSError:
            raise Invalid("contract", "encode", "encode wrote no output file")
        shutil.move(d / "enc/blob", d / "dec/blob")
        shutil.rmtree(d / "enc")
        td = run_half("decode", sol, d / "dec/blob", d / "dec/out.npy", d / "dec")
        try:
            out = np.load(d / "dec/out.npy")
        except Exception as e:
            raise Invalid("contract", "decode", f"decode wrote no readable output: {e}")
    if out.shape != kv.shape:
        raise Invalid("contract", "decode", f"decoded shape {out.shape}, expected {kv.shape}")
    if not np.isfinite(out).all():
        raise Invalid("contract", "decode", "decoded cache has NaN or Inf")
    return out, size, te, td


class Model:
    def __init__(self, dev=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.dev = dev or CONF["device"]
        if self.dev != "cpu" and not (self.dev.startswith("cuda") and torch.cuda.is_available()):
            raise SystemExit(f"device {self.dev!r} is not available on this machine; task.json says {CONF['device']!r}")
        kw = dict(revision=CONF["revision"])
        self.tok = AutoTokenizer.from_pretrained(CONF["model"], **kw)
        self.lm = AutoModelForCausalLM.from_pretrained(CONF["model"], dtype=torch.float32, **kw).to(self.dev).eval()

    def tokens(self, text):
        n = CONF["prefix_tokens"] + CONF["continuation_tokens"]
        ids = self.tok(text, return_tensors="pt").input_ids[:, :n]
        if ids.shape[1] != n:
            raise RuntimeError(f"text has {ids.shape[1]} tokens, needs {n}")
        return ids.to(self.dev)

    def prefix_kv(self, ids):
        with self.torch.no_grad():
            c = self.lm(ids[:, :CONF["prefix_tokens"]], use_cache=True).past_key_values
        return np.stack([self.torch.stack([l.keys[0], l.values[0]]).cpu().numpy() for l in c.layers])

    def nll(self, ids, kv):
        """Mean NLL of the continuation after its first token, which the prefix alone predicts."""
        from transformers import DynamicCache

        t, p = self.torch, CONF["prefix_tokens"]
        cache = DynamicCache()
        for i, layer in enumerate(kv):
            k, v = (t.from_numpy(np.ascontiguousarray(a))[None].to(self.dev) for a in layer)
            cache.update(k, v, i)
        cont = ids[:, p:]
        with t.no_grad():
            logits = self.lm(cont, past_key_values=cache, use_cache=True).logits
        return t.nn.functional.cross_entropy(logits[0, :-1].float(), cont[0, 1:]).item()


def to_bf16_grid(kv):
    """Round the cache to BF16 precision: that is what is stored in practice and what the size is compared with."""
    import torch

    return torch.from_numpy(kv).to(torch.bfloat16).to(torch.float32).numpy()


class Refs(dict):
    """Reference NLLs of the uncompressed caches, kept between dev runs.

    Dev only: the gate is scored without it, so a stale or doctored entry can mislead the person tuning,
    never a landing.
    """

    def __init__(self, where=None, key=""):
        super().__init__()
        self.file = pathlib.Path(where) / f"{key}.json" if where else None
        if self.file and self.file.exists():
            try:
                self.update({str(k): float(v) for k, v in json.loads(self.file.read_text()).items()})
            except (ValueError, TypeError, AttributeError):
                self.clear()

    def of(self, name, compute):
        if name not in self:
            self[name] = float(compute())
        return self[name]

    def save(self):
        if not self.file:
            return
        try:
            self.file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.file.with_name(self.file.name + ".lock"), "a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                merged = dict(self)
                if self.file.exists():
                    try:
                        merged = {**{str(k): float(v) for k, v in json.loads(self.file.read_text()).items()},
                                  **merged}
                    except (ValueError, TypeError, AttributeError):
                        pass
                fd, tmp = tempfile.mkstemp(dir=self.file.parent, prefix=self.file.name + ".", suffix=".tmp")
                try:
                    with os.fdopen(fd, "w") as f:
                        f.write(json.dumps(merged, indent=0, sort_keys=True) + "\n")
                    os.replace(tmp, self.file)
                finally:
                    if os.path.exists(tmp):
                        os.unlink(tmp)
        except OSError:
            pass


def _installed(name):
    """The version actually imported: an updated environment must not keep an old reference NLL."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "absent"


def cache_key(split, device):
    """What the reference NLL depends on: the model, the split's texts, the device, this judge, and the environment."""
    h = hashlib.sha256()
    h.update(json.dumps([CONF["model"], CONF["revision"], CONF["prefix_tokens"], CONF["continuation_tokens"],
                         split, device]).encode())
    h.update((HERE / "task.json").read_bytes())
    h.update((HERE / "eval.py").read_bytes())
    lock = HERE.parent / "uv.lock"
    h.update(lock.read_bytes() if lock.is_file() else b"no uv.lock")
    h.update(json.dumps([_installed(n) for n in ("torch", "transformers", "numpy")]).encode())
    for p in sorted((HERE / "data" / split).glob("*.txt")):
        h.update(p.name.encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()[:32]


def select(paths, item):
    """The one text to judge, by 0-based index or by file stem."""
    if item is None:
        return paths
    if item.isdigit():
        i = int(item)
        if not 0 <= i < len(paths):
            raise SystemExit(f"--item {item}: there are {len(paths)} texts here, so 0..{len(paths) - 1}")
        return [paths[i]]
    hit = [p for p in paths if p.stem == item]
    if not hit:
        raise SystemExit(f"--item {item}: no such text; they are {', '.join(p.stem for p in paths)}")
    return hit


def judge(texts, sol, model, names=None, refs=None):
    code, data = solution_bytes(sol)
    if code > CONF["max_code_bytes"]:
        raise Invalid("contract", "size", f"solution code is {code} bytes, limit {CONF['max_code_bytes']}")
    raw = packed = 0
    dnll, te, td, items = [], [], [], []
    for i, text in enumerate(texts):
        ids = model.tokens(text)
        kv = to_bf16_grid(model.prefix_kv(ids))
        out, size, e, d = roundtrip(kv, sol)
        raw += kv.size * 2
        packed += size
        if refs is not None and names:
            ref = refs.of(names[i], lambda: model.nll(ids, kv))
        else:
            ref = model.nll(ids, kv)
        got = model.nll(ids, out)
        if not (np.isfinite(ref) and np.isfinite(got) and np.isfinite(got - ref)):
            raise Invalid("contract", "quality", f"NLL is not finite (reference {ref}, decoded {got})")
        dnll.append(got - ref)
        te.append(e)
        td.append(d)
        items.append(dict(text=names[i] if names else str(i), dnll=round(float(got - ref), 5), packed=size,
                          encode_s=round(e, 2), decode_s=round(d, 2)))
    mean_dnll, worst_dnll = float(np.mean(dnll)), float(max(dnll))
    metrics = dict(mean_dnll=round(mean_dnll, 5), worst_dnll=round(worst_dnll, 5), packed_bytes=packed,
                   solution_data_bytes=data, max_encode_s=round(max(te), 2), max_decode_s=round(max(td), 2))
    if names:
        metrics["items_detail"] = items
    reasons = []
    if mean_dnll > CONF["max_dnll"]:
        reasons.append(f"mean dNLL {mean_dnll!r} > {CONF['max_dnll']!r}")
    if worst_dnll > CONF["max_item_dnll"]:
        reasons.append(f"worst dNLL {worst_dnll!r} > {CONF['max_item_dnll']!r}")
    score = raw / max(packed + data, 1)
    if not np.isfinite(score):
        raise ValueError(f"score is not finite: {score}")
    return score, metrics, reasons


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solution", required=True, type=pathlib.Path)
    ap.add_argument("--split", required=True, choices=["dev", "gate"])
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--item", help="one text only, by index or file stem (dev only)")
    ap.add_argument("--refcache", type=pathlib.Path, help="keep the reference NLL here (dev only)")
    ap.add_argument("--device", help="score on another device (dev only)")
    a = ap.parse_args()
    if a.split != "dev" and (a.item is not None or a.refcache is not None or a.device is not None):
        raise SystemExit("--item, --refcache and --device are dev only: the gate is scored whole and without a cache")
    if a.refcache is not None and (a.refcache.resolve() == a.solution.resolve()
                                   or a.solution.resolve() in a.refcache.resolve().parents):
        raise SystemExit("--refcache must be outside the solution directory")
    t0 = time.monotonic()
    paths = select(sorted((HERE / "data" / a.split).glob("*.txt")), a.item)
    texts = [p.read_text() for p in paths]
    if not texts:
        raise RuntimeError(f"no texts for split {a.split}")
    refs = Refs(a.refcache, cache_key(a.split, a.device or CONF["device"])) if a.refcache is not None else None
    sol = a.solution.resolve()
    model = None
    failure = stage = None
    try:
        code, _ = solution_bytes(sol)  # before the model: a size failure needs no weights
        if code > CONF["max_code_bytes"]:
            raise Invalid("contract", "size", f"solution code is {code} bytes, limit {CONF['max_code_bytes']}")
        model = Model(a.device or CONF["device"])
        score, metrics, reasons = judge(texts, sol, model,
                                        names=[p.stem for p in paths] if a.split == "dev" else None, refs=refs)
        if reasons:
            failure, stage = "algorithmic", "quality"
    except Invalid as e:
        score, metrics, reasons = None, {}, [str(e)]
        failure, stage = e.failure, e.stage
    if refs is not None:
        refs.save()
    if reasons and score is not None:
        metrics["score_if_valid"] = round(score, 5)
        score = None
    res = dict(score=score, valid=not reasons, reasons=reasons, metrics=metrics, items=len(texts), split=a.split,
               device=model.dev if model else None, seconds=round(time.monotonic() - t0, 1), failure=failure,
               stage=stage)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
