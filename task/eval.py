"""Frozen judge. Writes {score, valid, reasons, metrics, seconds}. Exit code 0 means "judged", also when invalid."""
import argparse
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
            raise ValueError(f"symlink in solution/: {name}")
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
                           cwd=cwd, env=env, capture_output=True, text=True, timeout=limit)
    except subprocess.TimeoutExpired:
        raise ValueError(f"{mode} took longer than {limit} s")
    if p.returncode:
        raise ValueError(f"{mode} failed: {(p.stderr.strip().splitlines() or ['no message'])[-1][:200]}")
    return time.monotonic() - t0


def roundtrip(kv, sol):
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        for sub in ("enc", "dec"):
            (d / sub).mkdir()
        np.save(d / "enc/in.npy", kv)
        te = run_half("encode", sol, d / "enc/in.npy", d / "enc/blob", d / "enc")
        size = (d / "enc/blob").stat().st_size
        shutil.move(d / "enc/blob", d / "dec/blob")
        shutil.rmtree(d / "enc")
        td = run_half("decode", sol, d / "dec/blob", d / "dec/out.npy", d / "dec")
        out = np.load(d / "dec/out.npy")
    if out.shape != kv.shape:
        raise ValueError(f"decoded shape {out.shape}, expected {kv.shape}")
    if not np.isfinite(out).all():
        raise ValueError("decoded cache has NaN or Inf")
    return out, size, te, td


class Model:
    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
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


def judge(texts, sol, model, names=None):
    code, data = solution_bytes(sol)
    if code > CONF["max_code_bytes"]:
        raise ValueError(f"solution code is {code} bytes, limit {CONF['max_code_bytes']}")
    raw = packed = 0
    dnll, te, td, items = [], [], [], []
    for i, text in enumerate(texts):
        ids = model.tokens(text)
        kv = to_bf16_grid(model.prefix_kv(ids))
        out, size, e, d = roundtrip(kv, sol)
        raw += kv.size * 2
        packed += size
        ref, got = model.nll(ids, kv), model.nll(ids, out)
        if not (np.isfinite(ref) and np.isfinite(got) and np.isfinite(got - ref)):
            raise ValueError(f"NLL is not finite (reference {ref}, decoded {got})")
        dnll.append(got - ref)
        te.append(e)
        td.append(d)
        items.append(dict(text=names[i] if names else str(i), dnll=round(float(got - ref), 5), packed=size,
                          encode_s=round(e, 2), decode_s=round(d, 2)))
    metrics = dict(mean_dnll=round(float(np.mean(dnll)), 5), worst_dnll=round(max(dnll), 5), packed_bytes=packed,
                   solution_data_bytes=data, max_encode_s=round(max(te), 2), max_decode_s=round(max(td), 2))
    if names:
        metrics["items_detail"] = items
    reasons = []
    if metrics["mean_dnll"] > CONF["max_dnll"]:
        reasons.append(f"mean dNLL {metrics['mean_dnll']} > {CONF['max_dnll']}")
    if metrics["worst_dnll"] > CONF["max_item_dnll"]:
        reasons.append(f"worst dNLL {metrics['worst_dnll']} > {CONF['max_item_dnll']}")
    score = raw / max(packed + data, 1)
    if not np.isfinite(score):
        raise ValueError(f"score is not finite: {score}")
    return score, metrics, reasons


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solution", required=True, type=pathlib.Path)
    ap.add_argument("--split", required=True, choices=["dev", "gate"])
    ap.add_argument("--out", required=True, type=pathlib.Path)
    a = ap.parse_args()
    t0 = time.monotonic()
    paths = sorted((HERE / "data" / a.split).glob("*.txt"))
    texts = [p.read_text() for p in paths]
    if not texts:
        raise RuntimeError(f"no texts for split {a.split}")
    model = Model()
    try:
        score, metrics, reasons = judge(texts, a.solution.resolve(), model,
                                        names=[p.stem for p in paths] if a.split == "dev" else None)
    except ValueError as e:
        score, metrics, reasons = None, {}, [str(e)]
    if reasons and score is not None:
        metrics["score_if_valid"] = round(score, 5)
        score = None
    res = dict(score=score, valid=not reasons, reasons=reasons, metrics=metrics, items=len(texts), split=a.split,
               device=model.dev, seconds=round(time.monotonic() - t0, 1))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
