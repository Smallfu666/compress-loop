"""Fit fixed 4-bit synthesis weights on public text, with disjoint diagnostic text."""
import hashlib
from pathlib import Path
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from solutions import v46
from tools.fit_basis import MODEL, MREV, cache_kv
from tools.sens import wikitext_segments

OUT = Path("../out/temporal")
WIDTH = 2048
COUNT = 16


def matrix(w):
    w = w.contiguous().reshape(len(w), -1, 64)
    step = (w.abs().amax(-1, keepdim=True) / 7).clamp_min(1e-7).half()
    q = ((w / step.float()).round().clamp_(-7, 7) + 7).byte()
    return q[:, :, ::2] | (q[:, :, 1::2] << 4), step


def apply(x, w):
    return torch.cat([(b @ w).float() for b in x.split(2048)])


def ridge(x, y, alpha):
    g = x.T @ x
    g.diagonal().add_(len(x) * alpha)
    return torch.linalg.solve(g, x.T @ y)


def basis(x):
    # Subspace iteration with QR between steps to avoid losing the tail spectrum.
    r = v46.RANK + 96
    w = torch.randn(x.shape[1], r, device=x.device).half()
    for _ in range(3):
        y = torch.linalg.qr(apply(x, w), mode="reduced").Q.half()
        b = (x.T @ y).float()
        w = torch.linalg.qr(b, mode="reduced").Q.half()
    ev, u = torch.linalg.eigh(b.T @ b)
    assert ev[-v46.RANK] > 0
    return (u[:, -v46.RANK:].flip(1).T @ b.T) / ev[-v46.RANK:].flip(0).sqrt()[:, None]


def symbols(x, analysis):
    z = apply(x, analysis)
    q, std = v46.quantize(z)
    assert torch.equal(q, v46.unpack(v46.pack(q)))
    c = v46.levels(q)
    return (c * std.float()).half(), c, v46.neighbors(c)


@torch.no_grad()
def main():
    t = time.monotonic()
    torch.manual_seed(46)
    torch.set_float32_matmul_precision("highest")
    tok = AutoTokenizer.from_pretrained(MODEL, revision=MREV, local_files_only=True)
    data = wikitext_segments(tok, COUNT + 1, WIDTH)
    print("calibration", COUNT, WIDTH, hashlib.sha256(str(data).encode()).hexdigest(), flush=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=MREV, local_files_only=True, dtype=torch.bfloat16,
                                                attn_implementation="sdpa", device_map="cuda").eval()
    x = torch.empty((COUNT + 1) * (WIDTH - 1), 73728, device="cuda", dtype=torch.float16)
    samples = x.split(WIDTH - 1)
    for i, ids in enumerate(data):
        cache = DynamicCache()
        model(input_ids=torch.tensor([ids], device="cuda"), past_key_values=cache, use_cache=True, logits_to_keep=1)
        samples[i].copy_(v46.normalize(cache_kv(cache))[0])
        del cache
    del model
    torch.cuda.empty_cache()
    print("prefill complete", time.monotonic() - t, flush=True)
    main_rows = x[:COUNT * (WIDTH - 1)]
    packed = matrix(basis(main_rows))
    a = v46.unpack_matrix(packed).half()
    analysis = v46.analysis_matrix(a.float())
    print("basis", a.shape, time.monotonic() - t, flush=True)
    z, c, u = [torch.cat(parts) for parts in zip(*(symbols(row, analysis) for row in samples[:-1]))]
    proj = ridge(c, u, .03).half()
    innovation = u - c @ proj.float()
    # Regress the actual decoded error on the part of the neighboring codes
    # not explained by the current code. No window-boundary leakage.
    coef = torch.empty(2 * v46.LAG, x.shape[1], device=x.device)
    gram = innovation.T @ innovation
    gram.diagonal().add_(len(innovation) * .08)
    solve = torch.linalg.solve(gram, innovation.T).contiguous()
    for col in range(0, x.shape[1], 2048):
        block = slice(col, col + 2048)
        residual = main_rows[:, block].float() - (z @ a[:, block]).float()
        coef[:, block] = solve @ residual
    correction = matrix(coef)
    e = v46.unpack_matrix(correction).half()
    zh, ch, uh = symbols(samples[-1], analysis)
    errors = torch.zeros(3, device=x.device, dtype=torch.float64)
    for col in range(0, x.shape[1], 2048):
        block = slice(col, col + 2048)
        actual = samples[-1][:, block].float()
        residual = actual - (zh @ a[:, block]).float()
        after = residual - (uh - ch @ proj.float()).half() @ e[:, block]
        errors += torch.stack([v.square().sum() for v in (actual, residual, after)])
    assert torch.isfinite(errors).all() and errors[0] > 0
    print("held squared errors", errors.tolist(), (errors[1:]/errors[0]).tolist(), flush=True)
    OUT.mkdir(exist_ok=False)
    path = OUT / "assets.pt"
    torch.save(dict(center=packed, effect=correction, project=proj), path)
    assert path.stat().st_size <= 100 << 20
    print("assets", path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest(), time.monotonic()-t, flush=True)


if __name__ == "__main__":
    main()
