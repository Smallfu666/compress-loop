"""Bounded calibration for #92. Use the same WikiText segments as fit_qk.py."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.fit_qk import FILES, MODEL, MREV, cache_kv, rope, rope_cos_sin, texts


def bounded_fit(gram, rhs, samples, sweeps=80):
    """Fit nonnegative RMS weights from sufficient statistics, one system per layer.

    Solve in unit-column coordinates. A large inverse variance in a nearly
    silent channel can amplify quantization noise. Bound its contribution by
    capping u at 32 times the inverse mean channel energy. Refit all other
    channels after each projection using cyclic coordinate descent.
    """
    g, b = gram.cpu().double(), rhs.cpu().double()
    d = b.shape[-1]
    energy = b.mean(-1, keepdim=True) / (samples * d)
    if not (torch.isfinite(g).all() and torch.isfinite(b).all() and (energy > 0).all()):
        raise ValueError("invalid calibration statistics")
    scales = g.diagonal(dim1=-2, dim2=-1).clamp_min(1e-24).sqrt()
    h = g / scales[:, :, None] / scales[:, None, :]
    h.diagonal(dim1=-2, dim2=-1).add_(1e-6)
    target = b / scales
    # A single layer-wide bound suppresses legitimately small channels in
    # layers with outliers. Constrain each channel's average contribution.
    channel_energy = (b / (samples * d)).clamp_min(1e-12 * energy)
    lo, hi = 1e-10 * scales / energy, 32 * scales / channel_energy
    x = torch.linalg.solve(h, target.unsqueeze(-1)).squeeze(-1).clamp(lo, hi)
    residual = target - (h @ x.unsqueeze(-1)).squeeze(-1)
    for _ in range(sweeps):
        for i in range(d):
            updated = (x[:, i] + residual[:, i] / h[:, i, i]).clamp(lo[:, i], hi[:, i])
            residual -= (updated - x[:, i])[:, None] * h[:, :, i]
            x[:, i] = updated
    u = (x / scales).float()
    if not (u.isfinite() & (u > 0)).all():
        raise ValueError("nonpositive or nonfinite correction")
    return u


def main(dst):
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
    tok = AutoTokenizer.from_pretrained(MODEL, revision=MREV, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=MREV, dtype=torch.bfloat16,
                                                 device_map="cuda", attn_implementation="sdpa",
                                                 local_files_only=True).eval()
    template = tok.apply_chat_template([{"role": "user", "content": "\u2063"}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
    prefix = tok(template.split("\u2063")[0], add_special_tokens=False).input_ids
    segments, buf = [], []
    for text in texts(*FILES[0]):
        buf.extend(tok(text, add_special_tokens=False).input_ids)
        if len(buf) >= 6144:
            segments.append(prefix + buf[:6144])
            buf = []
            if len(segments) == 6:
                break
    if len(segments) != 6:
        raise ValueError("incomplete WikiText calibration")
    gram = rhs = None
    count = 0
    for idx, ids in enumerate(segments):
        cache = DynamicCache()
        with torch.no_grad():
            model.model(input_ids=torch.tensor([ids], device="cuda"), past_key_values=cache, use_cache=True)
        trig = rope_cos_sin(len(ids), model.config.head_dim, "cuda")
        sq = [rope(k[0].float().transpose(0, 1), *trig, inverse=True).square().flatten(0, 1).double()
              for k, _ in cache_kv(cache)]
        del cache
        if idx == 5:
            break
        g = torch.stack([x.T @ x for x in sq])
        b = torch.stack([x.sum(0) * x.shape[1] for x in sq])
        gram, rhs = (g, b) if gram is None else (gram + g, rhs + b)
        count += sq[0].size(0)
    u = bounded_fit(gram, rhs, count)
    error = torch.stack([(x @ ul / x.shape[1] - 1).abs() for x, ul in zip(sq, u.cuda().double())])
    print(f"held-out median={error.median():.5f} p99={error.quantile(0.99):.5f} "
          f"max={error.max():.5f} u=[{u.min():.4g},{u.max():.4g}]")
    if not error.isfinite().all() or error.quantile(0.99) > 0.20:
        raise ValueError("held-out error too high for QK screen")
    torch.save({"u": u}, dst)


if __name__ == "__main__":
    main(sys.argv[1])
