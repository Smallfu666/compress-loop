"""NOT RUN YET. Per-layer sensitivity of the next-token distribution to noise in the cached K or V, on generic text.

For each segment the first part is prefilled and the last --cont tokens are scored through that cache. Then one
layer's K (or V) gets white noise of relative power eps (against the centered energy of each head, which is what a
uniform step in v10's standardized transform domain produces) and the tokens are scored again. The mean KL divided
by eps is the layer's sensitivity; steps follow as step ~ sens^-1/2, normalized to a geometric mean of 1 over K and
over V separately, so the two base steps keep their meaning.

    python tools/sens.py --out sens.pt --dump sens.json
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.fit_basis import DEV, HEAD, MODEL, MREV, cache_kv, plan  # noqa: E402


def score(model, kv, cont):
    """Log-probabilities of every next token over the continuation, through a fresh cache built from kv."""
    from transformers import DynamicCache

    cache = DynamicCache()
    for i, (k, v) in enumerate(kv):
        cache.update(k, v, i)
    n = kv[0][0].shape[2]
    pos = torch.arange(n, n + cont.shape[1], device=DEV)[None]
    with torch.no_grad():
        out = model(input_ids=cont, position_ids=pos, past_key_values=cache, use_cache=True)
    return F.log_softmax(out.logits[0].float(), -1)


def noisy(x, eps, gen):
    """x [1, heads, tokens, dim] plus white noise of power eps times each head's centered energy (sinks untouched)."""
    body = x[:, :, HEAD:].float()
    rms = (body - body.mean(2, keepdim=True)).pow(2).mean((2, 3), keepdim=True).sqrt()
    noise = torch.randn(body.shape, generator=gen, device=x.device) * rms * eps ** 0.5
    out = x.clone()
    out[:, :, HEAD:] = (body + noise).to(x.dtype)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="tensor file: sens [layers, 2] and mult [layers, 2]")
    ap.add_argument("--dump", default="")
    ap.add_argument("--segments", type=int, default=9)
    ap.add_argument("--cont", type=int, default=256)
    ap.add_argument("--max-len", type=int, default=6000)
    ap.add_argument("--eps", default="0.02,0.08")
    ap.add_argument("--clamp", default="0.5,2.5")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

    tok = AutoTokenizer.from_pretrained(MODEL, revision=MREV)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=MREV, dtype=torch.bfloat16, device_map=DEV,
                                                 attn_implementation="sdpa").eval()
    L = model.config.num_hidden_layers
    eps = [float(e) for e in a.eps.split(",")]
    kl = torch.zeros(len(eps), L, 2, dtype=torch.float64)
    gen = torch.Generator(device=DEV).manual_seed(a.seed)
    segs = plan(tok, a.segments, 1, a.seed)
    for ids, _ in segs:
        ids = ids[:a.max_len]
        ctx = torch.tensor([ids[:-a.cont]], device=DEV)
        cont = torch.tensor([ids[-a.cont:]], device=DEV)
        cache = DynamicCache()
        with torch.no_grad():
            model.model(input_ids=ctx, past_key_values=cache, use_cache=True)
        kv = [(k.clone(), v.clone()) for k, v in cache_kv(cache)]
        del cache
        ref = score(model, kv, cont)
        for e, ep in enumerate(eps):
            for l in range(L):
                for j in (0, 1):
                    mod = list(kv)
                    mod[l] = (noisy(kv[l][0], ep, gen), kv[l][1]) if j == 0 else (kv[l][0], noisy(kv[l][1], ep, gen))
                    lp = score(model, mod, cont)
                    kl[e, l, j] += float((ref.exp() * (ref - lp)).sum(-1).mean())
        print(f"segment of {len(ids)} tokens done", flush=True)
    kl /= len(segs)
    sens = (kl / torch.tensor(eps, dtype=torch.float64)[:, None, None]).mean(0).clamp_min(1e-9)
    lo, hi = (float(x) for x in a.clamp.split(","))
    mult = sens.rsqrt()
    mult = (mult / mult.log().mean(0, keepdim=True).exp()).clamp(lo, hi)
    for j, name in enumerate("KV"):
        print(f"{name} KL/eps by layer: " + " ".join(f"{float(x):.3g}" for x in sens[:, j]))
        print(f"{name} step multiplier: " + " ".join(f"{float(x):.2f}" for x in mult[:, j]))
        ratio = kl[-1, :, j] / kl[0, :, j] / (eps[-1] / eps[0]) if len(eps) > 1 else torch.ones(L)
        print(f"{name} KL(eps high)/KL(eps low) over the eps ratio, median {float(ratio.median()):.2f} (1 = linear)")
        am, gm = float(sens[:, j].mean()), float(sens[:, j].log().mean().exp())
        print(f"{name} bits per value saved by ideal per-layer steps at equal summed KL: {0.5 * torch.log2(torch.tensor(am / gm)).item():.3f}")
    torch.save(dict(sens=sens.float(), mult=mult.float(), eps=eps, segments=len(segs)), a.out)
    if a.dump:
        Path(a.dump).write_text(json.dumps(dict(kl=kl.tolist(), sens=sens.tolist(), mult=mult.tolist(), eps=eps)))


if __name__ == "__main__":
    main()
