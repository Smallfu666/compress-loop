"""Per-layer sensitivity of the next-token distribution to noise in the cached K or V, on generic text.

For each segment the first part is prefilled and the last --cont tokens are scored through that cache. Then one
layer's K (or V) gets white noise of relative power eps (against the centered energy of each head, which is what a
uniform step in v10's standardized transform domain produces) and the tokens are scored again. The mean KL divided
by eps is the layer's sensitivity; steps follow as step ~ sens^-1/2, normalized to a geometric mean of 1 over K and
over V separately, so the two base steps keep their meaning.

    python tools/sens.py --out sens.pt --dump sens.json
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solutions.lr0 import rope, rope_cos_sin
from tools.fit_basis import DEV, FILES, HEAD, MODEL, MREV, cache_kv, plan, texts


def wikitext_segments(tok, count, length):
    repo, path, col = next(source for source in FILES if source[0] == "Salesforce/wikitext")
    marker = "\u2063"
    prompt = tok.apply_chat_template([{"role": "user", "content": marker}], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False)
    prefix = tok(prompt.split(marker)[0], add_special_tokens=False).input_ids
    size = length - len(prefix)
    if size <= 0:
        raise ValueError("--max-len must leave room for text after the chat prefix")
    segments, buf = [], []
    for text in texts(repo, path, col):
        buf.extend(tok(text, add_special_tokens=False).input_ids)
        while len(buf) >= size:
            segments.append(prefix + buf[:size])
            buf = buf[size:]
            if len(segments) == count:
                return segments
    raise ValueError(f"WikiText shard supplied only {len(segments)} complete segments")


def score(model, kv, cont):
    """Log-probabilities of every next token over the continuation, through a fresh cache built from kv."""
    from transformers import DynamicCache

    cache = DynamicCache()
    for i, (k, v) in enumerate(kv):
        cache.update(k, v, i)
    n = kv[0][0].shape[2]
    pos = torch.arange(n, n + cont.shape[1], device=cont.device)[None]
    with torch.no_grad():
        out = model(input_ids=cont, position_ids=pos, past_key_values=cache, use_cache=True)
    return F.log_softmax(out.logits[0].float(), -1)


def unit_noise(x, gen, key_rope=None):
    """Isotropic noise for non-sink rows, scaled by the head RMS in v10's pre-transform coordinates."""
    body = x[:, :, HEAD:].float()
    if key_rope is not None:
        body = rope(body, *key_rope, inverse=True)
    rms = (body - body.mean(2, keepdim=True)).pow(2).mean((2, 3), keepdim=True).sqrt()
    # An isotropic draw has the same distribution in the rotated cache coordinates.
    return torch.randn(body.shape, generator=gen, device=x.device) * rms.clamp_min(1e-6)


def step_multipliers(sens, lo, hi):
    # Shift each column in log space until its mean after clipping is zero.
    logs = -0.5 * sens.double().log()
    low, high = math.log(lo), math.log(hi)
    left, right = low - logs.amax(0), high - logs.amin(0)
    for _ in range(60):
        mid = (left + right) / 2
        positive = (logs + mid).clamp(low, high).mean(0) > 0
        left, right = torch.where(positive, left, mid), torch.where(positive, mid, right)
    return (logs + (left + right) / 2).clamp(low, high).exp()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="tensor file: sens [layers, 2] and mult [layers, 2]")
    ap.add_argument("--dump", default="")
    ap.add_argument("--segments", type=int, default=9)
    ap.add_argument("--corpus", choices=("mixed", "wikitext", "file"), default="mixed")
    ap.add_argument("--text", default="", help="plain-text file for --corpus file (no network, no chat prefix)")
    ap.add_argument("--cont", type=int, default=256)
    ap.add_argument("--max-len", type=int, default=6000)
    ap.add_argument("--eps", default="0.02,0.08")
    ap.add_argument("--clamp", default="0.5,2.5")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    eps = [float(e) for e in a.eps.split(",")]
    lo, hi = (float(x) for x in a.clamp.split(","))
    if not all(math.isfinite(e) and e > 0 for e in eps) or not (0 < lo <= 1 <= hi < math.inf):
        ap.error("eps must be positive and finite, and clamp bounds must be finite and contain 1")
    if a.segments < 1 or a.cont < 1 or a.max_len <= a.cont + HEAD + 1:
        ap.error("need positive segments and continuation length, with room for non-sink prefix tokens")
    if a.corpus == "mixed" and a.segments % len(FILES):
        ap.error("mixed segments must divide evenly across the three corpora")
    if (a.corpus == "file") != bool(a.text):
        ap.error("--text is required with --corpus file and ignored otherwise")

    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

    tok = AutoTokenizer.from_pretrained(MODEL, revision=MREV)
    if a.corpus == "wikitext":
        segs = wikitext_segments(tok, a.segments, a.max_len)
    elif a.corpus == "file":
        # Public running text from a local file: the GPU node has no dataset cache, and a sensitivity ordering
        # only needs natural English, not a particular corpus.
        ids = tok(Path(a.text).read_text(), add_special_tokens=False).input_ids
        if len(ids) < a.segments * a.max_len:
            ap.error(f"{a.text} holds {len(ids)} tokens, fewer than {a.segments} x {a.max_len}")
        segs = [ids[i * a.max_len:(i + 1) * a.max_len] for i in range(a.segments)]
    else:
        segs = [ids[:a.max_len] for ids, _ in plan(tok, a.segments, 1, a.seed)]
    if len(segs) != a.segments or min(map(len, segs)) <= a.cont + HEAD + 1:
        ap.error("corpus supplied too few segments or too few prefix tokens")
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=MREV, dtype=torch.bfloat16, device_map=DEV,
                                                 attn_implementation="sdpa").eval()
    L = model.config.num_hidden_layers
    kl = torch.zeros(len(eps), L, 2, dtype=torch.float64)
    gen = torch.Generator(device=DEV).manual_seed(a.seed)
    for ids in segs:
        start = time.monotonic()
        # Replay the token before the continuation to score its first target as well as its last.
        ctx = torch.tensor([ids[:-a.cont - 1]], device=DEV)
        cont = torch.tensor([ids[-a.cont - 1:-1]], device=DEV)
        cache = DynamicCache()
        with torch.no_grad():
            model.model(input_ids=ctx, past_key_values=cache, use_cache=True)
        kv = cache_kv(cache)
        del cache
        trig = rope_cos_sin(ctx.shape[1], kv[0][0].shape[-1], ctx.device)
        key_rope = tuple(t[HEAD:].transpose(0, 1) for t in trig)
        ref = score(model, kv, cont)
        prob = ref.exp()
        for l, pair in enumerate(kv):
            for j, x in enumerate(pair):
                noise = unit_noise(x, gen, key_rope if j == 0 else None)
                for e, ep in enumerate(eps):
                    perturbed = x.clone()
                    perturbed[:, :, HEAD:] = x[:, :, HEAD:].float() + math.sqrt(ep) * noise
                    mod = kv.copy()
                    mod[l] = (perturbed, pair[1]) if j == 0 else (pair[0], perturbed)
                    lp = score(model, mod, cont)
                    kl[e, l, j] += float((prob * (ref - lp)).sum(-1).mean())
        print(f"segment of {len(ids)} tokens done in {time.monotonic() - start:.1f}s", flush=True)
    kl /= len(segs)
    sens = (kl / torch.tensor(eps, dtype=torch.float64)[:, None, None]).mean(0).clamp_min(1e-9)
    if not sens.isfinite().all():
        raise ValueError("non-finite measured sensitivity")
    mult = step_multipliers(sens, lo, hi)
    for j, name in enumerate("KV"):
        print(f"{name} KL/eps by layer: " + " ".join(f"{float(x):.3g}" for x in sens[:, j]))
        print(f"{name} step multiplier: " + " ".join(f"{float(x):.2f}" for x in mult[:, j]))
        if len(eps) > 1:
            ratio = kl[-1, :, j] / kl[0, :, j] / (eps[-1] / eps[0])
            print(f"{name} last/first KL over last/first eps, median {float(ratio.median()):.2f} (1 = linear)")
        am, gm = float(sens[:, j].mean()), float(sens[:, j].log().mean().exp())
        bounded = (sens[:, j] * mult[:, j].square()).mean().item()
        print(f"{name} high-rate bits/kept coefficient at equal modeled KL, "
              f"unclamped saving {0.5 * math.log2(am / gm):.3f}, clamped saving {0.5 * math.log2(am / bounded):.3f}")
    torch.save(dict(sens=sens.float(), mult=mult.float(), eps=eps, segments=len(segs), corpus=a.corpus), a.out)
    if a.dump:
        Path(a.dump).write_text(json.dumps(dict(kl=kl.tolist(), sens=sens.tolist(), mult=mult.tolist(), eps=eps)))


if __name__ == "__main__":
    main()
