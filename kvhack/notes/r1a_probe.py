"""r1a probe: does KVzap's ranking miss the rows the model actually attends to?

One prefill of Qwen3-8B over generic (non-eval) text. For every (layer, kv_head, token) we take two numbers from
the same forward:

  kvzap[l,h,t]  KVzap-Linear on the layer's input hidden states, scored in the hidden dtype exactly as v10 does
                (solutions/v10.py observe_prefill).  This is the score v10 selects with.
  mass[l,h,t]   attention the token actually receives: mean over a fixed query subset Q of the causal softmax
                weight on t, summed over the query heads of that kv head.  Question-agnostic: no question, no
                answer, no eval item is read.  Q = every `--stride`-th query (stride 1 = all of them); the causal
                mask makes q < t contribute 0, so this is an unbiased estimate of the full mean for any stride.

Then, per keep fraction, the two global top-f sets over the body (sink 4 / tail 128 excluded, as v10 ranks them)
are compared: set overlap, and how much of the total attention mass each ranking retains.  Retained mass is the
proxy for damage at low keep.

Usage, from kvhack/ with the repo root on PYTHONPATH:
  python notes/r1a_probe.py --seq 4096 --stride 1  --out out/attn_kvzap_4k.pt
  python notes/r1a_probe.py --seq 16384 --stride 8 --out out/attn_kvzap_16k.pt
Writes the tensor file (kvzap, mass, metadata) plus out/r1a_probe_<label>.json and prints both.
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import AttentionMaskInterface, sdpa_mask
from transformers.modeling_utils import AttentionInterface

MODEL = "Qwen/Qwen3-8B"
# Same interface harness.py registers, inlined: harness imports pyarrow for the RULER parquet files, which the
# compute node's python does not have, and this probe reads no parquet at all.
ST = {"observe": None, "hidden": {}}


def _attention(module, query, key, value, attention_mask, **kw):
    if ST["observe"] is not None:
        ST["observe"](module.layer_idx, ST["hidden"].pop(module.layer_idx, None), query, key, value)
    return sdpa_attention_forward(module, query, key, value, attention_mask, **kw)


AttentionInterface.register("kvh", _attention)
AttentionMaskInterface.register("kvh", sdpa_mask)

REV = "b968826d9c46dd6066d109eabc6255188de91218"
SINK, TAIL = 4, 128
KVZAP_REPO, KVZAP_REV = "nvidia/KVzap-linear-Qwen3-8B", "bfb0a917"
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def generic_text(root, chars):
    """The repo's own markdown, deterministic order. Prose, public, and never an eval item."""
    paths = [os.path.join(root, "README.md")] + sorted(glob.glob(os.path.join(root, "kvhack", "notes", "*.md")))
    paths += sorted(glob.glob(os.path.join(root, "kvhack", "README.md")))
    paths += sorted(glob.glob(os.path.join(root, ".agents", "skills", "**", "*.md"), recursive=True))
    parts, total = [], 0
    for p in paths:
        if not os.path.exists(p):
            continue
        t = open(p, encoding="utf-8", errors="ignore").read()
        parts.append(t)
        total += len(t)
        if total >= chars:
            break
    return "\n\n".join(parts)[:chars], [os.path.relpath(p, root) for p in paths[:len(parts)]]


def kvzap_weights():
    import safetensors.torch as st
    from huggingface_hub import hf_hub_download
    err = "no route"
    for offline in (True, False):
        try:
            src = hf_hub_download(KVZAP_REPO, "model.safetensors", revision=KVZAP_REV, local_files_only=offline)
            sd = st.load_file(src)
            w = torch.stack([sd[f"layers.{i}.weight"] for i in range(36)]).float()
            b = torch.stack([sd[f"layers.{i}.bias"] for i in range(36)]).float()
            return w, b, f"{KVZAP_REPO}@{KVZAP_REV}"
        except Exception as e:  # noqa: BLE001 - keep the reason, try the online route next
            err = repr(e)[:300]
    return None, None, f"unavailable: {err}"


@torch.no_grad()
def probe(model, tok, text, n, stride, w, b, out_path, label, keeps):
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[:, :n].cuda()
    n = ids.shape[1]
    hk = model.config.num_key_value_heads
    hq = model.config.num_attention_heads
    g = hq // hk
    d = model.config.head_dim
    chunk = max(16, int((96 << 20) / (hk * g * n * 4)))  # keep each logits block near 96 MiB
    qidx = torch.arange(0, n, stride, device="cuda")
    nq = qidx.numel()
    A, S = {}, {}
    log(f"{label}: n={n} stride={stride} queries={nq} chunk={chunk} hk={hk} g={g} d={d}")

    def observe(li, hidden, q, k, v):
        h = hidden[0]
        S[li] = F.linear(h, w[li].to(h.dtype), b[li].to(h.dtype)).float().T.contiguous().cpu()  # [hk, n]
        kt = k[0].permute(0, 2, 1).float()  # [hk, d, n]  (q, k arrive as [B, H, S, D])
        qs = q[0].permute(1, 0, 2)[::stride]  # [nq, hq, d]
        mass = torch.zeros(hk, n, dtype=torch.float32, device="cuda")
        for s in range(0, nq, chunk):
            qc = qs[s:s + chunk].reshape(-1, hk, g, d).permute(1, 2, 0, 3).float()  # [hk, g, c, d]
            c = qc.shape[2]
            lg = torch.matmul(qc, kt[:, None]) * (d ** -0.5)                                 # [hk, g, c, n]
            qi = qidx[s:s + chunk][:, None]
            lg.masked_fill_(torch.arange(n, device="cuda")[None, :] > qi, float("-inf"))
            mass += lg.softmax(-1).sum(dim=(1, 2))
            del lg
        A[li] = (mass / nq).cpu()
        if li % 6 == 0:
            log(f"{label}: layer {li} done")

    ST.update(observe=observe, hidden={})
    hooks = [layer.self_attn.register_forward_pre_hook(
        lambda mod, args, kw, i=i: ST["hidden"].__setitem__(i, kw["hidden_states"].clone()),
        with_kwargs=True) for i, layer in enumerate(model.model.layers)]
    cache = DynamicCache()
    model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    for hk_ in hooks:
        hk_.remove()
    ST["observe"] = None
    torch.cuda.synchronize()
    log(f"{label}: forward + scores done, peak cuda {torch.cuda.max_memory_allocated() / (1 << 30):.1f} GiB")
    torch.cuda.empty_cache()
    L = len(A)
    Am = torch.stack([A[l] for l in range(L)])  # [L, hk, n]
    Sm = torch.stack([S[l] for l in range(L)])
    meta = {"model": MODEL, "revision": REV, "seq_len": n, "stride": stride, "queries": nq,
            "layers": L, "kv_heads": hk, "query_heads": hq, "head_dim": d, "dtype": "float32",
            "sink": SINK, "tail": TAIL, "text_source": "repo markdown (see text_files), public prose",
            "note": "shared proxy for proposer sessions; not held-out, not official evidence",
            "kvzap_source": KVZAP_REPO + "@" + KVZAP_REV}
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    torch.save({"kvzap": Sm, "mass": Am, "meta": meta}, out_path)
    digest = sha256(out_path)
    log(f"{label}: wrote {out_path} sha256={digest} size={os.path.getsize(out_path)}")

    body = slice(SINK, n - TAIL)
    Ab = Am[:, :, body]
    tot = float(Ab.double().sum())
    res = {"label": label, "tensor_file": out_path, "tensor_sha256": digest, "meta": meta, "keep": {},
           "mass_concentration": {f"top{int(f * 100)}pct_share": round(float(
               Ab.flatten().double().sort(descending=True).values[:int(f * Ab.numel())].sum()) / tot, 4)
               for f in (0.01, 0.10, 0.20)}}
    fa, fs = Ab.flatten(), Sm[:, :, body].flatten()
    for f in keeps:
        m = int(round(f * fa.numel()))
        ta = fa.argsort(descending=True)[:m]
        ts = fs.argsort(descending=True)[:m]
        ia = torch.zeros(fa.numel(), dtype=torch.bool); ia[ta] = True
        iss = torch.zeros(fs.numel(), dtype=torch.bool); iss[ts] = True
        inter = int((ia & iss).sum())
        res["keep"][f"{f:.2f}"] = {
            "overlap_of_attn_top": round(inter / m, 4),
            "jaccard": round(inter / int((ia | iss).sum()), 4),
            "mass_kept_by_attn": round(float(fa[ta].double().sum()) / tot, 4),
            "mass_kept_by_kvzap": round(float(fa[ts].double().sum()) / tot, 4),
            "mass_kept_by_random": round(f, 4),
        }
    m = int(round(0.10 * fa.numel()))
    kept = float(fa[fs.argsort(descending=True)[:m]].double().sum())
    best = float(fa.double().sort(descending=True).values[:m].sum())
    res["headroom_at_0.10"] = {"kvzap_mass": round(kept / tot, 4), "attn_oracle_mass": round(best / tot, 4),
                               "dropped_mass_share_kvzap": round(1 - kept / tot, 4),
                               "recoverable_share_of_dropped": round((best - kept) / max(tot - kept, 1e-9), 4)}
    per = []
    for l in range(L):
        al, sl = Ab[l].flatten(), Sm[l, :, body].flatten()
        mm = max(1, int(round(0.10 * al.numel())))
        ia = torch.zeros(al.numel(), dtype=torch.bool); ia[al.argsort(descending=True)[:mm]] = True
        iss = torch.zeros(sl.numel(), dtype=torch.bool); iss[sl.argsort(descending=True)[:mm]] = True
        per.append({"l": l, "ov": round(int((ia & iss).sum()) / mm, 3),
                    "mass_kvzap": round(float(al[iss].double().sum()) / max(float(al.double().sum()), 1e-9), 4)})
    res["per_layer_at_0.10"] = per
    jp = os.path.splitext(out_path)[0] + ".json"
    json.dump(res, open(jp, "w"), indent=1)
    log(f"{label}: json {jp}")
    print(json.dumps({k: res[k] for k in ("label", "tensor_sha256", "keep", "mass_concentration",
                                          "headroom_at_0.10")}, indent=1), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", type=int, default=4096)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--out", default="out/attn_kvzap_4k.pt")
    ap.add_argument("--keep", default="0.10,0.18,0.20")
    a = ap.parse_args()
    keeps = [float(x) for x in a.keep.split(",")]
    torch.backends.cuda.matmul.allow_tf32 = True
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    text, files = generic_text(root, a.seq * 8)
    log(f"text: {len(text)} chars from {len(files)} files")
    w, b, how = kvzap_weights()
    log(f"kvzap: {how}")
    if w is None:
        raise SystemExit("KVzap weights unavailable; the overlap number needs them")
    w, b = w.cuda(), b.cuda()
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, dtype=torch.bfloat16,
                                                local_files_only=True, attn_implementation="kvh").cuda().eval()
    log("model loaded")
    res = probe(model, tok, text, a.seq, a.stride, w, b, a.out, f"seq{a.seq}_s{a.stride}", keeps)
    res["text_files"] = files
    json.dump(res, open(os.path.splitext(a.out)[0] + ".json", "w"), indent=1)


if __name__ == "__main__":
    main()
