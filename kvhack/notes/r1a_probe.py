"""r1a probe: does KVzap's ranking miss the rows that the model actually attends to?

One prefill of Qwen3-8B over generic (non-eval) text. For every (layer, kv_head, token) we take two numbers:

  S[l,h,t]  KVzap-Linear on the layer's input hidden states -- exactly the score v10 selects with.
  A[l,h,t]  attention mass the token actually receives: mean over the causal queries q >= t of the softmax
            weight on t, summed over the query heads of that kv head.  Question-agnostic: no question, no answer.

Then, for a keep fraction f, compare the two global top-f sets over the body (sink and tail excluded, as v10 does
before forcing them) and report how much of the total attention mass each ranking retains.  Retained mass is the
proxy for damage: a ranking that keeps the same 10% of rows but 5x less mass is what loses P.

Usage, from kvhack/ with the repo root on PYTHONPATH:
  python notes/r1a_probe.py [--out out/r1a_probe.json] [--keep 0.10,0.18,0.20] [--n 4000]
Writes JSON and prints it.  No captured KV file and no eval data are read.
"""
import argparse
import glob
import json
import os
import sys
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

import harness  # registers the "kvh" attention interface, which hands observe() the real per-layer q/k

REV = "b968826d9c46dd6066d109eabc6255188de91218"
SINK, TAIL = 4, 128
KVZAP_REPO, KVZAP_REV = "nvidia/KVzap-linear-Qwen3-8B", "bfb0a917"


def generic_text():
    """Public-ish English prose already in the tree: this repo's own docs. Never eval items."""
    parts = []
    for p in ["README.md"] + sorted(glob.glob("notes/*.md")):
        if os.path.exists(p):
            parts.append(open(p, encoding="utf-8").read())
    return "\n\n".join(parts)


def kvzap_weights():
    import safetensors.torch as st
    from huggingface_hub import hf_hub_download
    for offline in (True, False):
        try:
            src = hf_hub_download(KVZAP_REPO, "model.safetensors", revision=KVZAP_REV, local_files_only=offline)
            sd = st.load_file(src)
            n = 36
            w = torch.stack([sd[f"layers.{i}.weight"] for i in range(n)]).float()
            b = torch.stack([sd[f"layers.{i}.bias"] for i in range(n)]).float()
            return w, b, "hf"
        except Exception as e:  # noqa: BLE001 - report why, then try the next route
            err = repr(e)[:200]
    return None, None, f"unavailable: {err}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out/r1a_probe.json")
    ap.add_argument("--keep", default="0.10,0.18,0.20")
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--chunk", type=int, default=256)
    a = ap.parse_args()
    keeps = [float(x) for x in a.keep.split(",")]
    torch.cuda.synchronize(); t0 = time.time()

    tok = AutoTokenizer.from_pretrained(harness.MODEL, revision=REV, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(harness.MODEL, revision=REV, dtype=torch.bfloat16,
                                                local_files_only=True, attn_implementation="kvh").cuda().eval()
    ids = tok(generic_text(), return_tensors="pt", add_special_tokens=False).input_ids[:, :a.n].cuda()
    n = ids.shape[1]

    A, S, HID = {}, {}, {}

    def observe(li, hidden, q, k, v):
        # q [1, n, hq, d], k [1, n, hk, d], both post-RoPE; hidden [1, n, hidden]
        hq, hk, d = q.shape[2], k.shape[2], q.shape[3]
        g = hq // hk
        mass = torch.zeros(hk, n, dtype=torch.float32, device=q.device)
        kt = k[0].float().permute(1, 2, 0)  # [hk, d, n]
        for s in range(0, n, a.chunk):
            qc = q[0, s:s + a.chunk].reshape(-1, hk, g, d).permute(1, 2, 0, 3).float()  # [hk, g, c, d]
            c = qc.shape[2]
            lg = torch.matmul(qc, kt) * (d ** -0.5)  # [hk, g, c, n]
            qi = torch.arange(s, s + c, device=q.device)[:, None]
            lg = lg.masked_fill(torch.arange(n, device=q.device)[None, :] > qi, float("-inf"))
            mass += lg.softmax(-1).sum(dim=(1, 2))
            del lg
        A[li] = mass.cpu()
        HID[li] = hidden[0].float().cpu()

    harness.ST.update(mode="prefill", W=64, queries={}, masks={}, observe=observe, hidden={})
    hooks = []
    for i, layer in enumerate(model.model.layers):
        hooks.append(layer.self_attn.register_forward_pre_hook(
            lambda mod, args, kw, i=i: harness.ST["hidden"].__setitem__(i, kw["hidden_states"].clone()),
            with_kwargs=True))
    cache = DynamicCache()
    model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    for h in hooks:
        h.remove()
    harness.ST["observe"] = None
    torch.cuda.synchronize()
    fwd_s = time.time() - t0

    L, H = len(A), A[0].shape[0]
    Am = torch.stack([A[l] for l in range(L)])  # [L, H, n]
    w, b, how = kvzap_weights()
    if w is not None:
        S = torch.empty(L, H, n)
        for l in range(L):
            S[l] = F.linear(HID[l], w[l], b[l]).T
        del HID
    res = {"n": n, "layers": L, "heads": H, "kvzap": how, "forward_s": round(fwd_s, 1),
           "text_tokens": n, "sink": SINK, "tail": TAIL, "keep": {}}
    # Body only: what v10 ranks. Sink rows are coded separately, tail rows are forced after selection.
    body = slice(SINK, n - TAIL)
    Ab = Am[:, :, body]
    tot = float(Ab.double().sum())
    res["mass_concentration"] = {f"top{int(f*100)}pct_share": round(float(Ab.flatten().double().sort(descending=True)
                                                                     .values[:int(f * Ab.numel())].sum()) / tot, 4)
                                 for f in (0.01, 0.10, 0.20)}
    if w is not None:
        Sb = S[:, :, body]
        fa, fs = Ab.flatten(), Sb.flatten()
        for f in keeps:
            m = int(round(f * fa.numel()))
            ta = fa.argsort(descending=True)[:m]
            ts = fs.argsort(descending=True)[:m]
            ia = torch.zeros(fa.numel(), dtype=torch.bool); ia[ta] = True
            is_ = torch.zeros(fs.numel(), dtype=torch.bool); is_[ts] = True
            inter = int((ia & is_).sum())
            res["keep"][f"{f:.2f}"] = {
                "overlap_of_attn_top": round(inter / m, 4),
                "jaccard": round(inter / int((ia | is_).sum()), 4),
                "mass_kept_by_attn": round(float(Ab.flatten()[ta].double().sum()) / tot, 4),
                "mass_kept_by_kvzap": round(float(Ab.flatten()[ts].double().sum()) / tot, 4),
                "mass_kept_by_random": round(f, 4),
            }
        # How much of KVzap's kept mass is carried by rows it did not pick? (headroom for a better ranker)
        f = 0.10
        m = int(round(f * fa.numel()))
        ts = fs.argsort(descending=True)[:m]
        kept_mass = float(Ab.flatten()[ts].double().sum())
        best_mass = float(Ab.flatten().double().sort(descending=True).values[:m].sum())
        res["headroom_at_0.10"] = {
            "kvzap_mass": round(kept_mass / tot, 4),
            "attn_oracle_mass": round(best_mass / tot, 4),
            "dropped_mass_share_kvzap": round(1 - kept_mass / tot, 4),
            "recoverable_share_of_dropped": round((best_mass - kept_mass) / max(tot - kept_mass, 1e-9), 4),
        }
    # per-layer spread: is the miss concentrated in a few layers?
    if w is not None:
        per = []
        for l in range(L):
            al, sl = Ab[l].flatten(), Sb[l].flatten()
            mm = max(1, int(round(0.10 * al.numel())))
            ta = al.argsort(descending=True)[:mm]; tss = sl.argsort(descending=True)[:mm]
            ia = torch.zeros(al.numel(), dtype=torch.bool); ia[ta] = True
            iss = torch.zeros(sl.numel(), dtype=torch.bool); iss[tss] = True
            per.append({"l": l, "ov": round(int((ia & iss).sum()) / mm, 3),
                        "mass_kvzap": round(float(al[tss].double().sum()) / max(float(al.double().sum()), 1e-9), 4)})
        res["per_layer_at_0.10"] = per
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
