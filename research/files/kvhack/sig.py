"""Per-item, question-agnostic eviction signals from v10's KVzap scores (prefill only, no generation)."""
import json, os, sys
sys.path.insert(0, os.getcwd())
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import harness
from harness import load_solution, check_hooks
from fp import items_for, prefill, REV

out, specs = sys.argv[1], sys.argv[2:]
tok = AutoTokenizer.from_pretrained(harness.MODEL, revision=REV)
model = AutoModelForCausalLM.from_pretrained(harness.MODEL, revision=REV, dtype=torch.bfloat16, device_map="cuda",
                                             attn_implementation="kvh").eval()
comp = load_solution("solutions/v10.py", model, tok); check_hooks(model)
import v10 as V
done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
with open(out, "a") as f:
    for spec in specs:
        sset, src = spec.split("=", 1)
        for it in items_for(src):
            iid = it["id"].split(":", 1)[1] if ":" in it["id"] else it["id"]
            if (sset, iid) in done or f"{sset}|{iid}" in done:
                continue
            ctx, kv, q, _ = prefill(model, tok, it, getattr(comp, "query_window", 64), comp.observe_prefill)
            S = comp._scores(kv).float()
            L, H, n = S.shape
            nsink = min(V.SINK, n); nbody = n - nsink; ntail = min(V.TAIL, nbody)
            body = S[:, :, nsink:nbody + nsink - ntail]          # competing slots (tail is always kept)
            flat = body.reshape(-1).sort(descending=True).values
            tot = L * H * nbody
            def thr(k):  # score of the last kept competing slot at keep k
                m = int(round(k * tot)) - L * H * ntail
                return float(flat[max(min(m, flat.numel()) - 1, 0)])
            p = torch.softmax(body, -1)                           # per-head importance distribution
            def ev(k):  # mean per-head importance mass dropped at keep k (global threshold)
                return float((p * (body < thr(k))).sum(-1).mean())
            pg = torch.softmax(body.reshape(-1), 0)
            def evg(k):
                return float(pg[body.reshape(-1) < thr(k)].sum())
            ent = float(-(p * p.clamp_min(1e-30).log()).sum(-1).mean() / torch.log(torch.tensor(float(body.shape[-1]))))
            r = dict(id=f"{sset}|{iid}", n=n, thr12=thr(.12), thr16=thr(.16), thr18=thr(.18), thr20=thr(.20),
                     ev12=ev(.12), ev16=ev(.16), ev18=ev(.18), ev20=ev(.20),
                     evg16=evg(.16), evg18=evg(.18), evg20=evg(.20), ent=ent,
                     smean=float(body.mean()), sstd=float(body.std()))
            f.write(json.dumps(r) + "\n"); f.flush()
            print(r["id"], n, "%.3f %.3f" % (r["ev16"], r["ev20"]), flush=True)
            del kv, q, S, body, p, pg; comp.seen = {}; torch.cuda.empty_cache()
print("SIG_DONE")
