"""#150 step 2: byte-priced reconstruction probe.

For each panel item and each candidate arm, build the real compressed cache (compress -> torch.save -> decompress, as the
harness does), then teacher-force 16 replay windows through it: a repeat instruction, 16 cue tokens and 24 target tokens
copied from the context. Records the per-token NLL of the targets (fp32) and the archive bytes. Question-agnostic: only the
context is used. New tokens are causal among themselves and see the kept rows of each head (per-head masks), at positions
numbered from n, as in the judge.
"""
import io, json, os, sys, time
import torch
import torch.nn.functional as F

KV = os.path.expanduser("~/ivan_kvhack/sink/kvhack")
sys.path.insert(0, KV)
os.chdir(KV)
import harness  # noqa: E402
from transformers.modeling_utils import AttentionInterface  # noqa: E402

R = os.path.expanduser("~/ivan_kvhack/sink/.runs")
COMMON = dict(KVH_ASSETS=f"{R}/s1/pk/assets.pt", KVH_STEP_K="1.6", KVH_STEP_V="1.5", KVH_TAILSTEP="0.5", KVH_PRED="0",
              KVH_PACK2="0", KVH_SINK_EXACT="0", KVH_AGNOSTIC="1")
ARMS = {"gm045": dict(KVH_SCORE="kvzip+gm", KVH_KEEP="0.045", KVH_TAIL="16"),
        "gm078": dict(KVH_SCORE="kvzip+gm", KVH_KEEP="0.078", KVH_TAIL="16"),
        "k20": dict(KVH_SCORE="kvzap", KVH_KEEP="0.2", KVH_TAIL="128")}
NWIN, CUE, TGT, EDGE = 16, 16, 24, 128
REPLAY = "\n\nRepeat the text above exactly, word for word."

_orig = harness.kvh_attention


def probe_attention(module, query, key, value, attention_mask, **kw):
    if harness.ST["mode"] != "probe":
        return _orig(module, query, key, value, attention_mask, **kw)
    hq, hk, q, K = query.shape[1], key.shape[1], query.shape[2], key.shape[2]
    L0 = K - q
    m = harness.ST["masks"].get(module.layer_idx)
    if m is None:
        m = torch.ones(1, hk, L0, dtype=torch.bool, device=query.device)
    pre = m[:, :, None, None, :].expand(1, hk, hq // hk, q, L0).reshape(1, hq, q, L0)
    cau = torch.ones(q, q, dtype=torch.bool, device=query.device).tril()[None, None].expand(1, hq, q, q)
    am = torch.cat([pre, cau], -1)
    out = F.scaled_dot_product_attention(query, key, value, attn_mask=am, scale=module.scaling, enable_gqa=True)
    return out.transpose(1, 2).contiguous(), None


AttentionInterface.register("kvh", probe_attention)


def load(model, tok, arm):
    for k, v in {**COMMON, **ARMS[arm]}.items():
        os.environ[k] = v
    return harness.load_solution("solutions/v10.py", model, tok), harness.load_solution("solutions/v10.py", model, tok)


@torch.no_grad()
def build(model, tok, cc, cd, ctx):
    """Prefill + compress + save/load + decompress, exactly as harness.run_item; returns (kv list, masks, nbytes)."""
    ST = harness.ST
    ST.update(mode="prefill", W=getattr(cc, "query_window", 64), queries={}, masks={})
    hooks = []
    if hasattr(cc, "observe_prefill"):
        ST["observe"] = cc.observe_prefill
        for i, layer in enumerate(model.model.layers):
            hooks.append(layer.self_attn.register_forward_pre_hook(
                lambda mod, a, k, i=i: ST["hidden"].__setitem__(i, k["hidden_states"].clone()), with_kwargs=True))
    cache = harness.DynamicCache()
    model(input_ids=ctx, past_key_values=cache, use_cache=True, logits_to_keep=1)
    for h in hooks:
        h.remove()
    ST["observe"] = None
    kv = [(layer.keys, layer.values) for layer in cache.layers]
    queries = [ST["queries"][i] for i in range(len(kv))]
    obj = cc.compress(kv, queries, {"input_ids": ctx, "context_length": ctx.shape[1], "query_window": ST["W"]})
    buf = io.BytesIO()
    torch.save(obj, buf)
    nbytes = buf.tell()
    del obj, kv, queries, cache
    harness.check_hooks(model)
    out = cd.decompress(torch.load(io.BytesIO(buf.getvalue()), weights_only=False))
    rows, masks = [], {}
    for i, e in enumerate(out):
        rows.append((e[0].to(torch.bfloat16).contiguous(), e[1].to(torch.bfloat16).contiguous()))
        if len(e) == 3 and e[2] is not None:
            masks[i] = e[2]
    return rows, masks, nbytes


@torch.no_grad()
def probe(model, rows, masks, n, seqs):
    """seqs: list of (input ids [1,q], number of target tokens at the end). Returns per-window target NLL lists."""
    harness.ST.update(mode="probe", masks=masks)
    res = []
    for ids, nt in seqs:
        cache = harness.DynamicCache()
        for i, (k, v) in enumerate(rows):
            cache.update(k, v, i)
        q = ids.shape[1]
        pos = torch.arange(n, n + q, device="cuda")[None]
        logits = model(input_ids=ids, position_ids=pos, past_key_values=cache, use_cache=True).logits[0].float()
        lp = torch.log_softmax(logits[q - nt - 1:q - 1], -1)
        res.append((-lp.gather(1, ids[0, q - nt:, None])[:, 0]).tolist())
        del cache, logits
    harness.ST["mode"] = "prefill"
    return res


def main():
    import tools.bench2 as b2
    from transformers import AutoModelForCausalLM, AutoTokenizer
    data, out, arms = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
    limit = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    rev = "b968826d9c46dd6066d109eabc6255188de91218"
    items = b2.load_items(data, None)
    if limit:
        items = items[:limit]
    tok = AutoTokenizer.from_pretrained(harness.MODEL, revision=rev)
    model = AutoModelForCausalLM.from_pretrained(harness.MODEL, revision=rev, dtype=torch.bfloat16, device_map="cuda",
                                                 attn_implementation="kvh").eval()
    comps = {a: load(model, tok, a) for a in arms}
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["id"] for l in open(out)}
    sep = "⁣KVHSPLIT⁣"
    leak_checked = False
    with open(out, "a") as f:
        for it in items:
            if it["id"] in done:
                continue
            t0 = time.time()
            msgs = [{"role": "user", "content": it["context"] + sep + REPLAY}]
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            pre, post = prompt.split(sep)
            ctx = tok(pre, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
            rp = tok(post, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
            n = ctx.shape[1]
            lo, hi = EDGE, n - EDGE - CUE - TGT
            starts = [lo + (hi - lo) * j // (NWIN - 1) for j in range(NWIN)] if hi > lo else []
            seqs = [(torch.cat([rp, ctx[:, s:s + CUE + TGT]], 1), TGT) for s in starts]
            rec = dict(id=it["id"], n=n, starts=starts, arms={})
            for a in arms:
                rows, masks, nb = build(model, tok, *comps[a], ctx)
                rec["arms"][a] = dict(nbytes=nb, nll=probe(model, rows, masks, n, seqs))
                if not leak_checked and seqs:
                    # Changing the last target token must not change the NLL of any earlier target.
                    ids, nt = seqs[0]
                    alt = ids.clone()
                    alt[0, -1] = (alt[0, -1] + 1) % 1000
                    x = probe(model, rows, masks, n, [(ids, nt)])[0]
                    y = probe(model, rows, masks, n, [(alt, nt)])[0]
                    assert max(abs(u - v) for u, v in zip(x[:-1], y[:-1])) < 1e-3, "future-token leakage"
                    print("leak check passed", flush=True)
                    leak_checked = True
                del rows, masks
                torch.cuda.empty_cache()
            rec["orig"] = n * 147456
            rec["sec"] = time.time() - t0
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(it["id"], n, {a: rec["arms"][a]["nbytes"] for a in arms}, f"{rec['sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
