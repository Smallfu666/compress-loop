"""Question-agnostic self-check signal for per-item keep (#87 follow-up).

For each item: the context's last M tokens are probes. The prefix (all but the probes) is prefilled with
observe_prefill, compressed by v10 at each arm, decompressed, and the probes are teacher-forced through
  - the original prefix cache (teacher), and
  - each decoded prefix cache with its per-head keep mask (student).
The signal is KL(teacher || student) over the probe positions. compress() could do exactly this at judge time:
it has the cache, the context token ids (info["input_ids"]) and the model.

usage: python kl.py OUT M set=spec ...   (arms from env ARMS="name:KEY=VAL,KEY=VAL;name2:...")
"""
import io, json, os, sys, time
sys.path.insert(0, os.getcwd())
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers import AttentionInterface
import harness
from harness import ST, load_solution, check_hooks
from fp import items_for, REV

PROBE = {"on": False, "masks": {}, "P": 0}
_base = harness.kvh_attention


def probe_attention(module, query, key, value, attention_mask, **kw):
    if not PROBE["on"]:
        return _base(module, query, key, value, attention_mask, **kw)
    li, P = module.layer_idx, PROBE["P"]
    hq, hk, m, L = query.shape[1], key.shape[1], query.shape[2], key.shape[2]
    assert L == P + m, (L, P, m)
    hm = PROBE["masks"].get(li)
    pre = (hm[0] if hm is not None else torch.ones(hk, P, dtype=torch.bool, device=query.device))
    pre = pre.repeat_interleave(hq // hk, 0)[:, None, :].expand(hq, m, P)
    causal = torch.ones(m, m, dtype=torch.bool, device=query.device).tril()[None].expand(hq, m, m)
    am = torch.cat([pre, causal], -1)[None]
    out = F.scaled_dot_product_attention(query, key, value, attn_mask=am, scale=module.scaling, enable_gqa=True)
    return out.transpose(1, 2).contiguous(), None


AttentionInterface.register("kvh", probe_attention)


def arms_from_env():
    out = []
    for part in os.environ["ARMS"].split(";"):
        name, kvs = part.split(":", 1)
        out.append((name, dict(x.split("=", 1) for x in kvs.split(","))))
    return out


@torch.no_grad()
def main():
    outp, M, specs = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
    tok = AutoTokenizer.from_pretrained(harness.MODEL, revision=REV)
    model = AutoModelForCausalLM.from_pretrained(harness.MODEL, revision=REV, dtype=torch.bfloat16, device_map="cuda",
                                                 attn_implementation="kvh").eval()
    comps = []
    for name, env in arms_from_env():
        old = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        comps.append((name, load_solution("solutions/v10.py", model, tok), load_solution("solutions/v10.py", model, tok)))
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    check_hooks(model)
    done = {json.loads(l)["id"] for l in open(outp)} if os.path.exists(outp) else set()
    f = open(outp, "a")
    for spec in specs:
        sset, src = spec.split("=", 1)
        for it in items_for(src):
            iid = it["id"].split(":", 1)[1] if ":" in it["id"] else it["id"]
            key = f"{sset}|{iid}"
            if key in done:
                continue
            sep = "⁣KVHSPLIT⁣"
            prompt = tok.apply_chat_template([{"role": "user", "content": it["context"] + sep + it["question"]}],
                                             tokenize=False, add_generation_prompt=True, enable_thinking=False)
            ctx = tok(prompt.split(sep)[0], return_tensors="pt", add_special_tokens=False).input_ids.cuda()
            n = ctx.shape[1]
            P = n - M
            pre, probes = ctx[:, :P], ctx[:, P:]
            pos = torch.arange(P, n, device="cuda")[None]
            t0 = time.time()
            # prefix prefill with observe hooks (scores for the first arm's compressor; copied to the others)
            c0 = comps[0][1]
            ST.update(mode="prefill", W=getattr(c0, "query_window", 64), queries={}, masks={}, observe=c0.observe_prefill)
            hooks = [layer.self_attn.register_forward_pre_hook(
                lambda mod, a, k, i=i: ST["hidden"].__setitem__(i, k["hidden_states"].clone()), with_kwargs=True)
                for i, layer in enumerate(model.model.layers)]
            cache = DynamicCache()
            model(input_ids=pre, past_key_values=cache, use_cache=True, logits_to_keep=1)
            for h in hooks:
                h.remove()
            ST["observe"] = None
            kv = [(l.keys, l.values) for l in cache.layers]
            queries = [ST["queries"][i] for i in range(len(kv))]
            seen = {k: v.clone() for k, v in c0.seen.items()}
            blobs = []
            for name, cc, cd in comps:
                cc.seen = {k: v.clone() for k, v in seen.items()}
                obj = cc.compress(kv, queries, {"input_ids": pre, "context_length": P, "query_window": ST["W"]})
                buf = io.BytesIO(); torch.save(obj, buf); blobs.append((name, cd, buf.getvalue()))
                del obj
            # teacher: probes through the original prefix cache
            PROBE.update(on=True, masks={}, P=P)
            t_logp = F.log_softmax(model(input_ids=probes, position_ids=pos, past_key_values=cache,
                                         use_cache=True).logits[0].float(), -1)
            del cache, kv, queries
            t_top = t_logp.argmax(-1)
            rec = dict(id=key, n=n, M=M)
            for name, cd, raw in blobs:
                out = cd.decompress(torch.load(io.BytesIO(raw), weights_only=False))
                dc, masks = DynamicCache(), {}
                for i, e in enumerate(out):
                    dc.update(e[0].to(torch.bfloat16).contiguous(), e[1].to(torch.bfloat16).contiguous(), i)
                    if len(e) == 3 and e[2] is not None:
                        masks[i] = e[2]
                del out
                PROBE.update(on=True, masks=masks, P=P)
                s_logp = F.log_softmax(model(input_ids=probes, position_ids=pos, past_key_values=dc,
                                             use_cache=True).logits[0].float(), -1)
                kl = (t_logp.exp() * (t_logp - s_logp)).sum(-1)          # per probe position
                kl = kl[:-1]  # the last position predicts past the context; drop it
                q = kl.quantile(torch.tensor([.5, .9], device=kl.device))
                rec.update({f"kl_{name}": float(kl.mean()), f"kl50_{name}": float(q[0]), f"kl90_{name}": float(q[1]),
                            f"klmax_{name}": float(kl.max()),
                            f"top1_{name}": float((s_logp.argmax(-1) == t_top)[:-1].float().mean()),
                            f"bytes_{name}": len(raw)})
                del dc, s_logp, masks
            PROBE["on"] = False
            rec["t"] = time.time() - t0
            f.write(json.dumps(rec) + "\n"); f.flush()
            print(key, n, " ".join("%s=%.4f" % (k, v) for k, v in rec.items() if k.startswith("kl_")), "%.1fs" % rec["t"],
                  flush=True)
            for _, cc, cd in comps:
                cc.seen = {}
            torch.cuda.empty_cache()
    print("KL_DONE")


main()
