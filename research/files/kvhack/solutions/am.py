"""#146 (C) feasibility: Attention Matching (Zweiger et al., arXiv 2602.16284) on top of v10's KVzap global selection.

Keys: v10's KVzap mask (global budget KVH_KEEP, sinks, tail KVH_TAIL). Reference queries: v10's repeat-prefill replay,
subsampled to AM_Q per layer, pooled over each GQA group. Per KV head:
  mass weights w = lstsq(exp(Q K_S^T / sqrt d), sum_j exp(Q K_j^T / sqrt d)), clamped to [1, AM_WMAX], rounded to
  integers and realised as duplicated rows (the contest cache has no logit bias);
  values C_v = lstsq(softmax(Q K_S^T / sqrt d + log w), softmax(Q K^T / sqrt d) V)   (AM_MODE=full only).
Everything stored bf16 (no codec): this only asks whether the representation can hold quality.
AM_MODE: none (KVzap rows only), beta (multiplicities only), full (multiplicities + refit values).
"""
import math, os, sys
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v10  # noqa: E402

AM_Q = int(os.environ.get("AM_Q", "4096"))
AM_WMAX = int(os.environ.get("AM_WMAX", "64"))
AM_MODE = os.environ.get("AM_MODE", "full")
AM_RIDGE = float(os.environ.get("AM_RIDGE", "0"))


class KVCompressor:
    query_window = 1

    def __init__(self, model, tokenizer):
        self.base = v10.KVCompressor(model, tokenizer)
        self.model, self.tok = model, tokenizer

    def observe_prefill(self, *a):
        return self.base.observe_prefill(*a)

    @torch.no_grad()
    def _ref_queries(self, kv, info):
        from transformers import DynamicCache
        _, heads, n, dim = kv[0][0].shape
        dev = kv[0][0].device
        ids = info["input_ids"].to(dev)
        prefix = 3 if int(ids[0, 0]) == self.tok.convert_tokens_to_ids("<|im_start|>") else 0
        body = ids[:, prefix:]
        prompt = ids.new_tensor([self.tok(v10.REPEAT_PROMPT, add_special_tokens=False).input_ids])
        chunks = list(range(0, max(body.shape[1], 1), v10.REPLAY_CHUNK))
        total = body.shape[1] + prompt.shape[1] * len(chunks)
        stride = max(1, math.ceil(total / AM_Q))
        layers = self.model.model.layers
        got = [[] for _ in layers]

        def grab(attn, args, kwargs):
            h = kwargs["hidden_states"][:, ::stride]
            cos, sin = (x[0, ::stride, None, :dim // 2] for x in kwargs["position_embeddings"])
            q = attn.q_norm(attn.q_proj(h[0]).view(h.shape[1], -1, dim))
            got[attn.layer_idx].append(v10.rope(q, cos, sin).transpose(0, 1).to(torch.bfloat16))  # [Hq, m, d]

        hooks = [layer.self_attn.register_forward_pre_hook(grab, with_kwargs=True) for layer in layers]
        try:
            for start in chunks:
                x = torch.cat((prompt, body[:, start:start + v10.REPLAY_CHUNK]), dim=1)
                cache = DynamicCache()
                for li, (k, v) in enumerate(kv):
                    cache.update(k, v, li)
                pos = torch.arange(n, n + x.shape[1], device=dev)[None]
                self.model.model(input_ids=x, position_ids=pos, past_key_values=cache, use_cache=True)
                del cache
        finally:
            for hk in hooks:
                hk.remove()
        return [torch.cat(g, 1) for g in got]

    @torch.no_grad()
    def compress(self, kv, queries, info):
        b = self.base
        n, H, d = kv[0][0].shape[2], kv[0][0].shape[1], kv[0][0].shape[3]
        nsink = min(v10.SINK, n); nbody = max(n - v10.SINK, 0); ntail = min(v10.TAIL, nbody)
        S = b._scores(kv)
        mask = b._select(S, nsink, nbody, ntail)  # [L, H, nbody]
        b.seen.clear()
        del S
        Q = self._ref_queries(kv, info) if AM_MODE != "none" else None
        out = []
        for l, (k, v) in enumerate(kv):
            Hq = Q[l].shape[0] if Q is not None else 4 * H
            g = Hq // H
            heads = []
            for h in range(H):
                sel = torch.cat([torch.arange(nsink, device=k.device), nsink + mask[l, h].nonzero().squeeze(1)])
                K, V = k[0, h].float(), v[0, h].float()
                Ks, Vs = K[sel], V[sel]
                w = torch.ones(sel.numel(), device=k.device)
                if AM_MODE != "none":
                    q = Q[l][h * g:(h + 1) * g].reshape(-1, d).float()
                    s = q @ K.T / math.sqrt(d)
                    c = s.amax(1, keepdim=True)
                    e = torch.exp(s - c)
                    m = e.sum(1)
                    A = e[:, sel]
                    w = torch.linalg.lstsq(A, m[:, None]).solution[:, 0]
                    w = w.clamp(1, AM_WMAX).round()
                    if w.sum() > n:  # the contest needs L <= seq_len: shrink the excess above 1 proportionally
                        extra = w - 1
                        w = (1 + (extra * (n - w.numel()) / extra.sum().clamp_min(1)).floor()).clamp(1, AM_WMAX)
                    if AM_MODE == "full":
                        y = (e / m[:, None]) @ V
                        xs = A * w
                        xs = xs / xs.sum(1, keepdim=True)
                        if AM_RIDGE > 0:
                            G = xs.T @ xs
                            lam = AM_RIDGE * G.diagonal().mean()
                            # shrink toward the original kept values instead of toward zero
                            Vs = torch.linalg.solve(G + lam * torch.eye(G.shape[0], device=G.device), xs.T @ y + lam * Vs)
                        else:
                            Vs = torch.linalg.lstsq(xs, y).solution
                    del s, e, A
                heads.append((Ks.to(torch.bfloat16), Vs.to(torch.bfloat16), w.to(torch.uint8 if AM_WMAX < 256 else torch.int16)))
            out.append(heads)
        return out

    def decompress(self, c):
        res = []
        for heads in c:
            reps = [(k.repeat_interleave(w.long(), 0), v.repeat_interleave(w.long(), 0)) for k, v, w in heads]
            L = max(r[0].shape[0] for r in reps)
            dev = reps[0][0].device
            K = torch.zeros(1, len(reps), L, reps[0][0].shape[-1], dtype=torch.bfloat16, device=dev)
            V = torch.zeros_like(K)
            M = torch.zeros(1, len(reps), L, dtype=torch.bool, device=dev)
            for h, (k, v) in enumerate(reps):
                r = k.shape[0]
                K[0, h, :r], V[0, h, :r], M[0, h, :r] = k, v, True
            res.append((K, V, M))
        return res
