"""RestoreKV restore rows (arXiv 2608.01247) on top of GM (KVzip+ GQA-mean) selection and the v10 codec.

Compress (question-agnostic; the restore pass sees only the context cache):
1. v10's KVzip+GM replay scores the n context slots once; the selection is pinned.
2. One forward of the frozen model with the released rank-8 LoRA (higokri/RestoreKV-Qwen3-8B_plus, the KVzip+
   variant) switched on runs the 8 learned restore embeddings at positions n..n+7 over the full cache, exactly as
   kvpress RestoreKVPress does. Their K/V (8 rows per layer and KV head) extend the cache to n+8 slots.
   The LoRA is applied by a temporary per-module forward override, removed afterwards (no hooks, weights untouched).
3. v10 codes the extended cache with its tail widened by 8, so the restore rows are always kept and coded as tail
   rows (tail step); they count against the same keep budget (budget-matched, like the paper).
Decompress (no model): plain v10 decode; in every head the last 8 kept rows are the restore rows. Their keys are
re-rotated by -8 positions (to n-8..n-1), because the judge decodes the question from position n, whereas the
paper's question starts at n+8; this keeps the trained query-to-restore distances. Rows are packed per head and the
output is cut to the longest head (L <= n), masks [1, 8, L].
RK_OFF=1 skips the restore pass (control: same code path, no extra rows). RK_CHECK=1 logs a decode check.
"""
import io, json, math, os, sys
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v10  # noqa: E402

CKPT = os.path.expanduser(os.environ.get("RK_CKPT", "~/ivan_kvhack/sink/restorekv_ckpt"))
OFF = os.environ.get("RK_OFF", "0") == "1"
CHECK = os.environ.get("RK_CHECK", "0") == "1"
LOG = os.environ.get("RK_LOG", "")
TARGETS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
           "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


def rotate(x, delta):
    """Rotate post-RoPE keys [..., d] by delta positions (Qwen3 rotate_half layout)."""
    d = x.shape[-1]
    inv = v10.THETA ** (-torch.arange(0, d, 2, dtype=torch.float32, device=x.device) / d)
    ang = delta * inv
    return v10.rope(x.float(), ang.cos(), ang.sin()).to(x.dtype)


class KVCompressor:
    def __init__(self, model, tokenizer):
        self.base = v10.KVCompressor(model, tokenizer)
        self.model, self.tok = model, tokenizer
        self.query_window = getattr(self.base, "query_window", 64)
        self.lora = self.emb = None

    def observe_prefill(self, *a):
        return self.base.observe_prefill(*a)

    def _load(self, dev):
        from safetensors.torch import load_file
        cfg = json.load(open(os.path.join(CKPT, "adapter_config.json")))
        self.scale = cfg["lora_alpha"] / cfg["r"]
        w = load_file(os.path.join(CKPT, "adapter_model.safetensors"), device=str(dev))
        self.emb = load_file(os.path.join(CKPT, "restore_embeddings.safetensors"),
                             device=str(dev))["restore_embeddings"].to(torch.bfloat16)
        self.lora = []
        for i, layer in enumerate(self.model.model.layers):
            for t in TARGETS:
                pre = f"base_model.model.model.layers.{i}.{t}"
                mod = layer.get_submodule(t)
                self.lora.append((mod, w.pop(pre + ".lora_A.weight").to(mod.weight.dtype),
                                  w.pop(pre + ".lora_B.weight").to(mod.weight.dtype)))
        assert not w, f"unused adapter tensors: {list(w)[:4]}"

    @torch.no_grad()
    def _restore_pass(self, kv, n):
        from transformers import DynamicCache
        dev = kv[0][0].device
        if self.lora is None:
            self._load(dev)
        cache = DynamicCache()
        for li, (k, v) in enumerate(kv):
            cache.update(k, v, li)  # cat makes new tensors; the judge's kv is not modified
        nr = self.emb.shape[0]
        pos = torch.arange(n, n + nr, device=dev)
        s = self.scale
        try:
            for mod, A, B in self.lora:
                mod.forward = (lambda x, mod=mod, A=A, B=B:
                               torch.nn.functional.linear(x, mod.weight, mod.bias) + (x @ A.T) @ B.T * s)
            self.model.model(inputs_embeds=self.emb[None], past_key_values=cache, position_ids=pos[None],
                             cache_position=pos, use_cache=True)
        finally:
            for mod, _, _ in self.lora:
                if "forward" in mod.__dict__:
                    del mod.forward
        ext = [(layer.keys, layer.values) for layer in cache.layers]
        assert ext[0][0].shape[2] == n + nr, ext[0][0].shape
        return ext, nr

    @torch.no_grad()
    def compress(self, kv, queries, info):
        b = self.base
        if b.score != "kvzip+gm":
            raise ValueError("restore needs KVH_SCORE=kvzip+gm")
        n = kv[0][0].shape[2]
        scores = b._recon_scores(kv, info)  # [L, H, n]
        nr = 0
        if not OFF:
            kv, nr = self._restore_pass(kv, n)
            scores = torch.cat([scores, scores.new_full((*scores.shape[:2], nr), float(scores.max()) + 1)], -1)
        b._recon_scores = lambda kv_, info_: scores
        tail0 = v10.TAIL
        v10.TAIL = tail0 + nr
        try:
            c = b.compress(kv, queries, info)
        finally:
            v10.TAIL = tail0
            del b._recon_scores
        c["rk"] = nr
        if CHECK or LOG:
            buf = io.BytesIO()
            torch.save(c, buf)
            rec = dict(n=n, nr=nr, bytes=buf.tell())
            if CHECK and nr:
                out = self.decompress(torch.load(io.BytesIO(buf.getvalue()), weights_only=False))
                cs, mx = [], 0
                for l, (K, V, M) in enumerate(out):
                    cnt = M[0].sum(-1)
                    idx = cnt[:, None] - nr + torch.arange(nr, device=cnt.device)
                    Kr = K[0].gather(1, idx[..., None].expand(-1, -1, K.shape[-1])).float()
                    ref = rotate(kv[l][0][0, :, n:], -nr).float()
                    cs.append(torch.nn.functional.cosine_similarity(Kr, ref, dim=-1).mean().item())
                    mx = max(mx, K.shape[2])
                rec.update(restore_cos=sum(cs) / len(cs), restore_cos_min=min(cs), L_max=mx)
            with open(LOG or "/dev/stderr", "a") as fh:
                fh.write(json.dumps(rec) + "\n")
        return c

    def decompress(self, c):
        nr = int(c.pop("rk", 0))
        out = self.base.decompress(c)
        res = []
        for K, V, M in out:
            cnt = M[0].sum(-1)  # [H] kept rows per head, packed in front, ascending position (restore rows last)
            if nr:
                assert int(cnt.min()) >= nr
                idx = (cnt[:, None] - nr + torch.arange(nr, device=cnt.device))[..., None].expand(-1, -1, K.shape[-1])
                K = K.clone()
                K[0].scatter_(1, idx, rotate(K[0].gather(1, idx), -nr))
            Lmax = int(cnt.max())
            res.append((K[:, :, :Lmax].contiguous(), V[:, :, :Lmax].contiguous(), M[:, :, :Lmax].contiguous()))
        return res
