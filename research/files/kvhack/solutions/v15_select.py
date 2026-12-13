"""v15_select: v10's codec with a pluggable, question-agnostic selector (research prototype, CPU-only evidence).

Everything below the score is v10's, unchanged: v15 subclasses v10.KVCompressor and overrides only where the
per-(head, token) score comes from.  `KVH_SELECT=kvzap` therefore writes the same object, the same torch.save bytes
and the same restored cache as v10, and `tests/test_v15_select.py` checks the bytes.  Two diagnostic score sources
exist so the selector axis can be probed without touching the codec:

  kvzap   v10's KVzap-Linear score, taken in observe_prefill.  The only submittable mode.
  recon   cross-query proxy: the model re-reads the context under a "repeat the previous context" instruction and
          each replay query's attention credit to the original cache keys becomes the score (v6.recon_scores).  A
          proxy for what a deployed selector could ask the model, not the deployable optimum.
  oracle  lookahead oracle: the model greedily generates KVH_LOOK tokens from the full cache and the generated
          steps' attention to the original cache keys becomes the score (v3.lookahead).  A selector-ceiling probe,
          not a task optimum: it needs model forwards inside compress() and cannot be submitted.

Env: KVH_SELECT=kvzap|recon|oracle (default kvzap) and KVH_LOOK=<int, default 64> (oracle lookahead tokens).  Every
other knob is v10's, and v10's assets.pt is used as it is.  Both diagnostic modes read only info["input_ids"], the
context ids the harness already hands to compress(); the question, the answer prefix, the answer and the item are
never read.  decompress() is v10's: pure tensor ops, no queries and no model.

The diagnostic modes run model forwards inside compress().  Each one rebuilds a cache over the *original* context KV
and feeds only context ids (recon) or tokens generated from them (oracle).  That is only question-agnostic under the
harness's agnostic protocol, so both modes refuse to run unless KVH_AGNOSTIC=1: with the legacy protocol the prefilled
context also holds the question and the answer prefix.  Hooks are removed in a finally block.  The KVH_LOG line keeps
every v10 key and gains one "sel" object (mode, agnostic, score_queries, score_s, score_zero_frac, replay_prefix,
rows, slots, intermediate, ctx, mem_scope); "intermediate" is an estimate of the selector's own intermediates, not a
GPU peak.  This file needs v10.py beside it, so it is a research harness file and not a standalone submission.
"""
import json
import math
import os
import sys
import time
from contextlib import contextmanager

import torch

try:  # the judge loads this file by path, so a relative import only exists when the tests import the package
    from . import v10
except ImportError:
    try:
        import v10
    except ImportError:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import v10

MODES = ("kvzap", "recon", "oracle")
AGG = "mean"  # v3's default: mean over the generated steps and over the GQA groups of a kv head
QSUB = 1024  # reconstruction queries scored at once (v6's default)
CHUNK = 2048  # context tokens replayed per reconstruction pass (v6's default)
LSE_CAP = 1 << 24  # bound on one log-sum-exp block: q_heads * queries * keys floats
PROB_CAP = 1 << 27  # bound on one probability block of the reconstruction pass (v6's bound)
MEM_SCOPE = ("intermediates estimate only: post-RoPE q/k, their fp32 casts, GQA-expanded keys, LSE, PROB block; "
             "excludes the model, the base KV, the cache and allocator slack; not a GPU peak")

# v6's replay prompt: a generic instruction plus the chat suffix, tokenized separately as KVPress does.
REPEAT = "\n\nRepeat the previous context exactly."
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def credit(q, k, causal=False, agg=AGG):
    """Attention credit of queries `q` to keys `k`: [q_heads, steps, dim] x [kv_heads, n, dim] -> [kv_heads, n].

    q and k are post-RoPE, as the model holds them.  GQA folds every query head into its kv head (q_heads must be a
    multiple of kv_heads).  `causal` masks keys after the query's own index, which is what a replay pass needs; a
    lookahead query sits after the whole context, so there the mask would be all-true and is skipped.
    """
    H, d = k.shape[0], k.shape[-1]
    if q.shape[0] % H:
        raise ValueError(f"{q.shape[0]} query heads for {H} kv heads")
    g = q.shape[0] // H
    logit = torch.einsum("hgtd,hnd->hgtn", q.float().view(H, g, q.shape[1], d), k.float()) / math.sqrt(d)
    if causal:
        idx = torch.arange(q.shape[1], device=q.device)
        logit = logit.masked_fill(torch.arange(k.shape[1], device=k.device)[None, :] > idx[:, None],
                                  float("-inf"))
    p = logit.softmax(-1)
    return p.mean((1, 2)) if agg == "mean" else p.amax((1, 2))


def row_lse(q, k, causal, scale, chunk=128):
    """Per-query log-sum-exp of the attention logits, in float32 and in blocks (v6's non-flash path).

    The fused kernel v6 tries first is left out: this prototype is CPU-only, so an untested GPU shortcut would only
    hide which path produced a score.
    """
    q, k = q.float(), k.float()
    rows = max(1, min(chunk, LSE_CAP // (q.shape[1] * k.shape[2])))
    out = []
    for a in range(0, q.shape[2], rows):
        lg = torch.matmul(q[:, :, a:a + rows], k.transpose(-1, -2)) * scale
        if causal:
            idx = torch.arange(a, a + lg.shape[2], device=q.device)
            lg = lg.masked_fill(torch.arange(k.shape[2], device=q.device)[None, :] > idx[:, None],
                                float("-inf"))
        out.append(lg.logsumexp(-1))
    return torch.cat(out, 2)


def post_rope(mod, hidden, proj, norm, cos, sin):
    """One attention projection of `hidden` [1, m, width], post-RoPE: [1, heads, m, head_dim].

    `position_embeddings` from the layer hook is the model's own cos/sin, with one duplicated frequency per
    coordinate (the rotate_half convention), so the queries and keys this returns are the ones the layer's
    attention used, not a re-derived approximation of them.  v10.rope() takes the half-width cos instead.
    """
    d = mod.head_dim
    x = getattr(mod, proj)(hidden).view(*hidden.shape[:-1], -1, d)
    layer_norm = getattr(mod, norm, None)
    if layer_norm is not None:  # Qwen3 has q_norm/k_norm; a model without them skips this
        x = layer_norm(x)
    x = x.transpose(1, 2)
    half = d // 2
    rot = torch.cat([-x[..., half:], x[..., :half]], -1)  # rotate_half, as the model applies it
    return x * cos[:, None] + rot * sin[:, None]


def recon_intermediates(H, qh, n, m, d, rows, elem=2):
    """Bytes of the reconstruction intermediates that are live at once, for one layer (the hook runs per layer).

    Each allocation is counted once: the post-RoPE replay q and k, q's fp32 cast, the two GQA-expanded key copies
    (repeat_interleave allocates), the fp32 copy of the context keys, two row_lse blocks and the logaddexp result,
    one PROB_CAP probability block, its per-group max, and the best/best.exp pair.  The model, the base KV, the
    diagnostic cache, the score tensor v10 already allocates and allocator slack are not counted, which is why this
    is an estimate of the selector's own intermediates and not a GPU peak.
    """
    g = qh // H
    return (qh * m * d * elem  # post-RoPE queries
            + H * m * d * elem  # post-RoPE replay keys
            + qh * m * d * 4  # q.float() * scale
            + qh * n * d * elem  # GQA-expanded context keys
            + qh * m * d * elem  # GQA-expanded replay keys
            + qh * n * d * 4  # fp32 copy of the context keys
            + 3 * qh * m * 4  # two row_lse blocks and the logaddexp result
            + qh * rows * n * 4  # one PROB_CAP probability block
            + H * g * rows * 4  # its per-group max
            + 2 * H * g * n * 4)  # best and best.exp()


def oracle_intermediates(L, H, qh, steps, n, d):
    """Bytes of the lookahead intermediates: the captured queries of every layer (fp32, held for the whole loop) plus
    one layer's credit pass: the fp32 q and k casts, the logits and their softmax (both H x g x steps x n) and the
    mean.  The model, the base KV, the cache, the score tensor and allocator slack are not counted.
    """
    g = qh // H
    held = L * qh * steps * d * 4
    return held + (qh * steps * d * 4 + H * n * d * 4 + 2 * H * g * steps * n * 4 + H * n * 4)


class KVCompressor(v10.KVCompressor):
    """v10's compressor with one of three score sources; the budget rule and the codec stay v10's."""

    def __init__(self, model, tokenizer):
        super().__init__(model, tokenizer)
        self.model, self.tok = model, tokenizer
        mode = os.environ.get("KVH_SELECT", "kvzap")
        if mode not in MODES:
            raise ValueError(f"KVH_SELECT must be one of {', '.join(MODES)}, not {mode!r}")
        self.mode = mode
        try:
            self.look = int(os.environ.get("KVH_LOOK", "64"))
        except ValueError:
            raise ValueError("KVH_LOOK must be an integer") from None
        if self.look < 0:
            raise ValueError(f"KVH_LOOK must be nonnegative, not {self.look}")
        agnostic = os.environ.get("KVH_AGNOSTIC", "1")
        if agnostic != "1" and mode != "kvzap":
            raise ValueError(f"KVH_SELECT={mode} feeds context tokens back through the model, and with "
                             f"KVH_AGNOSTIC={agnostic} the prefilled context also holds the question and the answer "
                             "prefix; only the agnostic protocol (KVH_AGNOSTIC=1) may use recon or oracle")
        self.agnostic = agnostic
        if mode != "kvzap":
            if model is None:
                raise ValueError(f"KVH_SELECT={mode} scores with forwards over the context, so it needs the model; "
                                 "only kvzap works without one")
            if mode == "oracle" and self.look < 1:
                raise ValueError("KVH_SELECT=oracle needs KVH_LOOK >= 1: with no lookahead tokens there are no "
                                 "future queries to score")
        self._info, self._sel = None, {}

    @torch.no_grad()
    def compress(self, kv, queries, info):
        # v10's compress() is called as it is, so the layout, the symbols, the rANS stream and the header stay v10's.
        self._info = info if info is not None else {}
        self._sel = dict(mode=self.mode, agnostic=self.agnostic, score_queries=0, score_s=0.0,
                         score_zero_frac=None, replay_prefix=None, rows=0, slots=0, intermediate=0, ctx=0,
                         mem_scope=MEM_SCOPE)
        try:
            return self._log(lambda: v10.KVCompressor.compress(self, kv, queries, info))
        finally:
            self._info, self._sel = None, {}

    def _log(self, fn):
        """Run v10's compress with its KVH_LOG line redirected, then write that line with a "sel" object added.

        v10's keys are kept exactly and one line per compress() is still written; the selector fields are one extra
        key, so a reader of the old format is unaffected.  v10 owns the byte accounting, which is why its own write
        is captured instead of reimplemented here.
        """
        if not self.log:
            return fn()
        real = self.log
        tmp = f"{real}.v15.{os.getpid()}.{id(self)}.tmp"
        self.log = tmp
        try:
            out = fn()
        finally:
            self.log = real
        if not os.path.isfile(tmp):
            return out
        try:
            with open(tmp) as f:
                line = f.read().strip()
        finally:
            os.remove(tmp)
        if line:
            rec = json.loads(line)
            rec["sel"] = dict(self._sel)
            with open(real, "a") as f:
                f.write(json.dumps(rec) + "\n")
        return out

    def _scores(self, kv):
        if self.mode == "kvzap":
            # v10's scores, its checks and its error when observe_prefill did not run: the default path is untouched.
            return super()._scores(kv)
        n = kv[0][0].shape[2]
        L, H = len(kv), kv[0][0].shape[1]
        if n <= v10.SINK:  # no body slot to select, so no forward is worth running
            return torch.zeros(L, H, n, dtype=torch.float32, device=kv[0][0].device)
        t0 = time.perf_counter()
        S = self._recon_scores(kv) if self.mode == "recon" else self._lookahead_scores(kv)
        self._sel["score_s"] = time.perf_counter() - t0
        if tuple(S.shape) != (L, H, n):
            raise RuntimeError(f"{self.mode} scored {tuple(S.shape)}, the cache holds {(L, H, n)}")
        if not torch.isfinite(S).all():
            raise ValueError(f"{self.mode} produced a non-finite score")
        zero = int((S == 0).sum()) / S.numel()
        self._sel["score_zero_frac"] = zero
        if zero == 1.0:
            raise ValueError(f"{self.mode} scored every slot as exactly zero: the attention underflowed, every top-k "
                             "would be a tie and a selection from it would be meaningless")
        return S

    def _select(self, S, nsink, nbody, ntail):
        # One budget rule for all three modes: v10's sink + tail + global top per head, untouched.
        mask = super()._select(S, nsink, nbody, ntail)
        self._sel["rows"] = int(mask.sum())
        self._sel["slots"] = int(mask.numel())
        return mask

    def _context(self, kv):
        """The only thing the diagnostic forwards may read from info: the context ids."""
        try:
            ids = self._info["input_ids"]
        except (KeyError, TypeError):
            raise ValueError(f"KVH_SELECT={self.mode} needs info['input_ids'], the context it scores over") from None
        n = kv[0][0].shape[2]
        if ids.dim() != 2 or ids.shape[0] != 1 or ids.shape[1] != n:
            raise ValueError(f"info['input_ids'] is {tuple(ids.shape)}, the cache holds {n} tokens of batch 1")
        return ids.to(kv[0][0].device)

    def _cache(self, kv, keep):
        """A cache over the first `keep` context tokens, as views of the original tensors when the class allows it.

        DynamicCache.update() concatenates with an empty layer, which copies the whole context KV (2.4 GB at 16k,
        36 layers, bf16) and twice that while it runs.  Assigning the slices avoids the copy; the next forward
        concatenates its own new keys into a fresh tensor, so these views are never written through.
        """
        from transformers import DynamicCache
        try:
            cache = DynamicCache(config=self.model.config)
            if len(cache.layers) < len(kv):
                raise IndexError(f"{len(cache.layers)} cache layers for {len(kv)} kv layers")
            for i, (k, v) in enumerate(kv):
                layer = cache.layers[i]
                layer.keys, layer.values = k[:, :, :keep], v[:, :, :keep]
                layer.is_initialized = True
            if cache.get_seq_length() == keep:
                self._sel["ctx"] = 0
                return cache
        except (AttributeError, IndexError, TypeError, ValueError):
            pass  # a cache class without these internals: fall back to the public update(), which copies
        cache = DynamicCache()
        for i, (k, v) in enumerate(kv):
            cache.update(k[:, :, :keep], v[:, :, :keep], i)
        self._sel["ctx"] = sum(k[:, :, :keep].numel() * k.element_size() +
                               v[:, :, :keep].numel() * v.element_size() for k, v in kv)
        return cache

    @contextmanager
    def _watching(self, fn):
        """A pre-hook on every attention module, removed even if the forward raises."""
        hooks = [layer.self_attn.register_forward_pre_hook(fn, with_kwargs=True)
                 for layer in self.model.model.layers]
        try:
            yield
        finally:
            for hook in hooks:
                hook.remove()

    @torch.no_grad()
    def _lookahead_scores(self, kv):
        ids = self._context(kv)
        n, dev = kv[0][0].shape[2], ids.device
        if n < 2:
            raise ValueError(f"the lookahead needs a token before the last one to seed the cache, got n={n}")
        got = [[] for _ in kv]

        def grab(mod, args, kwargs):
            q = post_rope(mod, kwargs["hidden_states"], "q_proj", "q_norm", *kwargs["position_embeddings"])
            got[mod.layer_idx].append(q[0, :, -1].float())  # the query of the token generated at this step

        stop = set()
        if self.tok is not None:
            stop.add(getattr(self.tok, "eos_token_id", None))
            try:
                stop.add(self.tok.convert_tokens_to_ids("<|im_end|>"))
            except (AttributeError, KeyError):
                pass
        cache = self._cache(kv, n - 1)
        tok = ids[:, n - 1:n]
        with self._watching(grab):
            for step in range(self.look):
                out = self.model(input_ids=tok, position_ids=torch.tensor([[n - 1 + step]], device=dev),
                                 past_key_values=cache, use_cache=True)
                t = int(out.logits[0, -1].argmax())
                if t in stop:
                    break
                tok = torch.tensor([[t]], device=dev)
        del cache
        L, H, d = len(kv), kv[0][0].shape[1], kv[0][0].shape[3]
        qs = [torch.stack(g, 1) for g in got]  # [q_heads, steps, dim] per layer
        for l, q in enumerate(qs):
            if q.shape[1] == 0:
                raise RuntimeError(f"layer {l} captured no lookahead query")
        S = torch.empty(L, H, n, dtype=torch.float32, device=dev)
        for l, q in enumerate(qs):
            S[l] = credit(q, kv[l][0][0])  # credit() does the float32 cast of the stored bf16 keys
        steps = qs[0].shape[1]
        self._sel["score_queries"] = steps  # one captured query per forward; the first is the last context token's
        self._sel["replay_prefix"] = 0  # the oracle replays nothing, so no context token is dropped
        self._sel["intermediate"] = oracle_intermediates(L, H, qs[0].shape[0], steps, n, d)
        return S

    @torch.no_grad()
    def _recon_scores(self, kv):
        if self.tok is None:
            raise ValueError("KVH_SELECT=recon builds a 'repeat the previous context' instruction, so it needs the "
                             "tokenizer")
        ids = self._context(kv)
        n, dev = kv[0][0].shape[2], ids.device
        L, H, d = len(kv), kv[0][0].shape[1], kv[0][0].shape[3]
        try:
            im_start = self.tok.convert_tokens_to_ids("<|im_start|>")
        except (AttributeError, KeyError):
            im_start = None
        prefix = 3 if int(ids[0, 0]) == im_start else 0  # the chat prefix is replaced by the replay instruction
        if prefix >= n:
            raise ValueError(f"the chat prefix is {prefix} tokens and the context is {n}: nothing to replay")
        body = ids[:, prefix:]
        head = self._instruction(dev)
        scale = 1.0 / math.sqrt(d)
        S = torch.zeros(L, H, n, dtype=torch.float32, device=dev)
        peak = [0]
        self._sel["replay_prefix"] = prefix  # context tokens the replay drops (the chat prefix)

        def score(mod, args, kwargs):
            li = mod.layer_idx
            hidden = kwargs["hidden_states"]
            cos, sin = kwargs["position_embeddings"]
            q = post_rope(mod, hidden, "q_proj", "q_norm", cos, sin)[0]  # [q_heads, m, dim]
            k = post_rope(mod, hidden, "k_proj", "k_norm", cos, sin)[0]
            kc = kv[li][0][0]  # the original post-RoPE context keys, [kv_heads, n, dim]
            g = q.shape[0] // H
            if g * H != q.shape[0]:
                raise ValueError(f"layer {li}: {q.shape[0]} query heads for {H} kv heads")
            kcx = kc.repeat_interleave(g, 0)[None]  # [1, q_heads, n, dim]
            kx = k.repeat_interleave(g, 0)[None]  # the replay chunk's own keys
            # Softmax over the union of cache keys and causal chunk keys, as v6 does: the cache keys are all at
            # earlier positions than every replay token, so only the chunk part needs the causal mask.
            lse = torch.logaddexp(row_lse(q[None], kcx, False, scale), row_lse(q[None], kx, True, scale))[0]
            qs, kd = q.float() * scale, kcx[0].float()
            rows = max(1, min(QSUB, PROB_CAP // (q.shape[0] * kcx.shape[2])))
            best = None
            for a in range(0, q.shape[1], rows):
                lg = torch.baddbmm(-lse[:, a:a + rows, None], qs[:, a:a + rows], kd.transpose(1, 2))
                cur = lg.reshape(H, g, -1, n).amax(2)  # max over the queries of each group
                best = cur if best is None else torch.maximum(best, cur)
            S[li] = torch.maximum(S[li], best.exp().amax(1))  # max over the query heads of each kv head
            peak[0] = max(peak[0], recon_intermediates(H, q.shape[0], n, q.shape[1], d, rows, q.element_size()))

        with self._watching(score):
            for a in range(0, body.shape[1], CHUNK):
                x = torch.cat([head, body[:, a:a + CHUNK]], 1)
                cache = self._cache(kv, n)
                pos = torch.arange(n, n + x.shape[1], device=dev)[None]
                self.model.model(input_ids=x, position_ids=pos, past_key_values=cache, use_cache=True)
                del cache
        self._sel["intermediate"] = peak[0]
        return S

    def _instruction(self, dev):
        ids = self.tok(REPEAT + SUFFIX, add_special_tokens=False).input_ids
        if not ids:
            raise ValueError("the tokenizer returned no tokens for the replay instruction")
        return torch.tensor([ids], device=dev)
