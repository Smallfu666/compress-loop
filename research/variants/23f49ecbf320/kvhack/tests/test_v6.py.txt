"""CPU contract tests for solutions/v6.py: python -m unittest discover -s kvhack/tests.

No GPU here, so the model is a small randomly initialised Qwen3 (head_dim 128, as the codec assumes) and the
tokenizer is Qwen3-0.6B's when it is already cached, else a stub with the same two methods. The default test
model is float32, which is what PREC=f32 scores in anyway; one test also builds a bfloat16 model to show the
precision switch changes the arithmetic.
"""
import importlib.util
import io
import os
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer, DynamicCache, Qwen3Config, Qwen3ForCausalLM

HERE = Path(__file__).resolve().parents[1]
SOL = HERE / "solutions"
N = 200  # context tokens: four 64-token replay chunks
BASE_ENV = {"KVH_TIERS": "0.20:3/2", "KVH_SCOPE": "layer", "KVH_SCORE": "kvzip", "KVH_ANCHOR": "0",
            "KVH_DENOM": "full", "KVH_PREC": "f32", "KVH_ENT": "huff", "KVH_CHUNK": "64", "KVH_POOL": "1"}


class StubTok:
    """The two tokenizer methods v6 uses, when the real tokenizer is not cached."""

    eos_token_id = 1
    im_start = 7

    def __len__(self):
        return 512

    def convert_tokens_to_ids(self, token):
        return self.im_start if token == "<|im_start|>" else 1

    def __call__(self, text, add_special_tokens=False):
        h = sum(map(ord, text))
        return SimpleNamespace(input_ids=[(h + 37 * i) % 500 + 8 for i in range(11)])


class NoCuda:
    """v5 allocates its Hadamard matrix on a GPU unconditionally; there is none in this test."""

    def __enter__(self):
        self.orig = torch.Tensor.cuda
        torch.Tensor.cuda = lambda self, *a, **k: self
        return self

    def __exit__(self, *exc):
        torch.Tensor.cuda = self.orig


def load(name, **env):
    """Import a solution module with a fresh environment: v5 and v6 read their constants at import."""
    saved = {k: os.environ.pop(k) for k in list(os.environ) if k.startswith("KVH_")}
    os.environ.update(BASE_ENV)
    os.environ.update({k: str(v) for k, v in env.items()})
    try:
        modname = f"kvhack_{name}_{abs(hash((name, tuple(sorted(env.items())))))}"
        spec = importlib.util.spec_from_file_location(modname, SOL / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        for k in [k for k in os.environ if k.startswith("KVH_")]:
            del os.environ[k]
        os.environ.update(saved)


def build(dtype=torch.float32):
    try:
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True)
    except OSError:
        tok = StubTok()
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=len(tok), hidden_size=512, intermediate_size=1024, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=128, max_position_embeddings=4096,
                      tie_word_embeddings=True)
    cfg._attn_implementation = "eager"  # the reference reads the model's own attention probabilities
    model = Qwen3ForCausalLM(cfg).to(dtype).eval()
    gen = torch.Generator().manual_seed(0)
    ids = torch.randint(8, len(tok) - 1, (1, N), generator=gen)
    ids[0, 0] = tok.convert_tokens_to_ids("<|im_start|>")
    with torch.no_grad():
        cache = DynamicCache()
        model(input_ids=ids, past_key_values=cache, use_cache=True)
    return tok, model, ids, [(l.keys, l.values) for l in cache.layers]


def save_bytes(obj):
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


def tensors(obj):
    if torch.is_tensor(obj):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from tensors(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from tensors(v)


def qk(mod, kwargs):
    """Post-RoPE q and k of one replay pass, as v6 computes them."""
    h = kwargs["hidden_states"]
    cos, sin = kwargs["position_embeddings"]
    m = h.shape[1]
    cos, sin = cos[:, None], sin[:, None]
    q = mod.q_norm(mod.q_proj(h).view(1, m, -1, 128)).transpose(1, 2)
    k = mod.k_norm(mod.k_proj(h).view(1, m, -1, 128)).transpose(1, 2)
    q = (q * cos + torch.cat([-q[..., 64:], q[..., :64]], -1) * sin)[0]
    k = (k * cos + torch.cat([-k[..., 64:], k[..., :64]], -1) * sin)[0]
    return q, k, h[0]


class V6Tests(unittest.TestCase):
    prefix = 3  # the harness feeds "<|im_start|>user\n" before the context; v6 drops it from `body`

    @classmethod
    def setUpClass(cls):
        cls.tok, cls.model, cls.ids, cls.kv = build()

    def kv_copy(self):
        return [(k.clone(), v.clone()) for k, v in self.kv]

    def compress(self, mod):
        comp = mod.KVCompressor(self.model, self.tok)
        return comp, save_bytes(comp.compress(self.kv_copy(), None, {"input_ids": self.ids}))

    def replay(self, chunk, anchor=False):
        """Ids fed and (q, k, h) of every layer, per chunk, for the same replay v6 runs."""
        body = self.ids[:, 3:]
        comp = load("v6", KVH_CHUNK=chunk, KVH_ANCHOR=int(anchor)).KVCompressor(self.model, self.tok)
        head = comp.repeat_prompt("cpu")
        fed, got = [], []
        def grab(mod, args, kwargs):
            got.append((mod.layer_idx,) + qk(mod, kwargs))
        hooks = [layer.self_attn.register_forward_pre_hook(grab, with_kwargs=True) for layer in self.model.model.layers]
        try:
            for a in range(0, body.shape[1], chunk):
                hd = head if not (anchor and a > 0) else comp.anchor_prompt("cpu", body[:, a - 8:a])
                x = torch.cat([hd, body[:, a:a + chunk]], 1)
                cache = DynamicCache()
                for i, (k, v) in enumerate(self.kv):
                    cache.update(k, v, i)
                with torch.no_grad():
                    self.model.model(input_ids=x, position_ids=torch.arange(N, N + x.shape[1])[None],
                                     past_key_values=cache, use_cache=True)
                fed.append(x[0].clone())
                del cache
        finally:
            for h in hooks:
                h.remove()
        return fed, comp, got

    @torch.no_grad()
    def manual(self, per_chunk, plus, denom, chunk):
        """KVPress written out in cache coordinates: the replay of body[a:a+chunk] scores cache
        [prefix+a, prefix+a+chunk), so lo starts at `prefix`, not at 0. Returns the accumulated score and the
        per-chunk pieces, so a test can check that each position is written by the chunk that replays it."""
        n = self.kv[0][0].shape[2]
        L, H = len(self.kv), self.kv[0][0].shape[1]
        S = torch.zeros(L, H, n)
        pieces = []
        for a, layer_tensors in enumerate(per_chunk):
            lo = self.prefix + a * chunk
            hi = min(lo + chunk, n)
            for li, q, k, h in layer_tensors:
                g = q.shape[0] // H
                kc, v = self.kv[li][0][0], self.kv[li][1][0]
                sink = min(4, lo) if denom == "local" else 0
                cols = torch.cat([kc[:, :sink], kc[:, lo:hi]], 1) if denom == "local" else kc
                keys = torch.cat([cols.repeat_interleave(g, 0), k.repeat_interleave(g, 0)], 1)
                lg = torch.einsum("hmd,hnd->hmn", q.float(), keys.float()) / (128 ** 0.5)
                m = q.shape[1]
                mask = torch.ones(m, keys.shape[1], dtype=torch.bool)
                mask[:, cols.shape[1]:] = torch.ones(m, m, dtype=torch.bool).tril()
                p = lg.masked_fill(~mask, float("-inf")).softmax(-1)[:, :, :cols.shape[1]]
                p = p.view(H, g, m, -1)
                if plus:
                    w = self.model.model.layers[li].self_attn.o_proj.weight
                    w = w.view(w.shape[0], H, g, 128).float()
                    wov = torch.einsum("j h g i, h t i -> h g t j", w, v.float()).norm(dim=-1)
                    if denom == "local":
                        wov = torch.cat([wov[:, :, :sink], wov[:, :, lo:hi]], 2)
                    p = p / h.float().norm(dim=-1)[None, None, :, None] * wov[:, :, None, :]
                cur = p.amax(2).amax(1)
                if denom == "local":
                    piece = cur[:, sink:]
                    S[li, :, lo:hi] = torch.maximum(S[li, :, lo:hi], piece)
                    pieces.append((li, lo, hi, piece))
                else:
                    S[li] = torch.maximum(S[li], cur)
        return S, pieces

    @torch.no_grad()
    def reference(self, comp, plus, chunk):
        """KVPress's formula from the model's own attention probabilities of the same replay pass."""
        n = self.kv[0][0].shape[2]
        body = self.ids[:, 3:]
        head = comp.repeat_prompt("cpu")
        H = self.kv[0][0].shape[1]
        S = torch.zeros(len(self.kv), H, n)
        norm, wov = {}, {}
        for li, (k, v) in enumerate(self.kv):
            w = self.model.model.layers[li].self_attn.o_proj.weight
            g = w.shape[1] // (H * 128)
            wov[li] = torch.einsum("j h g i, h t i -> h g t j", w.view(w.shape[0], H, g, 128).float(),
                                   v[0].float()).norm(dim=-1)

        def grab(mod, args, kwargs):
            norm[mod.layer_idx] = kwargs["hidden_states"][0].float().norm(dim=-1)

        hooks = [layer.self_attn.register_forward_pre_hook(grab, with_kwargs=True) for layer in self.model.model.layers]
        try:
            for a in range(0, body.shape[1], chunk):
                x = torch.cat([head, body[:, a:a + chunk]], 1)
                cache = DynamicCache()
                for i, (k, v) in enumerate(self.kv):
                    cache.update(k, v, i)
                out = self.model.model(input_ids=x, position_ids=torch.arange(n, n + x.shape[1])[None],
                                       past_key_values=cache, use_cache=True, output_attentions=True)
                for li, p in enumerate(out.attentions):
                    g = p.shape[1] // H
                    p = p[0][:, :, :n].float().view(H, g, -1, n)
                    if plus:
                        p = p / norm[li][None, None, :, None] * wov[li][:, :, None, :]
                    S[li] = torch.maximum(S[li], p.amax(2).amax(1))
                del cache
        finally:
            for h in hooks:
                h.remove()
        return S

    def test_switches_off_reproduces_v5_bytes(self):
        v5 = load("v5")
        with NoCuda():
            five = save_bytes(v5.KVCompressor(self.model, self.tok).compress(
                self.kv_copy(), None, {"input_ids": self.ids}))
        six = self.compress(load("v6", KVH_PREC="bf16"))[1]
        self.assertGreater(len(five), 1000)
        self.assertEqual(five, six)

    def test_float32_is_the_default(self):
        self.assertEqual(load("v6").PREC, "f32")
        tok, model, ids, kv = build(torch.bfloat16)
        a = load("v6", KVH_PREC="f32", KVH_CHUNK=4096).KVCompressor(model, tok)
        b = load("v6", KVH_PREC="bf16", KVH_CHUNK=4096).KVCompressor(model, tok)
        sa = a.recon_scores([(k.clone(), v.clone()) for k, v in kv], {"input_ids": ids})
        sb = b.recon_scores([(k.clone(), v.clone()) for k, v in kv], {"input_ids": ids})
        self.assertTrue(torch.isfinite(sa).all() and torch.isfinite(sb).all())
        self.assertGreater(float((sa - sb).abs().max()), 1e-6)  # the switch does change the arithmetic
        corr = torch.corrcoef(torch.stack([sa.flatten(), sb.flatten()]))[0, 1]
        self.assertGreater(float(corr), 0.99)

    def test_scores_match_the_kvpress_formula(self):
        got, ref = {}, {}
        for score, plus in (("kvzip", False), ("kvzip+", True)):
            mod = load("v6", KVH_SCORE=score, KVH_CHUNK=4096)  # one chunk: the reference needs no anchor
            comp = mod.KVCompressor(self.model, self.tok)
            got[score] = comp.recon_scores(self.kv_copy(), {"input_ids": self.ids})
            ref[score] = self.reference(comp, plus, mod.CHUNK)
            self.assertLess(float((got[score] - ref[score]).abs().max()), 1e-3, score)
            self.assertGreater(float(ref[score].std()), 1e-4, score)
            # the selection that the codec actually uses must match the reference exactly
            k = got[score].shape[2] // 5
            self.assertTrue(torch.equal(got[score].topk(k, -1).indices.sort(-1).values,
                                        ref[score].topk(k, -1).indices.sort(-1).values), score)
        # a global constant would satisfy any difference test, so check the shape of the normalisation instead
        ratio = got["kvzip+"] / got["kvzip"].clamp_min(1e-12)
        self.assertGreater(float(ratio.max() / ratio.min()), 1.5)
        k = got["kvzip"].shape[2] // 5
        self.assertFalse(torch.equal(got["kvzip"].topk(k, -1).indices.sort(-1).values,
                                     got["kvzip+"].topk(k, -1).indices.sort(-1).values))

    def test_denominator_local(self):
        chunk = 64
        n = self.kv[0][0].shape[2]
        body = self.ids[:, self.prefix:]
        fed, comp, per_chunk = self.replay(chunk)
        layers = [per_chunk[i * len(self.kv):(i + 1) * len(self.kv)] for i in range(len(per_chunk) // len(self.kv))]
        for plus in (False, True):
            mod = load("v6", KVH_DENOM="local", KVH_SCORE="kvzip+" if plus else "kvzip", KVH_CHUNK=chunk)
            S = mod.KVCompressor(self.model, self.tok).recon_scores(self.kv_copy(), {"input_ids": self.ids})
            M, pieces = self.manual(layers, plus, "local", chunk)
            self.assertLess(float((S - M).abs().max()), 1e-3, plus)
            # the chat prefix is never a reconstruction target: those slots get no score at all
            self.assertTrue(torch.equal(S[:, :, :self.prefix], torch.zeros_like(S[:, :, :self.prefix])), plus)
            # the last context token is inside the last replay chunk, so it must carry a score
            self.assertTrue(bool((S[:, :, -3:] > 0).all()), plus)
            # each context position is written by exactly the chunk that replays it, with that chunk's
            # denominator and W_O v slice, and the ranges tile [prefix, n) once per layer
            covered = torch.zeros(n, dtype=torch.int)
            for li, lo, hi, piece in pieces:
                self.assertLess(float((S[li, :, lo:hi] - piece).abs().max()), 1e-3, (plus, li, lo))
                covered[lo:hi] += 1
            self.assertTrue(torch.equal(covered[self.prefix:], torch.full((n - self.prefix,), len(self.kv))), plus)
            self.assertEqual(int(covered[:self.prefix].sum()), 0, plus)
        # the first chunk's sink count is min(n_sink, start_idx) and start_idx is the prefix length
        self.assertEqual(min(4, self.prefix), 3)
        self.assertEqual(fed[0].shape[0], comp.repeat_prompt("cpu").shape[1] + chunk)

    def test_global_scope_distributes_per_layer(self):
        n, L, H = self.kv[0][0].shape[2], len(self.kv), self.kv[0][0].shape[1]
        fake = torch.zeros(L, H, n)
        fake[0] = 1.0
        fake[1, :, ::37] = 2.0  # ten important slots in layer 1, the rest of layer 1 is worthless
        frac = sum(f for f, _ in load("v6").TIERS)
        mod0 = load("v6")
        fake[:, :, :mod0.SINK] = float("inf")  # compress forces these before it ranks
        fake[:, :, n - mod0.TAIL:] = float("inf")
        # independent recount: rank inside the scope unit and keep the first fraction of each unit
        sel = torch.zeros(L, H, n, dtype=torch.bool)
        flat = fake.reshape(-1)
        sel.view(-1)[flat.argsort(descending=True)[:round(frac * flat.numel())]] = True
        expect = sel.sum(-1)
        counts = {}
        for scope in ("layer", "global"):
            mod = load("v6", KVH_SCOPE=scope)
            comp = mod.KVCompressor(self.model, self.tok)
            comp.recon_scores = lambda kv, info: fake.clone()
            obj = torch.load(io.BytesIO(save_bytes(comp.compress(self.kv_copy(), None, {"input_ids": self.ids}))),
                             weights_only=False)
            out = mod.KVCompressor(self.model, self.tok).decompress(obj)
            total = round(frac * L * H * n)
            kept = [int(m.sum()) for k, v, m in out]
            self.assertEqual(sum(kept), total, scope)
            counts[scope] = kept
            for li, (k, v, m) in enumerate(out):
                self.assertEqual((m.dtype, tuple(m.shape)), (torch.bool, (1, H, k.shape[2])), scope)
                per_head = m[0].sum(-1)
                # the mask describes exactly the rows that were filled: everything past the count repeats
                # the per-head mean that decompress adds to the zero padding
                for h in range(H):
                    rows = k[0][h]
                    if per_head[h] < rows.shape[0]:
                        pad = rows[per_head[h]:]
                        self.assertTrue(torch.equal(pad, pad[:1].expand_as(pad)), scope)
                        self.assertFalse(torch.equal(rows[:per_head[h]], pad[:1].expand_as(rows[:per_head[h]])), scope)
        # a layer budget is uniform, a global one is not: layer 1 gets its ten important slots and little else
        self.assertEqual(counts["layer"], [counts["layer"][0]] * L)
        self.assertNotEqual(counts["global"][0], counts["global"][1])
        self.assertNotEqual(counts["global"], counts["layer"])  # a silent fallback to layer must fail here
        # ties inside a layer make the per-head split arbitrary, but the per-layer totals are determined
        self.assertEqual([int(m.sum()) for k, v, m in out], expect.sum(-1).tolist())
        important = torch.zeros(L, H, n, dtype=torch.bool)
        important[1, :, ::37] = True  # the only slots in layer 1 that are worth anything
        important[:, :, :mod0.SINK] = False
        important[:, :, n - mod0.TAIL:] = False
        self.assertEqual(int(sel[important].sum()), int(important.sum()))

    def test_global_scope_keeps_the_selected_slots(self):
        n, L, H = self.kv[0][0].shape[2], len(self.kv), self.kv[0][0].shape[1]
        mod0 = load("v6")
        # distinct scores, so the ranking has no ties and the expected slots are determined
        fake = torch.stack([torch.linspace(0, 1, n).expand(H, n), torch.linspace(0, 2, n).expand(H, n)])
        fake[:, :, :mod0.SINK] = float("inf")
        fake[:, :, n - mod0.TAIL:] = float("inf")
        # 8-bit rows and no centring or rotation, so a stored row can be matched back to the cache row it came from
        mod = load("v6", KVH_SCOPE="global", KVH_TIERS="0.2:8/8", KVH_CENTER="0", KVH_ROTATE="0")
        comp = mod.KVCompressor(self.model, self.tok)
        comp.recon_scores = lambda kv, info: fake.clone()
        obj = torch.load(io.BytesIO(save_bytes(comp.compress(self.kv_copy(), None, {"input_ids": self.ids}))),
                         weights_only=False)
        out = mod.KVCompressor(self.model, self.tok).decompress(obj)
        total = round(0.2 * L * H * n)
        sel = torch.zeros(L * H * n, dtype=torch.bool)
        sel[fake.reshape(-1).argsort(descending=True)[:total]] = True
        sel = sel.view(L, H, n)
        for li, (k, v, m) in enumerate(out):
            self.assertEqual(int(m.sum()), int(sel[li].sum()))
            for h in range(H):
                want = sel[li, h].nonzero().flatten()
                got = k[0][h, :m[0][h].sum()].float()
                cache = self.kv[li][0][0][h].float()
                near = ((got[:, None, :] - cache[None]).pow(2).sum(-1)).argmin(-1)
                self.assertTrue(torch.equal(near, want), (li, h))

    def test_rms8_range_and_fallback(self):
        n = 4
        for target, in_range in ((2 ** -12, False), (2 ** -10, True), (2 ** -3, True),
                                 (2 ** 5.9375, True), (2 ** 8, False)):
            torch.manual_seed(0)
            x = torch.randn(n, 128)
            x = x / x.norm(dim=-1, keepdim=True) * (128 ** 0.5) * target  # every row has exactly `target` rms
            mod = load("v6", KVH_RMS8=1)
            ref = load("v6", KVH_RMS8=0)
            d = mod.quant_rows(x, 3)
            # the 8-bit code covers [2^-10, 2^5.9375]; outside it the tensor must fall back to the fp16 scale
            self.assertEqual(d["rms"].dtype == torch.uint8, in_range, target)
            self.assertEqual(mod.SEEN["rms8"], 0 if in_range else 1, target)
            e8 = float((mod.dequant_rows(d, 3, n, "cpu") - x).pow(2).mean().sqrt() / target)
            d0 = ref.quant_rows(x, 3)
            self.assertEqual(d0["rms"].dtype, torch.half)
            e0 = float((ref.dequant_rows(d0, 3, n, "cpu") - x).pow(2).mean().sqrt() / target)
            self.assertLess(e8, e0 * 1.5 + 0.01, (target, e8, e0))
        # one out-of-range row sends the whole tensor to the fp16 scale, and the error stays at the fp16 level
        torch.manual_seed(1)
        x = torch.cat([torch.randn(2, 128), torch.randn(2, 128) * 2 ** 9])
        mod, ref = load("v6", KVH_RMS8=1), load("v6", KVH_RMS8=0)
        d = mod.quant_rows(x, 3)
        self.assertEqual(d["rms"].dtype, torch.half)
        self.assertEqual(mod.SEEN["rms8"], 1)
        rel = lambda r: float((r - x).pow(2).sum().div(x.pow(2).sum()).sqrt())
        self.assertLess(rel(mod.dequant_rows(d, 3, 4, "cpu")), rel(ref.dequant_rows(ref.quant_rows(x, 3), 3, 4, "cpu")) * 1.05 + 1e-6)

    def test_roundtrip_in_every_scope(self):
        n = self.kv[0][0].shape[2]
        L, H = len(self.kv), self.kv[0][0].shape[1]
        for scope in ("head", "layer", "global"):
            mod = load("v6", KVH_SCOPE=scope)
            comp, blob = self.compress(mod)
            out = mod.KVCompressor(self.model, self.tok).decompress(torch.load(io.BytesIO(blob), weights_only=False))
            self.assertEqual(len(out), L, scope)
            kept = 0
            for k, v, mask in out:
                self.assertEqual(k.shape, v.shape, scope)
                self.assertEqual((k.shape[0], k.shape[3]), (1, 128), scope)
                self.assertTrue(1 <= k.shape[2] <= n, scope)
                self.assertTrue(torch.isfinite(k).all() and torch.isfinite(v).all(), scope)
                self.assertEqual((mask.dtype, tuple(mask.shape)), (torch.bool, (1, H, k.shape[2])), scope)
                # sinks and the tail are forced into the first tier, so no head can lose them
                self.assertGreaterEqual(int(mask.sum(-1).min()), mod.SINK + mod.TAIL, scope)
                kept += int(mask.sum())
            # every scope keeps the same number of slots, only their distribution over layers and heads changes
            self.assertEqual(kept, round(sum(f for f, _ in mod.TIERS) * L * H * n), scope)

    def test_compress_leaves_no_hooks(self):
        comp = load("v6").KVCompressor(self.model, self.tok)
        comp.compress(self.kv_copy(), None, {"input_ids": self.ids})
        for m in self.model.modules():
            for name in ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks"):
                self.assertFalse(getattr(m, name), f"{type(m).__name__}.{name}")

    def test_anchor_token_order(self):
        chunk = 64
        body = self.ids[:, 3:]
        off, comp, _ = self.replay(chunk, anchor=False)
        on, comp_on, _ = self.replay(chunk, anchor=True)
        anchored = load("v6", KVH_CHUNK=chunk, KVH_ANCHOR=1)
        head = comp.repeat_prompt("cpu")
        self.assertEqual(len(off), len(on))
        for i, (a, b) in enumerate(zip(off, on)):
            self.assertEqual(a.tolist(), torch.cat([head, body[:, i * chunk:(i + 1) * chunk]], 1)[0].tolist())
            if i == 0:
                self.assertEqual(b.tolist(), a.tolist())  # the first chunk has no previous chunk to anchor
                continue
            # KVPress order: instruction, previous chunk's last 8 tokens, chat suffix, this chunk
            instr = comp_on.ids(anchored.REPEAT_FROM, "cpu")
            suffix = comp_on.ids(anchored.SUFFIX, "cpu")
            prev = body[:, i * chunk - 8:i * chunk]
            part = body[:, i * chunk:(i + 1) * chunk]
            self.assertEqual(b.tolist(), torch.cat([instr, prev, suffix, part], 1)[0].tolist())
            self.assertEqual(b.shape[0], instr.shape[1] + 8 + suffix.shape[1] + part.shape[1])
        # only the anchor differs, so the scores have to differ too
        a = comp.recon_scores(self.kv_copy(), {"input_ids": self.ids})
        b = comp_on.recon_scores(self.kv_copy(), {"input_ids": self.ids})
        self.assertGreater(float((a - b).abs().max()), 1e-4)

    def test_anchor_needs_a_second_chunk(self):
        one = load("v6", KVH_CHUNK=4096)
        on = load("v6", KVH_CHUNK=4096, KVH_ANCHOR=1)
        a = one.KVCompressor(self.model, self.tok).recon_scores(self.kv_copy(), {"input_ids": self.ids})
        b = on.KVCompressor(self.model, self.tok).recon_scores(self.kv_copy(), {"input_ids": self.ids})
        self.assertTrue(torch.equal(a, b))

    def test_entropy_coders_agree(self):
        outs = {}
        for ent in ("huff", "lzma"):
            mod = load("v6", KVH_ENT=ent)
            comp, blob = self.compress(mod)
            outs[ent] = (blob, mod.KVCompressor(self.model, self.tok).decompress(
                torch.load(io.BytesIO(blob), weights_only=False)))
        # the artifact says which coder each stream uses, so a huff-configured reader decodes lzma bytes
        cross = load("v6", KVH_ENT="huff").KVCompressor(self.model, self.tok).decompress(
            torch.load(io.BytesIO(outs["lzma"][0]), weights_only=False))
        for other in (outs["lzma"][1], cross):
            for (k1, v1, m1), (k2, v2, m2) in zip(outs["huff"][1], other):
                self.assertTrue(torch.equal(k1, k2) and torch.equal(v1, v2) and torch.equal(m1, m2))
        self.assertLessEqual(len(outs["lzma"][0]), len(outs["huff"][0]))
        rms = load("v6", KVH_RMS8=1)
        out = rms.KVCompressor(self.model, self.tok).decompress(torch.load(
            io.BytesIO(self.compress(rms)[1]), weights_only=False))
        for (k1, v1, m1), (k2, v2, m2) in zip(outs["huff"][1], out):
            self.assertEqual(k1.shape, k2.shape)
            self.assertTrue(torch.isfinite(k2).all() and torch.isfinite(v2).all())

    def test_scope_moves_bytes_less_than_one_percent(self):
        v5 = load("v5")
        with NoCuda():
            five = save_bytes(v5.KVCompressor(self.model, self.tok).compress(
                self.kv_copy(), None, {"input_ids": self.ids}))
        for scope in ("global", "head"):
            six = self.compress(load("v6", KVH_SCOPE=scope))[1]
            self.assertLess(abs(len(six) - len(five)) / len(five), 0.01, scope)

    def test_empty_tier_stores_no_nan(self):
        mod = load("v6", KVH_TIERS="0.001:8,0.002:4")  # the forced sinks fill tier 0, tier 1 gets no slot
        comp, blob = self.compress(mod)
        obj = torch.load(io.BytesIO(blob), weights_only=False)
        for t in tensors(obj):
            self.assertTrue(torch.isfinite(t.float()).all())
        out = mod.KVCompressor(self.model, self.tok).decompress(obj)
        self.assertTrue(all(torch.isfinite(k).all() for k, v, m in out))

    def test_tier_edges(self):
        mod = load("v6", KVH_TIERS="0.20:3/2")
        edges = mod.tier_edges(400, 200)
        self.assertEqual(edges[0], 0)
        self.assertGreaterEqual(edges[1], mod.SINK + mod.TAIL)  # forced sink and tail slots fit in tier 0
        self.assertEqual(edges, sorted(edges))
        self.assertEqual(edges[-1], round(0.20 * 400))
        self.assertEqual(load("v6", KVH_TIERS="1.0:3/2").tier_edges(400, 200)[-1], 400)
        self.assertEqual(load("v6", KVH_TIERS="0.001:8").tier_edges(400, 200)[-1],
                         (mod.SINK + mod.TAIL) * 400 // 200)

    def test_bad_switch_values_are_rejected(self):
        for env, word in (({"KVH_SCORE": "kvzip++"}, "KVH_SCORE"), ({"KVH_SCOPE": "model"}, "KVH_SCOPE"),
                          ({"KVH_DENOM": "chunk"}, "KVH_DENOM"), ({"KVH_PREC": "fp16"}, "KVH_PREC"),
                          ({"KVH_ENT": "zstd"}, "KVH_ENT"), ({"KVH_POOL": "2"}, "KVH_POOL"),
                          ({"KVH_CHUNK": "0"}, "KVH_CHUNK")):
            with self.assertRaisesRegex(ValueError, word):
                load("v6", **env)


if __name__ == "__main__":
    unittest.main()
