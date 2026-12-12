"""CPU contract for solutions/r1c_metric_probe.py: no model, no GPU, no dataset, no answers.

Every reference below is written independently of the module under test (explicit float64 loops, an
index-by-index rotate_half, an explicit column slice), so a wrong GQA grouping, a missing RoPE, a missing
q_norm or a transposed o_proj slice shows up as a number mismatch rather than as agreement with itself.
"""
import json
import math
import sys
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "solutions"))

from solutions import r1c_metric_probe as probe  # noqa: E402


# ---------------------------------------------------------------- independent references


def ref_sigma(q, kv_heads):
    """Direct reference: sum of outer products over each contiguous GQA group's heads and all tokens."""
    q = q.detach().double()
    hq, m, d = q.shape
    g = hq // kv_heads
    out = torch.zeros(kv_heads, d, d, dtype=torch.float64)
    for h in range(kv_heads):
        for j in range(g):
            head = q[h * g + j]  # contiguous group: kv head h owns query heads h*g .. h*g+g-1
            for t in range(m):
                out[h] += torch.outer(head[t], head[t])
    return (out / (m * g * d * d)).float()


def ref_sigma_interleaved(q, kv_heads):
    """The other plausible grouping (query head j belongs to kv head j % kv_heads), used to show the order matters."""
    q = q.detach().double()
    hq, m, d = q.shape
    g = hq // kv_heads
    out = torch.zeros(kv_heads, d, d, dtype=torch.float64)
    for j in range(hq):
        for t in range(m):
            out[j % kv_heads] += torch.outer(q[j, t], q[j, t])
    return (out / (m * g * d * d)).float()


def ref_out_gram(wo, head, d):
    """One query head's Gram, kept as the building block the group matrix must NOT be equal to."""
    blk = wo.detach().double()[:, head * d:(head + 1) * d]
    return (blk.transpose(0, 1) @ blk).float()


def ref_group_gram(wo, group, d, heads_per_group):
    """Direct reference for M_v: sum over the group's query heads of that head's [d, d] Gram."""
    out = torch.zeros(d, d, dtype=torch.float64)
    for head in range(group * heads_per_group, (group + 1) * heads_per_group):
        blk = wo.detach().double()[:, head * d:(head + 1) * d]
        out += blk.transpose(0, 1) @ blk
    return out.float()


def ref_rope(x, cos, sin):
    """rotate_half written pair by pair (i, i+d/2), not as cat([-x[half:], x[:half]])."""
    d = x.shape[-1]
    half = d // 2
    out = torch.empty_like(x)
    for i in range(half):
        c, s = cos[..., i], sin[..., i]
        a, b = x[..., i], x[..., i + half]
        out[..., i] = a * c - b * s
        out[..., i + half] = b * c + a * s
    return out


def ref_post_rope(mod, hidden, d, cos, sin, norm=True, rotate=True, proj="q_proj", normname="q_norm"):
    """proj -> (optional RMSNorm over head_dim) -> rotate_half, with the duplicated-frequency cos/sin."""
    x = getattr(mod, proj)(hidden).view(*hidden.shape[:-1], -1, d)
    if norm:
        rms = x.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
        x = x / rms * getattr(mod, normname).weight
    x = x.transpose(1, 2)  # [1, heads, m, d]
    return ref_rope(x, cos[:, None], sin[:, None]) if rotate else x


def positions(m, d, theta=10_000.0):
    """cos/sin exactly as HF builds them: one frequency per pair, duplicated over the two halves."""
    inv = 1.0 / theta ** (torch.arange(0, d, 2, dtype=torch.float32) / d)
    ang = torch.arange(m, dtype=torch.float32)[:, None] * inv[None, :]
    emb = torch.cat([ang, ang], -1)
    return torch.cos(emb)[None], torch.sin(emb)[None]


def ref_attention(q, k, heads_per_group):
    """Loop reference: causal softmax per (query head, position), float64, independent of the module's einsum."""
    q, k = q.detach().double(), k.detach().double()
    kv_heads, n, d = k.shape
    m = q.shape[1]
    out = torch.zeros(kv_heads * heads_per_group, m, n, dtype=torch.float64)
    for head in range(kv_heads * heads_per_group):
        for t in range(m):
            logit = [(q[head, t] * k[head // heads_per_group, s]).sum() / math.sqrt(d) for s in range(n)]
            keep = [x if s <= t else torch.tensor(-math.inf, dtype=torch.float64)
                    for s, x in enumerate(logit)]
            ex = torch.tensor([x.exp() if torch.isfinite(x) else 0.0 for x in keep], dtype=torch.float64)
            out[head, t] = ex / ex.sum()
    return out.float()


class TinyAttn(torch.nn.Module):
    """The three attributes post_rope reads, plus a forward that takes the model's kwargs."""

    def __init__(self, hidden, heads, d, layer_idx, with_embeddings=True, kv_heads=None):
        super().__init__()
        self.head_dim = d
        self.layer_idx = layer_idx
        self.with_embeddings = with_embeddings
        self.heads, self.kv_heads = heads, kv_heads or heads
        self.q_proj = torch.nn.Linear(hidden, heads * d, bias=True)
        self.q_norm = torch.nn.RMSNorm(d, eps=1e-6)
        self.k_proj = torch.nn.Linear(hidden, self.kv_heads * d, bias=True)
        self.k_norm = torch.nn.RMSNorm(d, eps=1e-6)
        self.o_proj = torch.nn.Linear(heads * d, hidden, bias=False)

    def forward(self, hidden_states=None, position_embeddings=None):
        if not self.with_embeddings:
            return hidden_states
        return hidden_states


class TinyLayer(torch.nn.Module):
    def __init__(self, attn):
        super().__init__()
        self.self_attn = attn


class TinyModel(torch.nn.Module):
    def __init__(self, hidden, heads, d, layers):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList(
            TinyLayer(TinyAttn(hidden, heads, d, i)) for i in range(layers))


def tiny(hidden=10, heads=4, d=4, layers=2, seed=0):
    torch.manual_seed(seed)
    return TinyModel(hidden, heads, d, layers)


def tiny_forward(model, cos, sin, hidden=None):
    def run(ids):
        h = hidden if hidden is not None else torch.randn(1, ids.shape[1],
                                                         model.model.layers[0].self_attn.q_proj.in_features)
        model._last_hidden = h
        for layer in model.model.layers:
            layer.self_attn(hidden_states=h, position_embeddings=(cos, sin))
    return run


# ---------------------------------------------------------------- post_rope


def test_post_rope_matches_independent_pair_rotation():
    model = tiny()
    mod = model.model.layers[0].self_attn
    cos, sin = positions(7, mod.head_dim)
    hidden = torch.randn(1, 7, mod.q_proj.in_features)
    got = probe.post_rope(mod, hidden, "q_proj", "q_norm", cos, sin)
    want = ref_post_rope(mod, hidden, mod.head_dim, cos, sin)
    assert tuple(got.shape) == (1, 4, 7, 4)
    assert torch.allclose(got, want, atol=1e-6)


def test_post_rope_actually_rotates_and_normalises():
    """Without the rotation or without q_norm the number changes: a silently skipped step cannot pass."""
    model = tiny()
    mod = model.model.layers[0].self_attn
    cos, sin = positions(7, mod.head_dim)
    hidden = torch.randn(1, 7, mod.q_proj.in_features)
    got = probe.post_rope(mod, hidden, "q_proj", "q_norm", cos, sin)
    no_rotation = ref_post_rope(mod, hidden, mod.head_dim, cos, sin, rotate=False)
    assert not torch.allclose(got, no_rotation), "RoPE was skipped"
    assert torch.allclose(got.norm(dim=-1), no_rotation.norm(dim=-1), atol=1e-5), "a rotation keeps the norm"
    without_norm = ref_post_rope(mod, hidden, mod.head_dim, cos, sin, norm=False)
    assert not torch.allclose(got, without_norm, atol=1e-3), "q_norm was skipped"
    # at position 0 cos = 1 and sin = 0, so the rotation is the identity and only q_norm is left
    cos0, sin0 = positions(1, mod.head_dim)
    first = probe.post_rope(mod, hidden[:, :1], "q_proj", "q_norm", cos0, sin0)
    normed = ref_post_rope(mod, hidden[:, :1], mod.head_dim, cos0, sin0, rotate=False)
    assert torch.allclose(first, normed, atol=1e-6)


def test_post_rope_without_norm_attribute_skips_norm():
    model = tiny()
    mod = model.model.layers[0].self_attn
    del mod.q_norm
    cos, sin = positions(5, mod.head_dim)
    hidden = torch.randn(1, 5, mod.q_proj.in_features)
    got = probe.post_rope(mod, hidden, "q_proj", "q_norm", cos, sin)
    want = ref_post_rope(mod, hidden, mod.head_dim, cos, sin, norm=False)
    assert torch.allclose(got, want, atol=1e-6)


def test_post_rope_detaches():
    model = tiny()
    mod = model.model.layers[0].self_attn
    cos, sin = positions(4, mod.head_dim)
    hidden = torch.randn(1, 4, mod.q_proj.in_features, requires_grad=True)
    got = probe.post_rope(mod, hidden, "q_proj", "q_norm", cos, sin)
    assert got.grad_fn is None and not got.requires_grad
    assert got.device == hidden.device


# ---------------------------------------------------------------- Sigma_q


def test_sigma_q_matches_direct_reference():
    torch.manual_seed(1)
    q = torch.randn(4, 7, 3)
    got = probe.sigma_q(q, kv_heads=2)
    want = ref_sigma(q, kv_heads=2)
    assert tuple(got.shape) == (2, 3, 3)
    assert got.dtype == torch.float32
    assert torch.allclose(got, want, atol=1e-7)
    assert torch.allclose(got, got.transpose(-1, -2), atol=1e-7)


def test_sigma_q_uses_contiguous_gqa_groups():
    """The contiguous grouping is the model's; the interleaved one is a different number here."""
    torch.manual_seed(2)
    q = torch.randn(4, 5, 3)
    got = probe.sigma_q(q, kv_heads=2)
    assert torch.allclose(got, ref_sigma(q, kv_heads=2), atol=1e-7)
    assert not torch.allclose(got, ref_sigma_interleaved(q, kv_heads=2), atol=1e-4)


def test_sigma_q_heads_do_not_crosstalk():
    one = torch.zeros(4, 6, 3)
    one[3] = 2.0  # only the last head, which belongs to group 1
    got = probe.sigma_q(one, kv_heads=2)
    assert torch.allclose(got[0], torch.zeros(3, 3))
    assert torch.allclose(got[1], ref_sigma(one, kv_heads=2)[1], atol=1e-7)
    # with energy in both heads of group 0: permuting inside the group changes nothing, moving one across does
    q = torch.zeros(4, 6, 3)
    q[0], q[1], q[3] = 1.0, 3.0, 2.0
    base = probe.sigma_q(q, kv_heads=2)
    perm = q.clone()
    perm[[0, 1]] = perm[[1, 0]]
    assert torch.allclose(probe.sigma_q(perm, kv_heads=2), base, atol=1e-7)
    cross = q.clone()
    cross[[1, 2]] = cross[[2, 1]]
    assert not torch.allclose(probe.sigma_q(cross, kv_heads=2), base, atol=1e-6)


def test_sigma_q_accumulator_chunks_equal_one_shot():
    torch.manual_seed(3)
    q = torch.randn(4, 11, 3)
    acc = probe.SigmaAccumulator(kv_heads=2, head_dim=3, chunk=4)
    for a in range(0, 11, 4):
        acc.add(q[:, a:a + 4])
    assert acc.tokens == 11
    assert torch.allclose(acc.value(), probe.sigma_q(q, kv_heads=2), atol=1e-7)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_sigma_q_rejects_non_finite(bad):
    q = torch.randn(4, 5, 3)
    q[2, 3, 1] = bad
    with pytest.raises(ValueError, match="finite"):
        probe.sigma_q(q, kv_heads=2)
    acc = probe.SigmaAccumulator(kv_heads=2, head_dim=3)
    with pytest.raises(ValueError, match="finite"):
        acc.add(q)


def test_sigma_q_rejects_bad_geometry():
    with pytest.raises(ValueError, match="kv heads"):
        probe.sigma_q(torch.randn(4, 5, 3), kv_heads=3)
    with pytest.raises(ValueError):
        probe.sigma_q(torch.randn(4, 0, 3), kv_heads=2)
    with pytest.raises(ValueError):
        probe.sigma_q(torch.randn(2, 4, 5, 3), kv_heads=2)  # batch 2


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_sigma_q_detaches_on_input_device(device):
    q = torch.randn(4, 5, 3, device=device, requires_grad=True)
    got = probe.sigma_q(q, kv_heads=2)
    assert got.device == q.device
    assert got.grad_fn is None and not got.requires_grad


# ---------------------------------------------------------------- M_v


def test_out_gram_aggregates_the_group_not_one_query_head():
    """M_v[g] is the group's four-head block summed: one [d, d] per KV head, not a per-query-head matrix."""
    torch.manual_seed(4)
    wo = torch.randn(10, 32)  # hidden 10 != 8 query heads * head_dim 4; 2 kv heads x 4 heads
    got = probe.out_gram(wo, group=1, head_dim=4, heads_per_group=4)
    assert tuple(got.shape) == (4, 4), "one [d, d] per KV head, never [heads*d, heads*d]"
    assert got.dtype == torch.float32
    assert torch.allclose(got, ref_group_gram(wo, 1, 4, 4), atol=1e-6)
    # it is the sum over the group's heads, so it is strictly larger than any single head's Gram
    for head in (4, 5, 6, 7):
        single = ref_out_gram(wo, head, 4)
        assert not torch.allclose(got, single, atol=1e-5), f"group 1 collapsed onto query head {head}"
    # ... and it equals the sum of exactly those four
    assert torch.allclose(got, sum(ref_out_gram(wo, h, 4) for h in (4, 5, 6, 7)), atol=1e-6)
    assert torch.allclose(got, got.transpose(-1, -2), atol=1e-7)
    assert torch.linalg.eigvalsh(got.double()).min() > -1e-6
    # groups do not bleed into each other
    assert not torch.allclose(got, probe.out_gram(wo, group=0, head_dim=4, heads_per_group=4), atol=1e-4)


def test_out_gram_rejects_bad_shapes():
    with pytest.raises(ValueError, match="multiple"):
        probe.out_gram(torch.randn(10, 11), group=0, head_dim=3, heads_per_group=1)
    with pytest.raises(ValueError, match="group"):
        probe.out_gram(torch.randn(10, 12), group=4, head_dim=3, heads_per_group=2)
    with pytest.raises(ValueError, match="group"):
        probe.out_gram(torch.randn(10, 12), group=0, head_dim=3, heads_per_group=5)
    with pytest.raises(ValueError):
        probe.out_gram(torch.randn(12), group=0, head_dim=3, heads_per_group=1)
    bad = torch.randn(10, 12)
    bad[3, 5] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        probe.out_gram(bad, group=0, head_dim=3, heads_per_group=2)


def test_out_gram_detaches():
    wo = torch.randn(10, 12, requires_grad=True)
    got = probe.out_gram(wo, group=0, head_dim=3, heads_per_group=2)
    assert got.grad_fn is None and not got.requires_grad


# ---------------------------------------------------------------- collection through the model


def test_collect_uses_hooks_and_orders_layers():
    model = tiny()
    cos, sin = positions(6, 4)
    got, tokens = probe.collect(model, tiny_forward(model, cos, sin),
                                [torch.zeros(1, 6, dtype=torch.long)], kv_heads=2, head_dim=4)
    assert len(got) == 2 and tokens == [6, 6]
    hidden = model._last_hidden
    for i, layer in enumerate(model.model.layers):
        mod = layer.self_attn
        want = ref_sigma(ref_post_rope(mod, hidden, 4, cos, sin)[0], kv_heads=2)
        assert torch.allclose(got[i], want, atol=1e-6), f"layer {i}"
    # hooks must be removed, whatever happened
    assert all(len(layer.self_attn._forward_pre_hooks) == 0 for layer in model.model.layers)


def test_collect_accumulates_segments():
    model = tiny()
    seg = torch.zeros(1, 3, dtype=torch.long)
    fixed = torch.randn(1, 3, 10)
    run = tiny_forward(model, *positions(3, 4), hidden=fixed)
    one, t1 = probe.collect(model, run, [seg], kv_heads=2, head_dim=4)
    two, t2 = probe.collect(model, run, [seg, seg], kv_heads=2, head_dim=4)
    assert t1 == [3, 3] and t2 == [6, 6], "tokens must accumulate per layer"
    # the same rows seen twice must average to the same second moment, not overwrite the first segment
    assert torch.allclose(two[0], one[0], atol=1e-7)
    assert [tuple(x.shape) for x in two] == [tuple(x.shape) for x in one]


def test_collect_fails_closed_without_position_embeddings():
    model = tiny()
    model.model.layers[0].self_attn.with_embeddings = False

    def run(ids):
        h = torch.randn(1, ids.shape[1], 10)
        for layer in model.model.layers:
            layer.self_attn(hidden_states=h)

    with pytest.raises(ValueError, match="position_embeddings"):
        probe.collect(model, run, [torch.zeros(1, 4, dtype=torch.long)], kv_heads=2, head_dim=4)


def test_real_geometry_shapes_without_a_model():
    """Qwen3-8B's geometry: 36 layers, 32 query heads, 8 kv heads, head_dim 128 -> [36, 8, 128, 128]."""
    torch.manual_seed(5)
    model = tiny(hidden=16, heads=32, d=128, layers=36)
    cos, sin = positions(2, 128)
    sig, tokens = probe.collect(model, tiny_forward(model, cos, sin),
                                [torch.zeros(1, 2, dtype=torch.long)], kv_heads=8, head_dim=128)
    sigma = torch.stack(sig)
    mv = torch.stack([probe.out_gram(layer.self_attn.o_proj.weight, g, 128, 4)
                      for layer in model.model.layers for g in range(8)]).view(36, 8, 128, 128)
    assert tuple(sigma.shape) == (36, 8, 128, 128)
    assert tuple(mv.shape) == (36, 8, 128, 128)
    assert sigma.dtype == torch.float32 and mv.dtype == torch.float32
    assert tokens == [2] * 36


# ---------------------------------------------------------------- attention equivalence gate


def test_attention_probs_matches_direct_reference():
    torch.manual_seed(7)
    q, k = torch.randn(4, 5, 3), torch.randn(2, 5, 3)
    got = probe.attention_probs(q, k, heads_per_group=2)
    assert tuple(got.shape) == (4, 5, 5)
    assert torch.allclose(got, ref_attention(q, k, heads_per_group=2), atol=1e-6)
    assert torch.allclose(got.sum(-1), torch.ones(4, 5), atol=1e-6)
    assert torch.allclose(torch.triu(got, diagonal=1), torch.zeros(4, 5, 5), atol=1e-7)


def test_check_attention_fails_closed():
    torch.manual_seed(8)
    q, k = torch.randn(4, 5, 3), torch.randn(2, 5, 3)
    ours = probe.attention_probs(q, k, heads_per_group=2)
    assert probe.check_attention(ours, ours.clone()) == pytest.approx(0.0, abs=1e-7)
    off = ours.clone()
    off[0, 0, 0] += 0.5
    with pytest.raises(ValueError, match="attention"):
        probe.check_attention(ours, off)
    with pytest.raises(ValueError, match="shapes"):
        probe.check_attention(ours, ours[:3])
    nan = ours.clone()
    nan[1, 2, 3] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        probe.check_attention(ours, nan)


class FakeCausalLM(torch.nn.Module):
    """Enough of a causal LM for verify_attention: layers with the real hook kwargs, and its own attentions."""

    def __init__(self, layers, hidden, attentions="own"):
        super().__init__()
        self.config = types.SimpleNamespace(_attn_implementation="sdpa")
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList(layers)
        self._hidden, self._emb, self._own = hidden, None, attentions

    def set_attn_implementation(self, name):
        self.config._attn_implementation = name

    def forward(self, input_ids=None, output_attentions=False, use_cache=False):
        if self._own is None:
            return types.SimpleNamespace(attentions=None)
        if isinstance(self._own, tuple):  # an injected matrix: still run the layers so the hooks fire
            for layer in self.model.layers:
                layer.self_attn(hidden_states=self._hidden, position_embeddings=self._emb)
            return types.SimpleNamespace(attentions=self._own)
        cos, sin = self._emb
        attns = []
        for layer in self.model.layers:
            mod = layer.self_attn
            mod(hidden_states=self._hidden, position_embeddings=(cos, sin))
            d = mod.head_dim
            q = ref_post_rope(mod, self._hidden, d, cos, sin)[0]
            k = ref_post_rope(mod, self._hidden, d, cos, sin, proj="k_proj", normname="k_norm")[0]
            attns.append(ref_attention(q, k, mod.heads // mod.kv_heads)[None])
        return types.SimpleNamespace(attentions=tuple(attns))


def test_verify_attention_passes_on_matching_attention_and_restores_the_backend():
    torch.manual_seed(9)
    cos, sin = positions(5, 4)
    layers = [TinyLayer(TinyAttn(10, 4, 4, i, kv_heads=2)) for i in range(2)]
    model = FakeCausalLM(layers, hidden=torch.randn(1, 5, 10))
    model._emb = (cos, sin)
    got = probe.verify_attention(model, torch.zeros(1, 5, dtype=torch.long), heads_per_group=2)
    assert got["layers"] == 2 and got["tokens"] == 5
    assert got["max_abs_diff"] < probe.ATTN_ATOL
    assert model.config._attn_implementation == "sdpa", "the backend must be restored"
    assert all(len(layer.self_attn._forward_pre_hooks) == 0 for layer in model.model.layers)


def test_verify_attention_fails_closed_on_a_wrong_convention():
    """If the probe's q were pre-RoPE, the comparison must raise rather than report a number."""
    torch.manual_seed(10)
    cos, sin = positions(5, 4)
    layers = [TinyLayer(TinyAttn(10, 4, 4, 0, kv_heads=2))]
    model = FakeCausalLM(layers, hidden=torch.randn(1, 5, 10))
    model._emb = (cos, sin)
    mod = layers[0].self_attn
    d = mod.head_dim
    q = ref_post_rope(mod, model._hidden, d, cos, sin, rotate=False)[0]  # MUTANT: no RoPE
    k = ref_post_rope(mod, model._hidden, d, cos, sin, proj="k_proj", normname="k_norm")[0]
    model._own = (ref_attention(q, k, 2)[None],)
    with pytest.raises(ValueError, match="attention"):
        probe.verify_attention(model, torch.zeros(1, 5, dtype=torch.long), heads_per_group=2)


def test_verify_attention_refuses_a_model_that_returns_no_attentions():
    model = FakeCausalLM([TinyLayer(TinyAttn(10, 4, 4, 0, kv_heads=2))], hidden=torch.randn(1, 4, 10),
                         attentions=None)
    with pytest.raises(ValueError, match="attention matrices"):
        probe.verify_attention(model, torch.zeros(1, 4, dtype=torch.long), heads_per_group=2)
    assert model.config._attn_implementation == "sdpa"


# ---------------------------------------------------------------- store, manifest, provenance


def fake_store():
    torch.manual_seed(6)
    sig = [torch.rand(2, 3, 3) for _ in range(2)]
    mv = [torch.eye(3).repeat(2, 1, 1) for _ in range(2)]
    prov = dict(model="Qwen/Qwen3-8B", model_revision=probe.MODEL_REVISION,
                dataset=probe.DATASET, dataset_revision=probe.DATASET_REVISION,
                config=probe.DATA_CONFIG, split=probe.DATA_SPLIT, data_file=probe.DATA_FILE,
                data_file_sha256="0" * 64, text_column=probe.TEXT_COLUMN, seed=0,
                segments=1, tokens=8, weights_hashed=False,
                weight_files=[{"name": "model.safetensors", "bytes": 1}], config_sha256="1" * 64)
    return probe.metric_store(sig, mv, provenance=prov, kv_heads=2, head_dim=3,
                              q_heads=4, accumulate={"dtype": "float64", "chunk_tokens": 2048})


def test_metric_store_shapes_hashes_and_coordinates():
    store = fake_store()
    assert tuple(store["sigma_q"].shape) == (2, 2, 3, 3)
    assert tuple(store["m_v"].shape) == (2, 2, 3, 3)
    assert store["sigma_q"].dtype == torch.float32 and store["m_v"].dtype == torch.float32
    assert store["q_per_group"] == 2 and store["q_heads"] == 4 and store["kv_heads"] == 2
    assert len(store["coords"]) == 4
    assert store["coords"][3] == dict(layer=1, kv_head=1, query_heads=[2, 3], o_proj_group=1,
                                      o_proj_columns=[6, 12], heads_in_block=2)
    for key in ("sigma_q", "m_v", "trace_mv_sigma"):
        assert len(store["sha256"][key]) == 64
    assert store["official_asset"] is False
    want = torch.stack([torch.diagonal(store["sigma_q"][l].double() @ store["m_v"][l].double(), dim1=-2,
                                       dim2=-1).sum(-1) for l in range(2)])
    assert torch.allclose(store["trace_mv_sigma"], want.float(), atol=1e-6)


def test_inference_mode_tensors_survive_the_artifact_path(tmp_path):
    """collect() runs under inference_mode(); the store, the hashes and torch.save must still accept them."""
    model = tiny()
    with torch.inference_mode():
        sigmas, _ = probe.collect(model, tiny_forward(model, *positions(3, 4)),
                                  [torch.zeros(1, 3, dtype=torch.long)], kv_heads=2, head_dim=4)
        mvs = [torch.stack([probe.out_gram(layer.self_attn.o_proj.weight, g, 4, 2)
                            for g in range(2)]) for layer in model.model.layers]
        assert sigmas[0].is_inference()
    store = probe.metric_store(sigmas, mvs, provenance=fake_store()["provenance"], kv_heads=2, head_dim=4,
                               q_heads=4, accumulate=dict(dtype="float64", chunk_tokens=2048))
    probe.write_artifacts(store, tmp_path, resources=dict(gpu_type="none", gpus=0, wall_seconds=0.0, su=0.0))
    assert (tmp_path / "metric.pt").is_file()


def test_coords_state_the_group_relationship():
    """coords must say which query heads and which o_proj block a KV head owns, for every [layer, kv_head]."""
    torch.manual_seed(11)
    wo = torch.randn(10, 32)  # 8 query heads of d 4 over 2 kv heads
    sig = [torch.rand(2, 4, 4) for _ in range(2)]
    mv = [torch.stack([probe.out_gram(wo, g, 4, 4) for g in range(2)]) for _ in range(2)]
    store = probe.metric_store(sig, mv, provenance=fake_store()["provenance"], kv_heads=2, head_dim=4,
                               q_heads=8, accumulate={})
    by_key = {(c["layer"], c["kv_head"]): c for c in store["coords"]}
    assert by_key[(0, 1)] == dict(layer=0, kv_head=1, query_heads=[4, 5, 6, 7], o_proj_group=1,
                                  o_proj_columns=[16, 32], heads_in_block=4)
    assert by_key[(1, 0)]["query_heads"] == [0, 1, 2, 3]
    # the o_proj block a coord names is the block the stored M_v was built from
    for (layer, g), c in by_key.items():
        start, stop = c["o_proj_columns"]
        blk = wo[:, start:stop].double()
        want = torch.einsum("ohi,ohj->ij", blk.view(blk.shape[0], 4, 4), blk.view(blk.shape[0], 4, 4)).float()
        assert torch.allclose(store["m_v"][layer, g], want, atol=1e-6)
    assert "per KV head" in store["m_v_semantics"] and "not one per query head" in store["m_v_semantics"]


def test_metric_store_forces_cpu_float32():
    """Whatever dtype/device the collector produced, the artifact carries CPU float32."""
    torch.manual_seed(12)
    sig = [torch.rand(2, 3, 3, dtype=torch.float64) for _ in range(2)]
    mv = [torch.eye(3, dtype=torch.float64).repeat(2, 1, 1) for _ in range(2)]
    store = probe.metric_store(sig, mv, provenance=fake_store()["provenance"], kv_heads=2, head_dim=3,
                               q_heads=4, accumulate={})
    for key in ("sigma_q", "m_v", "trace_mv_sigma"):
        assert store[key].device.type == "cpu", key
        assert store[key].dtype == torch.float32, key
    assert store["dtypes"] == {"sigma_q": "torch.float32", "m_v": "torch.float32",
                              "trace_mv_sigma": "torch.float32"}


def test_trace_is_the_expected_output_norm_of_a_query_covariant_error():
    """Tr(Sigma_q @ M_v) must equal E_{delta ~ N(0, Sigma_q)}[delta^T M_v delta]; that is all it claims."""
    torch.manual_seed(13)
    d = 4
    a = torch.randn(d, d, dtype=torch.float64)
    sigma = (a @ a.T + d * torch.eye(d, dtype=torch.float64)) / (d * d)  # a valid Sigma_q-shaped covariance
    wo = torch.randn(12, 32, dtype=torch.float64)  # hidden 12, 2 kv heads x 4 heads of d 4
    m_v = torch.stack([probe.out_gram(wo.float(), g, d, 4).double() for g in range(2)])  # [2, d, d]
    sig = sigma.repeat(2, 1, 1)  # [2, d, d]: the same covariance for both KV heads of a layer
    store = probe.metric_store([sig.float()] * 2, [m_v.float()] * 2, provenance=fake_store()["provenance"],
                               kv_heads=2, head_dim=d, q_heads=8, accumulate={})
    gen = torch.Generator().manual_seed(0)
    chol = torch.linalg.cholesky(sigma)
    draws = torch.randn(40000, d, generator=gen, dtype=torch.float64) @ chol.T
    for g in range(2):
        # delta^T M_v delta, and separately the sum over the group's heads of |W_o_h delta|^2
        quad = torch.einsum("nd,de,ne->n", draws, m_v[g], draws).mean()
        heads = [wo[:, h * d:(h + 1) * d] @ draws.T for h in range(g * 4, (g + 1) * 4)]
        total = sum((x * x).sum(0) for x in heads).mean()
        # M_v is float32 by contract, so the identity is exact only to float32 round-off
        assert torch.allclose(quad, total, rtol=1e-5), "M_v is not the group's summed block Gram"
        assert abs(float(quad) - float(store["trace_mv_sigma"][0, g])) < 0.05 * abs(float(quad))


def test_metric_store_refuses_non_finite():
    sig = [torch.zeros(2, 3, 3), torch.zeros(2, 3, 3)]
    sig[0][1, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        probe.metric_store(sig, [torch.eye(3).repeat(2, 1, 1)] * 2, provenance=fake_store()["provenance"],
                           kv_heads=2, head_dim=3, q_heads=4, accumulate={})


def test_write_artifacts_manifest_is_metadata_only(tmp_path):
    resources = dict(gpu_type="none", gpus=0, wall_seconds=0.0, su=0.0)
    out = probe.write_artifacts(fake_store(), tmp_path, resources=resources)
    manifest = json.loads((tmp_path / "output.json").read_text())
    assert (tmp_path / "metric.pt").is_file()
    assert out["metric_pt_sha256"] == manifest["sha256"]["metric_pt"]
    assert manifest["artifact"] == "metric.pt"
    assert manifest["official_asset"] is False
    assert manifest["dtypes"]["sigma_q"] == "torch.float32"
    assert manifest["shapes"]["sigma_q"] == [2, 2, 3, 3]
    assert manifest["input"]["model_revision"] == probe.MODEL_REVISION
    assert manifest["input"]["split"] == "train"
    assert manifest["domain"]["kind"] == "public_generic_text"
    assert set(manifest["resources"]) == {"gpu_type", "gpus", "wall_seconds", "su"}
    flat = json.dumps(manifest).lower()
    for banned in ("question", "answer", "prediction", "per-item", "per_example", "label"):
        assert banned not in flat, banned
    assert set(manifest) <= set(probe.MANIFEST_KEYS)


def test_write_artifacts_refuses_assets_anywhere_in_the_path(tmp_path, tmp_path_factory):
    """Not just a basename: any component of the literal path, at any depth."""
    for path in (tmp_path / "assets", tmp_path / "official" / "assets" / "run", tmp_path / "Assets" / "x"):
        with pytest.raises(ValueError, match="assets"):
            probe.write_artifacts(fake_store(), path, resources={})
    clean = tmp_path_factory.mktemp("clean")
    with pytest.raises(ValueError, match="resources"):
        probe.write_artifacts(fake_store(), clean / "ok", resources={})


def test_write_artifacts_refuses_an_unexpanded_variable_path(tmp_path):
    """The controller's literal '$XDG_CACHE_HOME/...' must be an error, not a literal directory on disk."""
    resources = dict(gpu_type="none", gpus=0, wall_seconds=0.0, su=0.0)
    for literal in (f"{tmp_path}/$XDG_CACHE_HOME/kimi-metric-r1c", f"{tmp_path}/${{XDG_CACHE_HOME}}/x",
                    f"{tmp_path}/~/r1c_metric"):
        with pytest.raises(ValueError, match="unexpanded"):
            probe.write_artifacts(fake_store(), literal, resources=resources)
    assert sorted(p.name for p in tmp_path.iterdir()) == [], "a refused path must create nothing"
    # the exact string from the failed controller attempt
    with pytest.raises(ValueError, match="unexpanded"):
        probe.write_artifacts(fake_store(), "$XDG_CACHE_HOME/kimi-metric-r1c", resources=resources)
    assert not Path("$XDG_CACHE_HOME").exists(), "the literal directory the incident created must not reappear"


def test_write_artifacts_leaves_nothing_behind_on_failure(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("disk full")
    monkeypatch.setattr(probe.torch, "save", boom)
    with pytest.raises(RuntimeError):
        probe.write_artifacts(fake_store(), tmp_path, resources=dict(gpu_type="none", gpus=0,
                                                                    wall_seconds=0.0, su=0.0))
    assert sorted(p.name for p in tmp_path.iterdir()) == []


def test_manifest_failure_removes_the_fresh_metric(tmp_path, monkeypatch):
    """If the manifest cannot be written, the metric it would describe must not survive on its own."""
    def boom(*a, **k):
        raise OSError("no space for output.json")
    monkeypatch.setattr(probe, "_write_json", boom)
    with pytest.raises(OSError):
        probe.write_artifacts(fake_store(), tmp_path, resources=dict(gpu_type="none", gpus=0,
                                                                    wall_seconds=0.0, su=0.0))
    assert sorted(p.name for p in tmp_path.iterdir()) == [], "a metric without its manifest must be removed"
    with pytest.raises(ValueError, match="missing"):
        probe.verify_artifacts(tmp_path)


def test_write_artifacts_round_trips_from_the_literal_path(tmp_path):
    """What the controller does after a pull: load metric.pt from the literal path, on CPU, and check the pair."""
    out = probe.write_artifacts(fake_store(), tmp_path, resources=dict(gpu_type="none", gpus=0,
                                                                     wall_seconds=0.0, su=0.0))
    store = torch.load(tmp_path / "metric.pt", map_location="cpu", weights_only=True)
    assert store["sigma_q"].device.type == "cpu" and store["sigma_q"].dtype == torch.float32
    assert out["verified"]["metric_pt_sha256"] == out["metric_pt_sha256"]
    assert out["verified"]["official_asset"] is False
    assert probe.verify_artifacts(tmp_path)["layers"] == 2


def test_verify_artifacts_fails_closed_on_a_stale_or_absent_pair(tmp_path, tmp_path_factory):
    """A manifest with no metric, a metric with no manifest, or a hash mismatch is an error, never a pass."""
    with pytest.raises(ValueError, match="missing or empty"):
        probe.verify_artifacts(tmp_path)  # neither file
    good = tmp_path_factory.mktemp("good")
    probe.write_artifacts(fake_store(), good, resources=dict(gpu_type="none", gpus=0, wall_seconds=0.0, su=0.0))
    (good / "metric.pt").unlink()
    with pytest.raises(ValueError, match="missing or empty"):
        probe.verify_artifacts(good)  # stale manifest, no metric
    stale = tmp_path_factory.mktemp("stale")
    probe.write_artifacts(fake_store(), stale, resources=dict(gpu_type="none", gpus=0, wall_seconds=0.0, su=0.0))
    (stale / "output.json").unlink()
    with pytest.raises(ValueError, match="no manifest"):
        probe.verify_artifacts(stale)  # metric without a manifest
    tampered = tmp_path_factory.mktemp("tampered")
    probe.write_artifacts(fake_store(), tampered, resources=dict(gpu_type="none", gpus=0, wall_seconds=0.0, su=0.0))
    store = torch.load(tampered / "metric.pt", map_location="cpu", weights_only=True)
    store["sigma_q"][0, 0, 0, 0] += 1.0  # same file, different numbers: the recorded sha no longer holds
    torch.save(store, tampered / "metric.pt")
    # keep the file hash consistent so only the per-tensor hash can catch this
    manifest = json.loads((tampered / "output.json").read_text())
    manifest["sha256"]["metric_pt"] = probe.file_sha256(tampered / "metric.pt")
    (tampered / "output.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="stale"):
        probe.verify_artifacts(tampered)


def test_the_runtime_version_object_is_what_broke_the_pull(tmp_path):
    """Documents the H200 failure: a raw torch.__version__ is refused by the validated loader."""
    raw = tmp_path / "raw.pt"
    torch.save({"libraries": {"torch": torch.__version__}}, raw)
    with pytest.raises(Exception, match="Weights only load failed"):
        torch.load(raw, map_location="cpu", weights_only=True)
    fixed = tmp_path / "fixed.pt"
    torch.save({"libraries": {"torch": probe.plain(torch.__version__)}}, fixed)
    loaded = torch.load(fixed, map_location="cpu", weights_only=True)
    assert type(loaded["libraries"]["torch"]) is str
    assert loaded["libraries"]["torch"] == str(torch.__version__)


def test_weights_only_reload_with_runtime_version_objects(tmp_path):
    """The artifact must not depend on the pull-side loader's allowlist: reload it with weights_only=True."""
    class Marker(str):
        pass

    class Opaque:
        def __repr__(self):
            return "Opaque()"

    prov = dict(model=probe.MODEL, model_revision=probe.MODEL_REVISION, dataset=probe.DATASET,
                dataset_revision=probe.DATASET_REVISION, config=probe.DATA_CONFIG, split=probe.DATA_SPLIT,
                data_file=probe.DATA_FILE, output_dir=str(tmp_path), m_v_semantics=probe.M_V_SEMANTICS,
                data_file_sha256="0" * 64, text_column=probe.TEXT_COLUMN, seed=0, segments=1, tokens=8,
                segment_sha256=["a" * 64], config_sha256="1" * 64,
                weight_files=[{"name": "model-00001-of-00004.safetensors", "bytes": 4_999_000_000}],
                weights_hashed=False,
                verification=dict(layers=36, tokens=64, max_abs_diff=0.0125, atol=probe.ATTN_ATOL),
                geometry=dict(layers=36, q_heads=32, kv_heads=8, head_dim=128, hidden=4096),
                accumulate=dict(dtype="float64", chunk_tokens=2048),
                libraries=dict(torch=torch.__version__, transformers=Marker("5.26.0"), note=Opaque()))
    store = probe.metric_store([torch.rand(2, 3, 3)] * 2, [torch.eye(3).repeat(2, 1, 1)] * 2, provenance=prov,
                               kv_heads=2, head_dim=3, q_heads=4, accumulate={})
    libs = store["provenance"]["libraries"]
    assert type(libs["torch"]) is str and type(libs["transformers"]) is str and type(libs["note"]) is str
    assert libs["torch"] == str(torch.__version__) and libs["transformers"] == "5.26.0"
    assert all(type(c["kv_head"]) is int and all(type(h) is int for h in c["query_heads"])
               for c in store["coords"])
    assert all(type(n) is int for n in store["shapes"]["sigma_q"])
    assert type(store["provenance"]["weight_files"][0]["bytes"]) is int

    probe.write_artifacts(store, tmp_path, resources=dict(gpu_type="none", gpus=0, wall_seconds=0.0, su=0.0))
    loaded = torch.load(tmp_path / "metric.pt", map_location="cpu", weights_only=True)  # the pull-side load
    assert type(loaded["provenance"]["libraries"]["torch"]) is str
    assert loaded["sigma_q"].device.type == "cpu" and loaded["sigma_q"].dtype == torch.float32
    manifest = json.loads((tmp_path / "output.json").read_text())
    assert manifest["output_dir"] == str(tmp_path)
    assert manifest["sha256"]["metric_pt"] == probe.file_sha256(tmp_path / "metric.pt")
    for key in ("sigma_q", "m_v", "trace_mv_sigma"):
        assert manifest["sha256"][key] == probe.tensor_sha256(loaded[key]), key
    assert probe.verify_artifacts(tmp_path)["metric_pt_sha256"] == manifest["sha256"]["metric_pt"]


def test_no_metadata_leaf_needs_a_pickled_class():
    """Every non-tensor value in the store is a plain Python scalar or container of them."""
    def walk(value, where):
        if torch.is_tensor(value):
            return
        if isinstance(value, dict):
            for k, v in value.items():
                walk(k, where + ".<key>")
                walk(v, f"{where}.{k}")
            return
        if isinstance(value, list):
            for i, v in enumerate(value):
                walk(v, f"{where}[{i}]")
            return
        assert value is None or type(value) in (bool, int, float, str), f"{where} is {type(value).__name__}"

    walk(fake_store(), "store")


def test_verify_only_cli_reloads_on_cpu(tmp_path, capsys):
    probe.write_artifacts(fake_store(), tmp_path, resources=dict(gpu_type="none", gpus=0, wall_seconds=0.0, su=0.0))
    assert probe.main(["--out", str(tmp_path), "--verify-only"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["layers"] == 2 and report["official_asset"] is False
    assert len(report["metric_pt_sha256"]) == 64


def test_manifest_records_the_literal_output_dir(tmp_path):
    out = probe.write_artifacts(fake_store(), tmp_path, resources=dict(gpu_type="none", gpus=0,
                                                                     wall_seconds=0.0, su=0.0))
    manifest = json.loads((tmp_path / "output.json").read_text())
    assert manifest["output_dir"] == str(tmp_path), "the path must be what the caller typed, not a normalised one"
    assert out["metric_pt"] == str(tmp_path / "metric.pt")


# ---------------------------------------------------------------- input gate


def test_check_source_accepts_the_pinned_inputs():
    probe.check_source(probe.MODEL, probe.MODEL_REVISION, probe.DATASET, probe.DATASET_REVISION,
                       probe.DATA_CONFIG, probe.DATA_SPLIT, probe.DATA_FILE, probe.TEXT_COLUMN)


@pytest.mark.parametrize("kwargs", [
    dict(model="unknown/model"),
    dict(model="Qwen/Qwen3-8B-instruct"),
    dict(model="meta-llama/Llama-3.1-8B"),
    dict(revision="0" * 40),  # a well-formed commit that is not the pinned one
    dict(revision="main"),
    dict(revision="b968826d9c46"),
    dict(dataset="simonjegou/ruler"),
    dict(dataset_revision="0" * 40),
    dict(split="validation"),
    dict(split="test"),
    dict(data_file="wikitext-103-raw-v1/validation-00000-of-00001.parquet"),
    dict(data_file="wikitext-103-raw-v1/test-00000-of-00001.parquet"),
    dict(column="answers"),
])
def test_check_source_refuses_anything_but_the_pinned_inputs(kwargs):
    call = dict(model=probe.MODEL, revision=probe.MODEL_REVISION, dataset=probe.DATASET,
                dataset_revision=probe.DATASET_REVISION, config=probe.DATA_CONFIG, split=probe.DATA_SPLIT,
                data_file=probe.DATA_FILE, column=probe.TEXT_COLUMN)
    call.update(kwargs)
    with pytest.raises(SystemExit):
        probe.check_source(call["model"], call["revision"], call["dataset"], call["dataset_revision"],
                           call["config"], call["split"], call["data_file"], call["column"])


def test_check_geometry_requires_the_pinned_shape():
    geo = dict(layers=36, q_heads=32, kv_heads=8, head_dim=128, hidden=4096)
    assert probe.check_geometry(geo) == geo
    for key, wrong in (("layers", 32), ("q_heads", 16), ("kv_heads", 4), ("head_dim", 64)):
        bad = dict(geo, **{key: wrong})
        with pytest.raises(SystemExit, match=key):
            probe.check_geometry(bad)


def test_main_dry_run_refuses_an_unknown_model(tmp_path, capsys):
    with pytest.raises(SystemExit, match="model must be"):
        probe.main(["--out", str(tmp_path / "run"), "--model", "unknown/model", "--dry-run"])
    with pytest.raises(SystemExit, match="pinned"):
        probe.main(["--out", str(tmp_path / "run"), "--revision", "0" * 40, "--dry-run"])
    assert capsys.readouterr().out == "" and not list(tmp_path.iterdir())


# ---------------------------------------------------------------- plan / cost bound


def test_dry_run_writes_nothing_and_prints_a_bounded_plan(tmp_path, capsys):
    rc = probe.main(["--out", str(tmp_path / "run"), "--dry-run"])
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["su_bound"] <= 1.0
    assert plan["allocation_su"] <= 1.0
    assert plan["gpus"] == 1
    assert plan["segments"] >= 1 and plan["tokens"] >= 1
    assert plan["model_revision"] == probe.MODEL_REVISION
    assert not list(tmp_path.iterdir())


def test_dry_run_refuses_an_unexpanded_out_path(tmp_path):
    """The path mistake must be caught by the plan, before a job is queued."""
    with pytest.raises(ValueError, match="unexpanded"):
        probe.main(["--out", "$XDG_CACHE_HOME/kimi-metric-r1c", "--dry-run"])
    with pytest.raises(ValueError, match="assets"):
        probe.main(["--out", str(tmp_path / "official" / "assets" / "run"), "--dry-run"])
    assert not list(tmp_path.iterdir())
    assert not Path("$XDG_CACHE_HOME").exists()


def test_plan_cost_grows_with_tokens():
    a = probe.plan(tokens=2048, segments=1)
    b = probe.plan(tokens=16384, segments=2)
    assert b["su_bound"] > a["su_bound"] > 0
    assert b["tokens_total"] == 2 * 16384


def test_plan_rejects_unbudgeted_requests():
    with pytest.raises(SystemExit):
        probe.plan(tokens=1 << 20, segments=8)  # over the 1 SU proposal bound: refuse instead of pricing it
