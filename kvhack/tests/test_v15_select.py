"""CPU contract for solutions/v15_select.py: python -m pytest kvhack/tests/test_v15_select.py -q

The claims this file checks, in the order of the brief:

1. `KVH_SELECT=kvzap` is v10: the object, the torch.save bytes and the restored cache are identical, and a decoder
   built with another KVH_KEEP still decodes the same object (keep only steers compress).
2. The lookahead oracle runs on a tiny CPU Qwen, its generated tokens are the ones a manual greedy loop produces,
   its score is the credit of those queries, and every hook is gone afterwards.  The reconstruction mode replays
   only the context ids, and its score matches a dense recomputation of v6's union-softmax credit.
3. All three modes go through v10's `_select` with the same sink/tail/global budget, and the failures (look 0, a
   one-token context, no tokenizer, no context ids, an empty replay body) are loud rather than silent.
"""
import hashlib
import io
import json
import math
import os
import sys
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "solutions"))  # where v10 finds its codec

import solutions.v10 as v10  # noqa: E402
import solutions.v15_select as v15  # noqa: E402

assert v15.v10 is v10  # one module object, so patching v10's constants reaches the inherited methods

L, H, D = 2, 2, 16
SINK, TAIL, N = 2, 6, 40


@pytest.fixture(autouse=True)
def small(monkeypatch):
    for key in list(os.environ):
        if key.startswith("KVH_"):
            monkeypatch.delenv(key)
    monkeypatch.setattr(v10, "SINK", SINK)
    monkeypatch.setattr(v10, "TAIL", TAIL)


def assets(l=L, h=H, d=D, unit="head", seed=0):
    """The packed assets format: int8 basis, one scale per column, one fixed variance per coordinate."""
    g = torch.Generator().manual_seed(seed)
    if unit == "head":
        basis = torch.randn(l, 2, h, d, d, generator=g)
        var = torch.randn(l, 2, h, d, generator=g).pow(2) + 0.01
    else:
        basis = torch.randn(l, 2, h * d, h * d, generator=g)
        var = torch.randn(l, 2, h * d, generator=g).pow(2) + 0.01
    scale = basis.abs().amax(-2, keepdim=True).clamp_min(1e-30) / 127
    return dict(w=torch.zeros(l, h, 8), b=torch.zeros(l, h), q=(basis / scale).round().clamp(-127, 127).to(torch.int8),
                scale=scale.squeeze(-2), var=var.float(), unit=unit)


def build(tmp_path, monkeypatch, module, mode=None, keep=0.2, step=(0.5, 0.7), unit="head", model=None, tok=None,
          look=None, seed=0):
    path = tmp_path / f"assets_{module.__name__.rsplit('.', 1)[-1]}_{unit}_{seed}.pt"
    torch.save(assets(unit=unit, seed=seed), path)
    for key, value in (("KVH_ASSETS", str(path)), ("KVH_KEEP", str(keep)), ("KVH_STEP_K", str(step[0])),
                       ("KVH_STEP_V", str(step[1])), ("KVH_TAILSTEP", "0.5")):
        monkeypatch.setenv(key, value)
    if mode is None:
        monkeypatch.delenv("KVH_SELECT", raising=False)
    else:
        monkeypatch.setenv("KVH_SELECT", mode)
    if look is not None:
        monkeypatch.setenv("KVH_LOOK", str(look))
    return module.KVCompressor(model, tok)


def make_kv(n=N, seed=0, l=L, h=H, d=D):
    """The harness layout: K post-RoPE and V, [1, heads, tokens, dim], bf16."""
    g = torch.Generator().manual_seed(seed)
    cos, sin = v10.rope_cos_sin(n, d, "cpu")
    kv = []
    for _ in range(l):
        out = []
        for _ in (0, 1):
            x = torch.randn(n, h, d, generator=g) * (torch.rand(n, 1, 1, generator=g) + 0.3)
            out.append(x + torch.randn(h, d, generator=g)[None] * 2)
        kv.append((v10.rope(out[0], cos, sin).transpose(0, 1)[None].bfloat16(),
                   out[1].transpose(0, 1)[None].bfloat16()))
    return kv


def pattern_scores(n=N, first=20):
    S = torch.zeros(L, H, n)
    for l in range(L):
        for h in range(H):
            S[l, h, SINK:SINK + first] = 1.0
    return S


def same(a, b, path="obj"):
    """Recursive exact comparison: same keys in the same order, same dtype and shape, equal values."""
    if isinstance(a, dict):
        assert isinstance(b, dict) and list(a) == list(b), (path, list(a) if isinstance(a, dict) else a)
        for k in a:
            same(a[k], b[k], f"{path}[{k!r}]")
    elif isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b), (path, type(a), type(b), len(a), len(b))
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{path}[{i}]")
    elif isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape, \
            (path, a.dtype, a.shape, getattr(b, "dtype", None), getattr(b, "shape", None))
        assert torch.equal(a, b), f"{path}: {int((a != b).sum())} of {a.numel()} values differ"
    else:
        assert type(a) is type(b) and a == b, (path, a, b)


def archive(obj):
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


def budget(n, keep):
    """v10's rule: a global top fraction over (head, body token), never below one tail per head."""
    total = L * H * max(n - SINK, 0)
    ntail = min(TAIL, max(n - SINK, 0))
    return min(total, max(int(round(keep * total)), L * H * ntail))


@pytest.fixture(scope="module")
def tiny():
    """A tiny random Qwen3 on CPU: the real class and the real forwards, small enough to run in a test."""
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(11)
    cfg = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=L,
                      num_attention_heads=4, num_key_value_heads=H, head_dim=D, max_position_embeddings=512,
                      rope_parameters={"rope_theta": 1_000_000.0, "rope_type": "default"})
    return Qwen3ForCausalLM(cfg).eval().to(torch.bfloat16)


class Tok:
    """Just enough tokenizer for the replay prompt; the forward it feeds is the real one."""

    eos_token_id = 0

    def __init__(self, width=12):
        self.width = width

    def __call__(self, text, add_special_tokens=False):
        return types.SimpleNamespace(input_ids=[2 + (ord(c) % 30) for c in text][:self.width])

    def convert_tokens_to_ids(self, token):
        return {"<|im_start|>": 1, "<|im_end|>": 0}.get(token)


def context(n=N, first=1, seed=0):
    ids = torch.randint(0, 64, (1, n), generator=torch.Generator().manual_seed(seed))
    ids[0, 0] = first
    return ids


def hooks(model):
    return sum(len(getattr(m, name)) for m in model.modules()
               for name in ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks"))


def log_lines(path):
    with open(path) as f:
        return [line for line in f.read().splitlines() if line]


@pytest.mark.parametrize("unit", ["head", "layer"])
@pytest.mark.parametrize("keep", [0.05, 0.2, 1.0])
def test_kvzap_writes_v10_bytes(tmp_path, monkeypatch, unit, keep):
    old = build(tmp_path, monkeypatch, v10, unit=unit, keep=keep)
    new = build(tmp_path, monkeypatch, v15, unit=unit, keep=keep, mode="kvzap")
    kv = make_kv(seed=1)
    g = torch.Generator().manual_seed(2)
    scores = {l: torch.randn(H, N, generator=g) for l in range(L)}
    for comp in (old, new):
        comp.seen = {l: s.clone() for l, s in scores.items()}
    a, b = old.compress(kv, None, {}), new.compress(kv, None, {})
    same(a, b)
    assert hashlib.sha256(archive(a)).hexdigest() == hashlib.sha256(archive(b)).hexdigest()
    blob = archive(b)  # the bytes a second process would read
    same(old.decompress(torch.load(io.BytesIO(blob), weights_only=False)),
         new.decompress(torch.load(io.BytesIO(blob), weights_only=False)))


def test_default_mode_is_kvzap(tmp_path, monkeypatch):
    comp = build(tmp_path, monkeypatch, v15)  # no KVH_SELECT and no KVH_LOOK in the environment
    assert comp.mode == "kvzap" and comp.look == 64


def test_kvzap_matches_v10_on_the_v10_fixtures(tmp_path, monkeypatch):
    # test_v10.py's own fixtures: three layers, n=302, its fitted basis, its keep pattern.
    from test_v10 import assets_dict, basis_store, make_kv as fixture_kv, pattern_scores as fixture_scores
    store = basis_store()
    for unit in ("head", "layer"):
        path = tmp_path / f"fixture_{unit}.pt"
        torch.save(assets_dict(store, unit), path)
        for key, value in (("KVH_ASSETS", str(path)), ("KVH_KEEP", "0.3"), ("KVH_STEP_K", "0.01"),
                           ("KVH_STEP_V", "0.01"), ("KVH_TAILSTEP", "1.0")):
            monkeypatch.setenv(key, value)
        monkeypatch.setenv("KVH_SELECT", "kvzap")
        old, new = v10.KVCompressor(None, None), v15.KVCompressor(None, None)
        kv, scores = fixture_kv(seed=5), fixture_scores(first=82)
        for comp in (old, new):
            comp.seen = {l: scores[l].clone() for l in range(scores.shape[0])}
        a, b = old.compress(kv, None, {}), new.compress(kv, None, {})
        same(a, b)
        assert hashlib.sha256(archive(a)).hexdigest() == hashlib.sha256(archive(b)).hexdigest(), unit


def test_decompress_is_v10s_and_ignores_keep(tmp_path, monkeypatch):
    # The decoder never sees the selector, the mode or the keep fraction: it is v10's method, unchanged.
    assert v15.KVCompressor.decompress is v10.KVCompressor.decompress
    writer = build(tmp_path, monkeypatch, v15, keep=0.05, mode="kvzap")
    writer.seen = {l: pattern_scores()[l] for l in range(L)}
    obj = writer.compress(make_kv(seed=3), None, {})
    reader = build(tmp_path, monkeypatch, v15, keep=0.95, mode="kvzap")
    for x, y in zip(writer.decompress(obj), reader.decompress(obj)):
        for i in range(3):
            assert torch.equal(x[i], y[i])


def test_kvzap_needs_the_prefill_scores(tmp_path, monkeypatch):
    comp = build(tmp_path, monkeypatch, v15, mode="kvzap")
    with pytest.raises(RuntimeError, match="observe_prefill"):
        comp.compress(make_kv(), None, {})


@pytest.fixture(scope="module")
def tok():
    return Tok()


def test_oracle_runs_on_a_tiny_qwen(tmp_path, monkeypatch, tiny, tok):
    log = tmp_path / "sel.jsonl"
    monkeypatch.setenv("KVH_LOG", str(log))
    comp = build(tmp_path, monkeypatch, v15, mode="oracle", look=5, model=tiny, tok=tok)
    obj = comp.compress(make_kv(seed=3), None, {"input_ids": context()})
    assert hooks(tiny) == 0, "a hook survived compress()"
    assert comp._sel == {}, "per-item selector state survived compress()"
    out = comp.decompress(obj)
    assert len(out) == L and out[0][0].shape == (1, H, N, D) and out[0][2].shape == (1, H, N)
    mask = v10.unpack_mask(obj["mask"], L * H, N - SINK).view(L, H, N - SINK)
    assert int(mask.sum()) == budget(N, 0.2)
    assert mask[:, :, N - SINK - TAIL:].all()
    # decompress() returns v10's compacted mask: sinks first, then the kept rows packed behind them
    assert int(out[0][2].sum()) == SINK * H + int(mask[0].sum()) and out[0][2][0, :, :SINK].all()
    rec = json.loads(log_lines(log)[-1])
    assert rec["sel"]["mode"] == "oracle" and rec["sel"]["score_queries"] == 5
    assert rec["sel"]["score_s"] > 0 and rec["sel"]["rows"] == int(mask.sum())
    assert rec["sel"]["slots"] == L * H * (N - SINK) and rec["sel"]["intermediate"] > 0
    assert rec["sel"]["agnostic"] == "1" and rec["sel"]["replay_prefix"] == 0
    assert 0 <= rec["sel"]["score_zero_frac"] < 1
    assert "not a GPU peak" in rec["sel"]["mem_scope"]
    assert rec["sel"]["ctx"] == 0, "the diagnostic cache copied the context instead of viewing it"
    assert sorted(p.name for p in tmp_path.glob("*.tmp")) == []


def test_oracle_generates_what_a_manual_loop_generates(tmp_path, monkeypatch, tiny, tok):
    comp = build(tmp_path, monkeypatch, v15, mode="oracle", look=4, model=tiny, tok=tok)
    kv, ids = make_kv(seed=4), context()
    fed = []
    hook = tiny.model.embed_tokens.register_forward_pre_hook(lambda m, a: fed.append(a[0].reshape(-1).clone()))
    try:
        comp._info = {"input_ids": ids}
        comp._lookahead_scores(kv)
    finally:
        hook.remove()
        comp._info = None
    assert fed[0].tolist() == [int(ids[0, -1])]
    from transformers import DynamicCache
    cache = DynamicCache()  # the public update path, no v15 code: an independent greedy loop
    for i, (k, v) in enumerate(kv):
        cache.update(k[:, :, :N - 1], v[:, :, :N - 1], i)
    step_ids, want = ids[:, N - 1:N], []
    stop = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    with torch.no_grad():
        for step in range(4):
            out = tiny(input_ids=step_ids, position_ids=torch.tensor([[N - 1 + step]]), past_key_values=cache,
                       use_cache=True)
            t = int(out.logits[0, -1].argmax())
            if t in stop:  # the same stop rule the compressor uses
                break
            want.append(t)
            step_ids = torch.tensor([[t]])
    assert [int(x) for x in fed[1:]] == want[:len(fed) - 1]
    assert len(fed) == min(4, len(want) + 1)  # one forward per lookahead token, and one for the token that stopped it
    assert comp._sel["score_queries"] == len(fed)  # one captured query per forward, the first is a context token


def test_oracle_score_is_the_credit_of_its_queries(tmp_path, monkeypatch, tiny, tok):
    comp = build(tmp_path, monkeypatch, v15, mode="oracle", look=3, model=tiny, tok=tok)
    kv, ids = make_kv(seed=5), context()
    got = [[] for _ in kv]

    def grab(mod, args, kwargs):
        # an independent post-RoPE query: rotate_half by hand, no v15/v10 helper
        hidden, (cos, sin) = kwargs["hidden_states"], kwargs["position_embeddings"]
        d = mod.head_dim
        q = mod.q_norm(mod.q_proj(hidden).view(1, hidden.shape[1], -1, d)).transpose(1, 2)
        rot = torch.cat([-q[..., d // 2:], q[..., :d // 2]], -1)
        q = q * cos[:, None] + rot * sin[:, None]
        got[mod.layer_idx].append(q[0, :, -1].float())

    hs = [layer.self_attn.register_forward_pre_hook(grab, with_kwargs=True) for layer in tiny.model.layers]
    try:
        comp._info = {"input_ids": ids}
        S = comp._lookahead_scores(kv)
    finally:
        for h in hs:
            h.remove()
        comp._info = None
    for l in range(L):
        q = torch.stack(got[l], 1)  # [q_heads, steps, d]
        kc = kv[l][0][0].float()
        p = (torch.einsum("hgtd,hnd->hgtn", q.view(H, q.shape[0] // H, q.shape[1], D), kc) / math.sqrt(D)).softmax(-1)
        assert torch.allclose(S[l], p.mean((1, 2)), atol=1e-5)
    assert torch.isfinite(S).all() and float(S.std()) > 0


def test_replay_prompt_is_the_v6_literal():
    # v6_reconstruction.py:63-65, byte for byte.  Built from parts so that a copy through a tool that strips
    # HTML-like tags, or a stray space, cannot pass unnoticed.
    suffix = ("<|im_end|>\n<|im_start|>assistant\n" + "<" + "think" + ">" + "\n\n"
              + "<" + "/think" + ">" + "\n\n")
    assert v15.REPEAT == "\n\nRepeat the previous context exactly."
    assert v15.SUFFIX == suffix
    assert (len(v15.REPEAT), len(v15.SUFFIX)) == (38, 52)  # the wrong prompt this test caught was two chars longer


def test_recon_replays_only_the_context(tmp_path, monkeypatch, tiny, tok):
    comp = build(tmp_path, monkeypatch, v15, mode="recon", model=tiny, tok=tok)
    kv, ids = make_kv(seed=6), context(first=1)  # ids[0, 0] is <|im_start|>, so the chat prefix is 3 tokens
    assert int(ids[0, 0]) == 1
    fed = []
    hook = tiny.model.embed_tokens.register_forward_pre_hook(lambda m, a: fed.append(a[0].clone()))
    try:
        obj = comp.compress(kv, None, {"input_ids": ids})
    finally:
        hook.remove()
    want = torch.cat([torch.tensor([tok(v15.REPEAT + v15.SUFFIX, add_special_tokens=False).input_ids]),
                      ids[:, 3:]], 1)
    assert len(fed) == 1 and torch.equal(fed[0], want), "the replay fed something other than the context"
    assert hooks(tiny) == 0
    assert int(v10.unpack_mask(obj["mask"], L * H, N - SINK).sum()) == budget(N, 0.2)


def test_recon_score_matches_a_dense_recomputation(tmp_path, monkeypatch, tiny, tok):
    comp = build(tmp_path, monkeypatch, v15, mode="recon", model=tiny, tok=tok)
    kv, ids = make_kv(seed=7), context(first=1)
    cap = {}

    def grab(mod, args, kwargs):
        hidden, (cos, sin) = kwargs["hidden_states"], kwargs["position_embeddings"]
        d = mod.head_dim

        def proj(name, norm):
            x = getattr(mod, name)(hidden).view(1, hidden.shape[1], -1, d)
            x = getattr(mod, norm)(x).transpose(1, 2)
            rot = torch.cat([-x[..., d // 2:], x[..., :d // 2]], -1)
            return (x * cos[:, None] + rot * sin[:, None])[0]

        cap[mod.layer_idx] = (proj("q_proj", "q_norm").float(), proj("k_proj", "k_norm").float())

    hs = [layer.self_attn.register_forward_pre_hook(grab, with_kwargs=True) for layer in tiny.model.layers]
    try:
        comp._info = {"input_ids": ids}
        S = comp._recon_scores(kv)
    finally:
        for h in hs:
            h.remove()
        comp._info = None
    q, k = cap[0]  # [q_heads, m, d] of the replay pass
    kc, g = kv[0][0][0].float(), q.shape[0] // H
    n, m = kc.shape[1], q.shape[1]
    ref = torch.zeros(H, n)
    for j in range(q.shape[0]):
        # v6's credit by hand: softmax over the union of cache keys and causal chunk keys, then the max over the
        # queries of the group and over the group's query heads
        lg = q[j] @ torch.cat([kc[j // g], k[j // g]], 0).T / math.sqrt(D)
        idx = torch.arange(n, n + m)
        lg = lg.masked_fill(torch.arange(n + m)[None, :] > idx[:, None], float("-inf"))
        ref[j // g] = torch.maximum(ref[j // g], lg.softmax(-1)[:, :n].amax(0))
    assert torch.allclose(S[0], ref, atol=1e-4), (float((S[0] - ref).abs().max()),)
    assert torch.isfinite(S).all() and float(S.std()) > 0


def test_all_three_modes_use_the_same_budget(tmp_path, monkeypatch, tiny, tok):
    kv, ids = make_kv(seed=8), context()
    masks = {}
    for mode in v15.MODES:
        model, tok_ = (None, None) if mode == "kvzap" else (tiny, tok)
        comp = build(tmp_path, monkeypatch, v15, mode=mode, model=model, tok=tok_)
        if mode == "kvzap":
            comp.seen = {l: pattern_scores()[l] for l in range(L)}
        obj = comp.compress(kv, None, {"input_ids": ids})
        masks[mode] = v10.unpack_mask(obj["mask"], L * H, N - SINK).view(L, H, N - SINK)
        assert int(masks[mode].sum()) == budget(N, 0.2), mode
        assert masks[mode][:, :, N - SINK - TAIL:].all(), mode  # the tail is forced in every mode
    assert not torch.equal(masks["kvzap"], masks["oracle"])  # the score really drives the selection


class Guarded(dict):
    """A context dict that refuses every key but input_ids, so a read of the question or the answer fails."""

    def __getitem__(self, key):
        assert key == "input_ids", f"v15 read info[{key!r}]"
        return super().__getitem__(key)

    def get(self, key, default=None):
        assert key == "input_ids", f"v15 read info.get({key!r})"
        return super().get(key, default)

    def __iter__(self):
        raise AssertionError("v15 iterated over info")

    def keys(self):
        raise AssertionError("v15 listed info keys")


def test_only_the_context_ids_are_read(tmp_path, monkeypatch, tiny, tok):
    ids = context()
    info = Guarded(input_ids=ids, question=torch.zeros(5), answer=["42"], item={"id": "trap"})
    for mode in ("oracle", "recon"):
        comp = build(tmp_path, monkeypatch, v15, mode=mode, look=2, model=tiny, tok=tok)
        out = comp.decompress(comp.compress(make_kv(seed=9), None, info))
        assert len(out) == L


def test_decompress_needs_no_model(tmp_path, monkeypatch, tiny, tok):
    comp = build(tmp_path, monkeypatch, v15, mode="oracle", look=2, model=tiny, tok=tok)
    obj = comp.compress(make_kv(seed=10), None, {"input_ids": context()})

    class Bomb:
        def __getattr__(self, name):
            raise AssertionError(f"decompress touched the model: {name}")

    comp.model, comp.tok = Bomb(), Bomb()
    assert len(comp.decompress(obj)) == L


def test_oracle_without_lookahead_fails(tmp_path, monkeypatch, tiny, tok):
    with pytest.raises(ValueError, match="KVH_LOOK"):
        build(tmp_path, monkeypatch, v15, mode="oracle", look=0, model=tiny, tok=tok)


def test_oracle_on_a_one_token_context_fails(tmp_path, monkeypatch, tiny, tok):
    monkeypatch.setattr(v10, "SINK", 0)  # with SINK=4 a one-token context has no body and is short-circuited
    comp = build(tmp_path, monkeypatch, v15, mode="oracle", look=2, model=tiny, tok=tok)
    with pytest.raises(ValueError, match="before the last one"):
        comp.compress(make_kv(n=1), None, {"input_ids": context(n=1)})


def test_recon_needs_a_tokenizer(tmp_path, monkeypatch, tiny):
    comp = build(tmp_path, monkeypatch, v15, mode="recon", model=tiny, tok=None)
    with pytest.raises(ValueError, match="tokenizer"):
        comp.compress(make_kv(), None, {"input_ids": context()})


def test_recon_needs_a_body_to_replay(tmp_path, monkeypatch, tiny, tok):
    comp = build(tmp_path, monkeypatch, v15, mode="recon", model=tiny, tok=tok)
    with pytest.raises(ValueError, match="nothing to replay"):
        comp.compress(make_kv(n=3), None, {"input_ids": context(n=3, first=1)})


def test_context_ids_are_required(tmp_path, monkeypatch, tiny, tok):
    for mode in ("oracle", "recon"):
        comp = build(tmp_path, monkeypatch, v15, mode=mode, look=2, model=tiny, tok=tok)
        with pytest.raises(ValueError, match="input_ids"):
            comp.compress(make_kv(), None, {})


def test_short_cache_does_not_run_a_forward(tmp_path, monkeypatch, tiny, tok):
    comp = build(tmp_path, monkeypatch, v15, mode="oracle", look=3, model=tiny, tok=tok)
    calls = []

    def stop(m, a):
        calls.append(1)
        raise AssertionError("a forward ran although there was no body slot to score")

    hook = tiny.model.embed_tokens.register_forward_pre_hook(stop)
    try:
        obj = comp.compress(make_kv(n=SINK), None, {})  # no ids either: nothing to score
    finally:
        hook.remove()
    assert calls == [] and obj["mask"].shape[-1] == 0
    assert comp.decompress(obj)[0][2].all()  # sinks only


def test_credit_folds_gqa_and_respects_causality():
    g = torch.Generator().manual_seed(9)
    q, k = torch.randn(4, 3, D, generator=g), torch.randn(2, 6, D, generator=g)
    assert v15.credit(q, k).shape == (2, 6)

    def by_hand(causal, agg):
        ref = []
        for h in range(2):
            ps = []
            for j in (2 * h, 2 * h + 1):  # the two query heads of this kv head
                lg = q[j].float() @ k[h].float().T / math.sqrt(D)
                if causal:
                    lg = lg.masked_fill(torch.arange(6)[None, :] > torch.arange(lg.shape[0])[:, None],
                                        float("-inf"))
                ps.append(lg.softmax(-1))
            ref.append(torch.stack(ps).mean(0).mean(0) if agg == "mean" else torch.stack(ps).amax(0).amax(0))
        return torch.stack(ref)

    for agg in ("mean", "max"):
        assert torch.allclose(v15.credit(q, k, agg=agg), by_hand(False, agg), atol=1e-6), agg
        assert torch.allclose(v15.credit(q, k, causal=True, agg=agg), by_hand(True, agg), atol=1e-6), agg
    one = v15.credit(q[:, :1], k, causal=True)  # a single query at index 0 sees key 0 only
    assert torch.allclose(one[:, 0], torch.ones(2)) and float(one[:, 1:].abs().max()) == 0.0


def test_row_lse_causal_masks_the_future():
    g = torch.Generator().manual_seed(10)
    q, k = torch.randn(1, 2, 4, D, generator=g), torch.randn(1, 2, 6, D, generator=g)
    scale = 1.0 / math.sqrt(D)
    lg = q[0, 0].float() @ k[0, 0].float().T * scale
    want = torch.stack([torch.logsumexp(lg[i, :i + 1], 0) for i in range(4)])
    assert torch.allclose(v15.row_lse(q, k, True, scale)[0, 0], want, atol=1e-6)
    full = v15.row_lse(q, k, False, scale)[0, 0]
    assert torch.allclose(full, torch.logsumexp(lg, -1), atol=1e-6)
    assert bool((full > want).all())


def test_select_budget_is_global_and_forces_the_tail(tmp_path, monkeypatch):
    comp = build(tmp_path, monkeypatch, v15, mode="kvzap")
    S = torch.zeros(L, H, N)
    S[:, :, :SINK] = 1e9  # the sink is outside the body mask
    S[0, :, SINK:SINK + 30] = 1.0  # one layer, every head, competes for the whole model's budget
    mask = comp._select(S, SINK, N - SINK, TAIL)
    assert mask.shape == (L, H, N - SINK) and mask.dtype == torch.bool
    assert int(mask.sum()) == budget(N, 0.2)
    assert mask[:, :, N - SINK - TAIL:].all()
    assert mask[0].sum() > mask[1].sum()  # a per-head budget would split the count evenly
    assert mask[1, :, :N - SINK - TAIL].sum() == 0


def test_log_keeps_v10_keys_and_adds_sel(tmp_path, monkeypatch):
    log = tmp_path / "parts.jsonl"
    quiet = build(tmp_path, monkeypatch, v15, mode="kvzap")
    quiet.seen = {l: pattern_scores()[l] for l in range(L)}
    monkeypatch.setenv("KVH_LOG", str(log))
    comp = build(tmp_path, monkeypatch, v15, mode="kvzap")
    comp.seen = {l: pattern_scores()[l] for l in range(L)}
    kv = make_kv(seed=11)
    a, b = quiet.compress(kv, None, {}), comp.compress(kv, None, {})
    same(a, b)  # logging must not change the artifact
    lines = log_lines(log)
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert {"n", "kept", "rans", "mask", "ms", "sink", "rn", "other", "rel_k", "rel_v"} <= set(rec)
    assert rec["sel"]["mode"] == "kvzap" and rec["sel"]["score_queries"] == 0 and rec["sel"]["score_s"] == 0.0
    assert rec["sel"]["rows"] == int(v10.unpack_mask(b["mask"], L * H, N - SINK).sum())
    assert rec["sel"]["slots"] == L * H * (N - SINK)
    assert rec["sel"]["intermediate"] == 0 and rec["sel"]["ctx"] == 0
    assert rec["sel"]["score_zero_frac"] is None and rec["sel"]["replay_prefix"] is None  # kvzap path untouched
    assert rec["sel"]["agnostic"] == "1"
    assert sorted(p.name for p in tmp_path.glob("*.tmp")) == []


def test_legacy_context_is_refused(tmp_path, monkeypatch, tiny, tok):
    # With KVH_AGNOSTIC=0 the prefilled context also holds the question, so replaying or continuing it would feed the
    # question back through the model.  recon and oracle must refuse; kvzap must not notice.
    log = tmp_path / "legacy.jsonl"
    monkeypatch.setenv("KVH_LOG", str(log))
    monkeypatch.setenv("KVH_AGNOSTIC", "0")
    for mode in ("recon", "oracle"):
        with pytest.raises(ValueError, match="KVH_AGNOSTIC"):
            build(tmp_path, monkeypatch, v15, mode=mode, look=2, model=tiny, tok=tok)
    comp = build(tmp_path, monkeypatch, v15, mode="kvzap")
    comp.seen = {l: pattern_scores()[l] for l in range(L)}
    a = archive(comp.compress(make_kv(seed=13), None, {}))
    monkeypatch.setenv("KVH_AGNOSTIC", "1")
    comp = build(tmp_path, monkeypatch, v15, mode="kvzap")
    comp.seen = {l: pattern_scores()[l] for l in range(L)}
    b = archive(comp.compress(make_kv(seed=13), None, {}))
    assert hashlib.sha256(a).hexdigest() == hashlib.sha256(b).hexdigest()
    assert [json.loads(line)["sel"]["agnostic"] for line in log_lines(log)] == ["0", "1"]


def test_intermediate_estimate_matches_the_shapes(tmp_path, monkeypatch, tiny, tok):
    # The estimate is recomputed here from the shapes each mode actually ran with, so a field that counts only a few
    # small tensors (as the old sel.mem did) cannot pass: the PROB_CAP block and the GQA-expanded keys dominate.
    log = tmp_path / "sel.jsonl"
    monkeypatch.setenv("KVH_LOG", str(log))
    qh, g, d, elem = 4, 2, D, 2
    seen = {}
    for mode, n in (("recon", 40), ("recon", 80), ("oracle", 40)):
        comp = build(tmp_path, monkeypatch, v15, mode=mode, look=4, model=tiny, tok=tok)
        comp.compress(make_kv(n=n), None, {"input_ids": context(n=n)})
        sel = json.loads(log_lines(log)[-1])["sel"]
        assert sel["mem_scope"].startswith("intermediates estimate only")
        if mode == "recon":
            m = 12 + n - 3  # the stub instruction plus the context after its 3-token chat prefix
            rows = min(v15.QSUB, v15.PROB_CAP // (qh * n))
            want = (qh * m * d * elem + H * m * d * elem + qh * m * d * 4 + qh * n * d * elem
                    + qh * m * d * elem + qh * n * d * 4 + 3 * qh * m * 4 + qh * rows * n * 4
                    + H * g * rows * 4 + 2 * H * g * n * 4)
            small = (qh * m * d + H * m * d + qh * m) * 4  # the three tensors the old sel.mem counted
            assert sel["intermediate"] > 20 * small
        else:
            steps = sel["score_queries"]
            want = L * qh * steps * d * 4 + qh * steps * d * 4 + H * n * d * 4 + 2 * H * g * steps * n * 4 + H * n * 4
            small = steps * qh * d * 4
            assert sel["intermediate"] > 10 * small
        assert sel["intermediate"] == want, (mode, n, sel["intermediate"], want)
        seen[(mode, n)] = sel["intermediate"]
    assert seen[("recon", 80)] > 1.8 * seen[("recon", 40)]  # it grows with the context, not just the query count


def test_ctx_counts_a_copy_when_views_are_unavailable(tmp_path, monkeypatch, tiny, tok):
    # sel.ctx means the bytes the diagnostic cache had to copy: 0 for the view path, the context KV size for the
    # public update() fallback.
    comp = build(tmp_path, monkeypatch, v15, mode="oracle", look=2, model=tiny, tok=tok)
    kv = make_kv(seed=12)
    comp._cache(kv, N)
    assert comp._sel["ctx"] == 0
    cfg = tiny.config
    old, cfg.num_hidden_layers = cfg.num_hidden_layers, 0  # a cache with no layers cannot take the view path
    try:
        cache = comp._cache(kv, N)
    finally:
        cfg.num_hidden_layers = old
    want = sum(k[:, :, :N].numel() * k.element_size() + v[:, :, :N].numel() * v.element_size() for k, v in kv)
    assert comp._sel["ctx"] == want > 0
    assert cache.get_seq_length() == N


def test_zero_share_is_logged_and_all_zero_is_refused(tmp_path, monkeypatch, tiny, tok):
    log = tmp_path / "zero.jsonl"
    monkeypatch.setenv("KVH_LOG", str(log))
    comp = build(tmp_path, monkeypatch, v15, mode="oracle", look=2, model=tiny, tok=tok)
    S = torch.zeros(L, H, N)
    S[:, :, : N // 2] = 1.0  # half the slots score, half stay at exactly 0
    monkeypatch.setattr(comp, "_lookahead_scores", lambda kv: S.clone())
    obj = comp.compress(make_kv(), None, {"input_ids": context()})
    assert json.loads(log_lines(log)[-1])["sel"]["score_zero_frac"] == 0.5
    assert int(v10.unpack_mask(obj["mask"], L * H, N - SINK).sum()) == budget(N, 0.2)
    # all zero is refused instead of selecting from a tie
    monkeypatch.setattr(comp, "_lookahead_scores", lambda kv: torch.zeros(L, H, N))
    with pytest.raises(ValueError, match="every slot as exactly zero"):
        comp.compress(make_kv(), None, {"input_ids": context()})


def test_recon_log_names_the_prefix_and_the_zero_share(tmp_path, monkeypatch, tiny, tok):
    log = tmp_path / "recon.jsonl"
    monkeypatch.setenv("KVH_LOG", str(log))
    comp = build(tmp_path, monkeypatch, v15, mode="recon", model=tiny, tok=tok)
    comp.compress(make_kv(seed=14), None, {"input_ids": context(first=1)})
    sel = json.loads(log_lines(log)[-1])["sel"]
    assert sel["replay_prefix"] == 3 and sel["score_queries"] == 0
    assert 0 <= sel["score_zero_frac"] < 1 and sel["intermediate"] > 0
    assert sel["agnostic"] == "1"
