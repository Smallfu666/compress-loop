import io
from types import SimpleNamespace

import pytest
import torch
from transformers import DynamicCache, Qwen3Config, Qwen3ForCausalLM

from test_pack_v10 import D, H, L, fake_store, load, pack, v10
from test_v10_golden import ref


N, GROUPS, WIDTH = 37, 2, 32
KEEP, TAIL, CHUNK = 0.15, 2, 12
REPEAT_IDS = [60, 61]


class Tokenizer:
    def convert_tokens_to_ids(self, text):
        assert text == "<|im_start|>"
        return 62

    def __call__(self, text, *, add_special_tokens):
        assert "Repeat the previous context exactly." in text and not add_special_tokens
        return SimpleNamespace(input_ids=REPEAT_IDS)


@pytest.fixture
def prefill():
    config = Qwen3Config(vocab_size=64, hidden_size=WIDTH, intermediate_size=64, head_dim=D,
                         num_hidden_layers=L, num_attention_heads=H * GROUPS, num_key_value_heads=H,
                         rope_parameters={"rope_type": "default", "rope_theta": 1e6},
                         attn_implementation="eager")
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(21)
        model = Qwen3ForCausalLM(config).eval()
        for layer in model.model.layers:
            layer.input_layernorm.weight.copy_(torch.linspace(0.1, 2.3, WIDTH))
        model.model.layers[-1].self_attn.v_proj.weight[:D].zero_()
        ids = torch.randint(1, 60, (1, N))
        ids[0, :3] = torch.tensor([62, 2, 3])
        cache = DynamicCache()
        model.model(input_ids=ids, past_key_values=cache, use_cache=True)
    return model, ids, [(layer.keys, layer.values) for layer in cache.layers]


def packed(tmp_path, score=None):
    klt, scorer, out = tmp_path / "klt.pt", tmp_path / "kvzap.pt", tmp_path / "packed"
    torch.save(fake_store(), klt)
    w = torch.randn(L, H, WIDTH, generator=torch.Generator().manual_seed(3))
    torch.save(dict(w=w, b=torch.zeros(L, H)), scorer)
    args = ["--klt", str(klt), "--kvzap", str(scorer), "--unit", "head", "--fit", "all", "--out-dir", str(out),
            f"KVH_KEEP={KEEP}", f"KVH_TAIL={TAIL}", "KVH_STEP_K=1.6", "KVH_STEP_V=1.5"]
    pack.main(args if score is None else [*args, f"KVH_SCORE={score}"])
    return load(out / "compress.py", "packed_c21"), out / "assets.pt"


def test_default_kvzap_archive_bytes(tmp_path, monkeypatch, prefill):
    model, ids, kv = prefill
    mod, assets = packed(tmp_path)
    monkeypatch.setenv("KVH_ASSETS", str(assets))
    for key, val in (("KVH_KEEP", KEEP), ("KVH_STEP_K", 1.6), ("KVH_STEP_V", 1.5)):
        monkeypatch.setenv(key, str(val))
    monkeypatch.delenv("KVH_SCORE", raising=False)
    for module in (ref, v10):
        monkeypatch.setattr(module, "TAIL", TAIL)
    old, source, baked = [module.KVCompressor(model, Tokenizer()) for module in (ref, v10, mod)]
    monkeypatch.setenv("KVH_SCORE", "kvzap")
    explicit = v10.KVCompressor(model, Tokenizer())
    archives = []
    for enc in (old, source, baked, explicit):
        hidden = model.model.embed_tokens(ids).detach()
        for li in range(L):
            enc.observe_prefill(li, hidden.roll(li, -1), None, None, None)
        buf = io.BytesIO()
        torch.save(enc.compress(kv, None, {}), buf)
        archives.append(buf.getvalue())
    assert all(data == archives[0] for data in archives[1:])


@torch.no_grad()
def dense_scores(model, ids, kv, weighted):
    # Run each whole sequence through eager attention. Its softmax includes the prefix and the causal replay.
    layers = model.model.layers
    hidden_norm = {}

    def grab(attn, args, kwargs):
        hidden_norm[attn.layer_idx] = kwargs["hidden_states"][0].norm(dim=-1)

    hooks = [layer.self_attn.register_forward_pre_hook(grab, with_kwargs=True) for layer in layers]
    scores = torch.zeros(L, H, N)
    try:
        for start in range(3, N, CHUNK):
            seq = torch.cat((ids, ids.new_tensor([REPEAT_IDS]), ids[:, start:start + CHUNK]), dim=1)
            run = model.model(input_ids=seq, use_cache=False, output_attentions=True)
            for li, attention in enumerate(run.attentions):
                for qhead in range(H * GROUPS):
                    head = qhead // GROUPS
                    prob = attention[0, qhead, N:, :N]
                    if weighted:
                        w = layers[li].self_attn.o_proj.weight[:, qhead * D:(qhead + 1) * D]
                        norm = (kv[li][1][0, head] @ w.T).norm(dim=-1)
                        prob = prob * norm / hidden_norm[li][N:, None]
                    scores[li, head] = torch.maximum(scores[li, head], prob.amax(0))
    finally:
        for hook in hooks:
            hook.remove()
    return scores.clamp_min(torch.finfo(torch.float32).tiny).log()


@pytest.mark.parametrize("score", ["kvzip", "kvzip+"])
def test_replay_matches_dense_and_packed_archive(tmp_path, monkeypatch, prefill, score):
    model, ids, kv = prefill
    mod, assets = packed(tmp_path, score)
    for module in (v10, mod):
        monkeypatch.setattr(module, "REPLAY_CHUNK", CHUNK)
        monkeypatch.setattr(module, "REPLAY_QSUB", 5)
    monkeypatch.setenv("KVH_ASSETS", str(assets))
    monkeypatch.setenv("KVH_SCORE", score)
    expected = dense_scores(model, ids, kv, score == "kvzip+")
    source = v10.KVCompressor(model, Tokenizer())
    got = source._recon_scores(kv, {"input_ids": ids})
    assert got.shape == (L, H, N) and got.isfinite().all()
    torch.testing.assert_close(got, expected, atol=3e-6, rtol=2e-6)

    monkeypatch.setenv("KVH_SCORE", "kvzap")
    monkeypatch.chdir(assets.parent)
    enc = mod.KVCompressor(model, Tokenizer())
    obj = enc.compress(kv, None, {"input_ids": ids})
    assert all(not layer.self_attn._forward_pre_hooks for layer in model.model.layers)
    nsink = obj["nsink"]
    mask = mod.unpack_mask(obj["mask"], L * H, N - nsink).view(L, H, -1)
    assert torch.equal(mask, enc._select(expected, nsink, N - nsink, TAIL))
    assert mask.sum().item() == round(KEEP * L * H * (N - nsink))
    assert mask[:, :, -TAIL:].all()
    restored = mod.KVCompressor(None, None).decompress(obj)
    assert sum(int(valid.sum()) for _, _, valid in restored) == int(mask.sum()) + L * H * nsink
    assert all(k.isfinite().all() and v.isfinite().all() for k, v, _ in restored)


def test_union_rank_keeps_the_top_of_either():
    g = torch.Generator().manual_seed(3)
    a, b = torch.randn(3, 4, 50, generator=g), torch.randn(3, 4, 50, generator=g)
    pa, pb = v10._pct(a), v10._pct(b)
    assert torch.equal(pa.flatten().sort().values, torch.arange(600) / 600)
    u = torch.maximum(pa, pb).flatten()
    m = 100
    keep = torch.zeros(600, dtype=torch.bool)
    keep[u.argsort(descending=True)[:m]] = True
    t = u.sort(descending=True).values[m - 1]
    assert torch.equal(keep, (pa.flatten() >= t) | (pb.flatten() >= t))
