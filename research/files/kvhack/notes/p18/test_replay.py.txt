import os
import subprocess
import sys

import pytest
import torch
from transformers import DynamicCache, Qwen3Config, Qwen3ForCausalLM

from build import build
from test_pack_v10 import load
from test_v10_ctx5 import previous
from test_v10_pred import case, D, H, L


@pytest.fixture
def sample(tmp_path, case, previous):
    _, pack, _, _ = case
    base = pack("control", previous, ["KVH_PACK2=1", "KVH_SIDE=1", "KVH_PRED=ctx",
                                      "KVH_CTX_BUCKETS=16", "KVH_CTX_PASSES=3", "KVH_REUSE=1.35"])
    src, dst = tmp_path/"control", tmp_path/"short"
    build(src, dst)
    assert (src/"assets.pt").read_bytes() == (dst/"assets.pt").read_bytes()
    with pytest.raises(FileExistsError):
        build(src, dst)
    mod = load(dst/"compress.py", "short")
    torch.manual_seed(302)
    cfg = Qwen3Config(vocab_size=64, hidden_size=2*H*D, intermediate_size=96, num_hidden_layers=L,
                      num_attention_heads=2*H, num_key_value_heads=H, head_dim=D, attn_implementation="eager",
                      rope_parameters={"rope_type":"default", "rope_theta":1e6})
    model = Qwen3ForCausalLM(cfg).eval()
    ids = torch.randint(0, 64, (1,523))
    c = DynamicCache()
    with torch.no_grad():
        model.model(input_ids=ids, past_key_values=c, use_cache=True)
    kv = [(l.keys, l.values) for l in c.layers]
    return mod.KVCompressor(model, None), ids, kv, dst, base


@torch.no_grad()
def test_replay_matches_eager_weights_and_budget(sample):
    codec, ids, kv, _, _ = sample
    n = ids.shape[1]
    original = [(k.clone(), v.clone()) for k,v in kv]
    got = codec._recon_scores(kv, {"input_ids":ids})
    ref = torch.zeros_like(got)
    for i in range(8):
        s = round(4+i*(n-20)/7)
        cache = DynamicCache()
        for li, (k, v) in enumerate(kv):
            cache.update(k, v, li)
        out = codec.model.model(input_ids=ids[:,s:s+16], past_key_values=cache, use_cache=True,
                                output_attentions=True)
        for li, p in enumerate(out.attentions):
            ref[li] += p[0,...,:n].reshape(H, -1, n).sum(1)
    torch.testing.assert_close(got, ref, atol=2e-6, rtol=2e-5)
    assert all(torch.equal(a,b) for pair,orig in zip(kv,original) for a,b in zip(pair,orig))
    mask = codec._select(got, 4, n-4, 8)
    counts = mask.sum(-1)
    assert mask[:,:,-8:].all() and counts.max()-counts.min() <= 1
    assert int(mask.sum()) == round(mask.numel()*.2)


def test_failure_removes_hooks(sample, monkeypatch):
    codec, ids, kv, _, _ = sample
    layers = codec.model.model.layers
    baseline = [set(l.self_attn._forward_pre_hooks) for l in layers]
    def fail(*args, **kw):
        raise RuntimeError("forced")
    monkeypatch.setattr(layers[1].self_attn, "forward", fail)
    with pytest.raises(RuntimeError, match="forced"):
        codec._recon_scores(kv, {"input_ids":ids})
    assert baseline == [set(l.self_attn._forward_pre_hooks) for l in layers]


def test_cold_decode_and_unchanged_wire(sample):
    codec, ids, kv, dst, base = sample
    blob = codec.compress(kv, None, {"input_ids":ids})
    assert not codec.seen and "pack2" in blob
    assert not any(l.self_attn._forward_pre_hooks for l in codec.model.model.layers)
    expected = base.KVCompressor(None, None).decompress(blob)
    torch.save(blob, dst/"data.pt")
    code = """import compress, torch
decoder = compress.KVCompressor(None, None)
torch.save(decoder.decompress(torch.load("data.pt",weights_only=True)), "result.pt")"""
    subprocess.run([sys.executable, "-B", "-c", code], cwd=dst, check=True, env=dict(os.environ,PYTHONPATH=""))
    actual = torch.load(dst/"result.pt",weights_only=True)
    assert len(actual)==L
    for a,b in zip(actual, expected, strict=True):
        assert all(torch.equal(x,y) and torch.isfinite(x).all() for x,y in zip(a,b,strict=True))
