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
                                      "KVH_CTX_BUCKETS=16", "KVH_CTX_PASSES=3", "KVH_REUSE=0"])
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
    return mod.KVCompressor(model, None), ids, kv, dst, base, mod


@torch.no_grad()
def test_masks_and_isolation(sample):
    codec,ids,kv,_,_,mod=sample
    cue=mod._p29_cues(ids)
    n=ids.numel()
    visible=torch.ones((L,H,n),dtype=torch.bool)
    # Compare each masked forward with a physically shortened, independently replayed prefix.
    visible[:,:,11:73]=False
    joint=mod._p29_predict(codec.model,kv,cue,visible)
    scores=[]
    for i,chunk in enumerate(cue.split(12,1)):
        cache=DynamicCache()
        for li,(key,value) in enumerate(kv):
            cache.update(key[:,:,visible[li,0]],value[:,:,visible[li,0]],li)
        pos=torch.arange(n+12*i,n+12*i+12)[None]
        out=codec.model(input_ids=chunk,position_ids=pos,past_key_values=cache,use_cache=True)
        scores.append(out.logits[0,4:].float().log_softmax(-1))
    torch.testing.assert_close(joint,torch.cat(scores),atol=3e-6,rtol=2e-6)
    assert mod._p29_choose((.1,1),(.12,2))==.10
    assert mod._p29_choose((.1,1),(.28,3))==.155
    assert mod._p29_choose((.1,1),(.28,9))==.20
    assert not any(l.self_attn._forward_pre_hooks for l in codec.model.model.layers)


def test_cleanup_on_error(sample,monkeypatch):
    codec,ids,kv,_,_,_=sample
    def fail(*args,**kwargs):
        raise RuntimeError("forced")
    codec.seen={i:torch.randn(H,ids.numel()) for i in range(L)}
    original=codec.keep
    monkeypatch.setattr(codec.model.model.layers[-1].self_attn,"forward",fail)
    with pytest.raises(RuntimeError,match="forced"):
        codec.compress(kv,None,dict(input_ids=ids))
    assert codec.keep==original and not codec.seen
    assert not any(l.self_attn._forward_pre_hooks for l in codec.model.model.layers)


@torch.no_grad()
def test_standalone_decode(sample):
    codec,ids,kv,dst,base,_=sample
    codec.seen={i:torch.randn(H,ids.numel()) for i in range(L)}
    original=codec.keep
    wire=codec.compress(kv,None,dict(input_ids=ids))
    assert codec.keep==original and not codec.seen
    expected=base.KVCompressor(None,None).decompress(wire)
    torch.save(wire,dst/"wire.pt")
    code="""import compress,torch
obj=torch.load("wire.pt",weights_only=True)
torch.save(compress.KVCompressor(None,None).decompress(obj),"out.pt")"""
    subprocess.run([sys.executable,"-B","-c",code],cwd=dst,env=dict(os.environ,PYTHONPATH=""),check=True)
    actual=torch.load(dst/"out.pt",weights_only=True)
    for a,b in zip(expected,actual,strict=True):
        for x,y in zip(a,b,strict=True):assert torch.equal(x,y) and torch.isfinite(x).all()
