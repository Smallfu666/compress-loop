"""Standalone mask oracle for the encoder, on the contest stack. Does not need scoring assets."""
from pathlib import Path
import math

import torch
import torch.nn.functional as F
import transformers
from transformers import Qwen3Config, Qwen3ForCausalLM, DynamicCache


class _Codec:
    pass


source=Path(__file__).with_name("encoder.py.in").read_text()
exec(compile(source,"encoder.py.in","exec"))


@torch.no_grad()
def run():
    print(torch.__version__,transformers.__version__,torch.cuda.get_device_name(),flush=True)
    torch.manual_seed(302)
    cfg=Qwen3Config(vocab_size=192,hidden_size=128,intermediate_size=256,num_hidden_layers=2,
                    num_attention_heads=4,num_key_value_heads=2,head_dim=32,rope_theta=1e6,
                    attn_implementation="sdpa")
    model=Qwen3ForCausalLM(cfg).eval().cuda()
    ids=torch.randint(0,192,(1,523),device="cuda")
    cache=DynamicCache()
    model.model(input_ids=ids,past_key_values=cache,use_cache=True)
    kv=[(l.keys,l.values) for l in cache.layers]
    n=ids.numel()
    cue=_p29_cues(ids)
    visible=torch.ones((2,2,n),device="cuda",dtype=torch.bool)
    visible[:,:,11:73]=False
    joint=_p29_predict(model,kv,cue,visible)
    parts=[]
    for i,chunk in enumerate(cue.split(12,1)):
        short=DynamicCache()
        for li,(k,v) in enumerate(kv):
            short.update(k[:,:,visible[li,0]],v[:,:,visible[li,0]],li)
        pos=torch.arange(n+i*12,n+i*12+12,device="cuda")[None]
        r=model(input_ids=chunk,position_ids=pos,past_key_values=short,use_cache=True)
        parts.append(r.logits[0,4:].float().log_softmax(-1))
    ref=torch.cat(parts)
    print("max abs",float((joint-ref).abs().max()),flush=True)
    torch.testing.assert_close(joint,ref,rtol=1e-5,atol=1e-5)
    assert [_p29_choose((.1,1),v) for v in [(.12,2),(.28,3),(.28,9)]]==[.1,.155,.2]
    assert not any(l.self_attn._forward_pre_hooks for l in model.model.layers)
    def fail(*args,**kwargs):
        raise RuntimeError("forced")
    h=model.model.layers[1].self_attn.register_forward_pre_hook(fail)
    try:
        _p29_predict(model,kv,cue,visible)
        raise AssertionError("did not reach test hook")
    except RuntimeError as exc:
        assert str(exc)=="forced"
    finally:
        h.remove()
    assert not any(l.self_attn._forward_pre_hooks for l in model.model.layers)
    print("isolation, branch decisions, normal cleanup, exceptional cleanup PASS",flush=True)


if __name__=="__main__":
    run()
