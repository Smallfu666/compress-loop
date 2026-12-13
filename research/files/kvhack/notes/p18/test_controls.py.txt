import torch

from controls import derive
from test_pack_v10 import load
from test_v10_ctx5 import previous
from test_v10_pred import case, H, L, D


def test_allocation_control_isolates_one_variable(tmp_path, case, previous):
    _, pack, _, _ = case
    base = pack("baseline", previous, ["KVH_PACK2=1", "KVH_SIDE=1", "KVH_PRED=ctx",
                                       "KVH_CTX_BUCKETS=16", "KVH_CTX_PASSES=3", "KVH_REUSE=0"])
    derive(tmp_path/"baseline", tmp_path)
    kv = load(tmp_path/"kvzap_equal"/"compress.py", "kvzap_equal")
    rep = load(tmp_path/"replay_equal"/"compress.py", "replay_equal")
    start, same, new = [mod.KVCompressor(None, None) for mod in (base, kv, rep)]
    assert start.score == same.score == "kvzap" and new.score == "short_replay"
    assert not any(c.reuse for c in (start, same, new))
    g = torch.Generator().manual_seed(323)
    n = 523
    for li in range(L):
        hidden = torch.randn(1, n, D, generator=g)
        for obj in (start, same, new):
            obj.observe_prefill(li, hidden, None, None, None)
        assert torch.equal(start.seen[li], same.seen[li]) and not new.seen
    scores = torch.randn(L,H,n,generator=g)
    scores[0,0] += 100
    a,b,c = [obj._select(scores, 4, n-4, 8) for obj in (start,same,new)]
    assert torch.equal(b,c) and not torch.equal(a,b)
    assert a.sum()==b.sum()==c.sum() and b[:,:,-8:].all()
