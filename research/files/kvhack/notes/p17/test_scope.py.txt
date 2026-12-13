import io
import torch
import scope


def test_full_scope_independent_of_mask_excludes_sinks():
    torch.manual_seed(7)
    k, v = torch.randn(2,2,200,16)
    v[:, :4] = 900.
    v[:, 5:15] = -30.
    original = (k.clone(),v.clone())
    offsets = []
    for start in (5, 30):
        keep = torch.ones(2,200,dtype=torch.bool)
        keep[:, start:start+30] = False
        data = scope.pack_all({0:(None,k,v)}, {0:{"keep":keep}})
        _, [(_, means)] = torch.load(io.BytesIO(data),weights_only=True)
        assert torch.equal(means[1],v[:, 4:].mean(1).half())
        offsets.append(means)
        n, [(dk,dv)] = scope.unpack(data)
        assert n == 200 and dk.shape == dv.shape == (1,2,170,16)
    assert torch.equal(*offsets)
    assert torch.equal(k,original[0]) and torch.equal(v,original[1])
