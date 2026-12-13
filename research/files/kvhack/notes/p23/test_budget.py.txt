import itertools
import pytest
import torch
from layer_budget import SINK, TAIL, allocate, masks


def test_capacity():
    required = SINK + TAIL
    x = torch.zeros(3, 2, required+24)
    x[0, :, SINK:-TAIL] = 2
    lengths = allocate(x, required+8)
    assert lengths == [required+16, required+4, required+4]
    assert allocate(x, required) == [required]*3
    with pytest.raises(ValueError):
        allocate(x, required-1)
    x[:, :, :SINK] = 1e6
    x[1:, :, -TAIL:] = 1e10
    assert allocate(x, required+8) == lengths
    for i, layer in masks(x, lengths).items():
        mask = layer["keep"]
        assert mask[:, :SINK].all() and mask[:, -TAIL:].all()
        assert (mask.sum(1) == lengths[i]).all()


def test_matches_brute_force():
    required = SINK + TAIL
    x = torch.rand(4, 3, required+14, generator=torch.Generator().manual_seed(100))
    values = x[:, :, SINK:-TAIL].double().sort(descending=True).values
    best = max(sum(float(values[i,:,:k].sum()) for i,k in enumerate(lengths))
               for lengths in itertools.product(range(1,7), repeat=4) if sum(lengths)==12)
    plan = masks(x,allocate(x, required+3))
    actual = sum(float(x[i,:,SINK:-TAIL].double()[layer["keep"][:,SINK:-TAIL]].sum()) for i,layer in plan.items())
    assert actual == pytest.approx(best)
