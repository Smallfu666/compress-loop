"""P39. Scorer inputs are public KVzap-MLP weights, distinct from the base LM."""
import torch
import torch.nn.functional as F


def nonlinear(hidden, params, layer):
    w1, scale, b1, w2, b2 = (v[layer].to(hidden.device) for v in params)
    if w1.dtype == torch.int8:
        w1 = w1.float() * scale
    w1, b1, w2, b2 = (v.to(hidden.dtype) for v in (w1, b1, w2, b2))
    outputs = []
    for h in hidden[0].split(4096):
        outputs.append(F.linear(F.gelu(F.linear(h, w1, b1)), w2, b2))
    return torch.cat(outputs).T.float().contiguous()
