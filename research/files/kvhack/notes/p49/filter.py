"""Shared KV synthesis filter. The input archive and visible positions are unchanged."""
import torch


def correct_pair(pair, weights, layer):
    k, v, mask = pair
    values = []
    for kind, x in enumerate((k, v)):
        rows = x[0].float()
        std = rows.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
        w, out, gain, bias = (weights[name][layer, kind].float() for name in ("in", "out", "gain", "bias"))
        hidden = torch.nn.functional.silu(torch.bmm(rows / std, w))
        delta = torch.bmm(hidden, out) + bias
        updated = rows * (1. + gain) + std * delta
        values.append(updated[None].to(x.dtype))
    return values[0], values[1], mask


def corrected(cache, weights):
    return [correct_pair(pair, weights, layer) for layer, pair in enumerate(cache)]
