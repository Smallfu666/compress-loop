import math

import torch

from solutions.latent_residual import _pack, _unpack
from solutions.v17_pca_allpos import entropy_bits


def size(packet):
    return sum(packet[k].numel() * packet[k].element_size() for k in ("h", "t", "w"))


def encode(x, budget: int):
    if (x.ndim != 2 or x.shape[1] != 2048 or not len(x) or x.dtype != torch.float32
            or not x.is_cuda or not isinstance(budget, int) or budget <= 0):
        raise ValueError("expected nonempty CUDA K rows and a positive byte budget")
    peak = float(x.abs().amax())
    if not math.isfinite(peak):
        raise ValueError("nonfinite K coefficient")

    groups = x.reshape(len(x), 256, 8).transpose(1, 2).reshape(-1, 256)
    states = max(128, x.numel() // 1400)
    target = 8 * max(0, 0.97 * budget - 4 * states - 4096)
    lo = max(peak / 32767, torch.finfo(x.dtype).tiny)
    hi = max(2.01 * peak, lo) if peak else 1.0
    for _ in range(11 if peak else 0):
        step = math.sqrt(lo * hi)
        q = (groups / step).round().int()
        escape = q.abs() > 127
        bits = entropy_bits(q.masked_fill_(escape, 128)) + 16 * int(escape.sum())
        if bits > target:
            lo = step
        else:
            hi = step

    delta = hi
    while True:
        symbols = (x / delta).round().int()
        packet = _pack(symbols)
        paid = size(packet)
        if paid <= budget:
            restored = symbols.float() * delta
            if not torch.isfinite(restored).all():
                raise ValueError("nonfinite restored K")
            return packet, delta, restored
        if delta >= 2 * peak:
            raise ValueError("K budget smaller than the empty rANS stream")
        delta = min(2.01 * peak, delta * max(1.06, paid / budget))


def decode(packed, delta, rows):
    if (not 0 < delta < math.inf or rows < 1 or packed["m"][:2] != [rows * 2048, 256]):
        raise ValueError("invalid K stream dimensions or step")
    x = _unpack(packed, rows, 2048, "cuda") * delta
    if not torch.isfinite(x).all():
        raise ValueError("nonfinite decoded K")
    return x


def check():
    x = torch.randn(193, 2048, device="cuda")
    x[:, :16] = 0
    x[0, -1] = 1024
    budget = 193 * 128
    packed, delta, restored = encode(x, budget)
    assert size(packed) <= budget and restored[0, -1] != 0
    assert torch.equal(restored, (x / delta).round() * delta)
    assert torch.equal(restored, decode(packed, delta, len(x)))
