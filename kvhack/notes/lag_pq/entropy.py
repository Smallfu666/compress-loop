import math

import torch

from solutions.latent_residual import _pack, _unpack
from solutions.v17_pca_allpos import entropy_bits


def size(packet):
    return sum(packet[k].numel() * packet[k].element_size() for k in ("h", "t", "w"))


def encode(x, budget: int):
    if (x.ndim != 2 or x.shape[1] not in (1024, 2048) or not len(x) or x.dtype != torch.float32
            or not x.is_cuda or not isinstance(budget, int) or budget <= 0):
        raise ValueError("expected nonempty CUDA rows of width 1024 or 2048 and a positive byte budget")
    peak = float(x.abs().amax())
    if not math.isfinite(peak):
        raise ValueError("nonfinite coefficient")

    groups = x.reshape(len(x), -1, 8).transpose(1, 2).reshape(len(x) * 8, -1)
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
                raise ValueError("nonfinite restored coefficients")
            return packet, delta, restored
        if delta >= 2 * peak:
            raise ValueError("budget smaller than the empty rANS stream")
        delta = min(2.01 * peak, delta * max(1.06, paid / budget))


def decode(packed, delta, rows, *, width=2048):
    if (not isinstance(width, int) or width not in (1024, 2048) or not 0 < delta < math.inf
            or rows < 1 or packed["m"][:2] != [rows * width, width // 8]):
        raise ValueError("invalid stream dimensions or step")
    x = _unpack(packed, rows, width, "cuda") * delta
    if not torch.isfinite(x).all():
        raise ValueError("nonfinite decoded coefficients")
    return x


def check():
    x = torch.randn(193, 2048, device="cuda")
    x[:, :16] = 0
    budget = 193 * 128
    for width, wrong in ((2048, 1024), (1024, 2048)):
        rows = x[:, :width]
        rows[0, -1] = 1024
        packed, delta, restored = encode(rows, budget)
        assert size(packed) <= budget and restored[0, -1] != 0
        assert torch.equal(restored, (rows / delta).round() * delta)
        received = (decode(packed, delta, len(x)) if width == 2048
                    else decode(packed, delta, len(x), width=width))
        assert torch.equal(restored, received)
        try:
            decode(packed, delta, len(x), width=wrong)
        except ValueError:
            pass
        else:
            raise AssertionError("accepted an entropy packet with the wrong width")
