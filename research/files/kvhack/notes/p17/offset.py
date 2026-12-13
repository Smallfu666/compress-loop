"""Per-head channel offsets for the P16 diagnostic codec. No model needed by the decoder."""
import io
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "p16"))
import wire  # noqa: E402


def pack(pre, masks):
    layers = []
    for li in range(len(pre)):
        _, k, v = pre[li]
        h, length, _ = k.shape
        mask = masks[li]["keep"]
        index = mask.nonzero()[:, 1].view(h, -1)[:, wire.SINK:]
        row = (torch.arange(h)[:, None], index)
        means, centered = [], []
        for kind, original in enumerate((k, v)):
            selected = original[row]
            basis = selected if kind else wire.rotate(selected, index, inverse=True)
            mean = basis.mean(1).half()
            means.append(mean)
            delta = mean.float()[:, None].expand_as(selected)
            centered_matrix = original.clone()
            centered_matrix[row] = selected - (delta if kind else wire.rotate(delta, index))
            centered.append(centered_matrix)
        blob = wire.pack({0:(None, *centered)}, {0:masks[li]})
        n, [layer] = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
        assert n == length
        layers.append((layer, torch.stack(means)))
    buf = io.BytesIO()
    torch.save((length, layers), buf)
    return buf.getvalue()


def unpack(blob):
    length, layers = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
    out = []
    for (index, pair), means in layers:
        batch = []
        for kind, (sink, scale, symbols) in enumerate(pair):
            # Delegate the same quantization geometry to P16, adding the offset before RoPE and bf16.
            h, n = index.shape
            q = torch.frombuffer(bytearray(wire.zlib.decompress(symbols)), dtype=torch.int8)
            q = q.view(h, scale.shape[1], n).transpose(1, 2).float()
            x = q * scale.float()[:, None] * wire.steps(kind, index, length)
            x += means[kind].float()[:, None]
            if not kind:
                x = wire.rotate(x, index)
            batch.append(torch.cat((sink.float(), x), 1).bfloat16().float()[None])
        out.append(tuple(batch))
    return length, out
