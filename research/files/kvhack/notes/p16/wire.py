"""CPU-only reference codec for comparing selectors. No model or tokenizer at decode."""
import io
import zlib

import torch

SINK, TAIL = 4, 64
STEPS = (1.6, 1.5)


def rotate(x, index, inverse=False):
    """Qwen3-0.6B default rotary embedding. Index is [head, row]."""
    d = x.shape[-1]
    freq = 1.0 / (1_000_000.0 ** (torch.arange(0, d, 2).float() / d))
    rad = (index.float()[..., None] * freq).repeat(1, 1, 2)
    a, b = x.chunk(2, -1)
    return x * rad.cos() + torch.cat((-b, a), -1) * (-rad.sin() if inverse else rad.sin())


def steps(kind, index, length):
    return STEPS[kind] * torch.where(index >= length-TAIL, .5, 1.)[..., None]


def pack(pre, masks):
    layers = []
    for li in range(len(pre)):
        _, key, value = pre[li]
        h, length, d = key.shape
        mask = masks[li]["keep"]
        assert mask[:, :SINK].all() and mask[:, -TAIL:].all() and length <= 32768
        assert mask.sum(1).unique().numel() == 1
        index = mask.nonzero()[:, 1].view(h, -1)[:, SINK:].contiguous()
        data = []
        for kind, matrix in enumerate((key, value)):
            kept = matrix[torch.arange(h)[:, None], index]
            if kind == 0:
                kept = rotate(kept, index, inverse=True)
            scale = kept.square().mean(1).sqrt().clamp_min_(1e-5).half()
            assert torch.isfinite(scale).all()
            q = (kept / scale.float()[:, None] / steps(kind, index, length)).round().clamp(-127, 127).to(torch.int8)
            symbols = zlib.compress(q.transpose(1, 2).contiguous().numpy().tobytes(), level=1)
            data.append((matrix[:, :SINK].half().clone(), scale, symbols))
        layers.append((index.short(), data))
    buf = io.BytesIO()
    torch.save((length, layers), buf)
    return buf.getvalue()


def unpack(block):
    length, layers = torch.load(io.BytesIO(block), map_location="cpu", weights_only=True)
    cache = []
    for index, pair in layers:
        h, n = index.shape
        assert (index[:, 1:] > index[:, :-1]).all() and int(index.min()) >= SINK and int(index.max()) < length
        matrices = []
        for kind, (sink, scale, symbols) in enumerate(pair):
            q = torch.frombuffer(bytearray(zlib.decompress(symbols)), dtype=torch.int8)
            q = q.view(h, scale.shape[1], n).transpose(1, 2).float()
            x = q * scale.float()[:, None] * steps(kind, index, length)
            if kind == 0:
                x = rotate(x, index)
            matrices.append(torch.cat((sink.float(), x), 1).bfloat16().float()[None])
        cache.append(tuple(matrices))
    return length, cache
