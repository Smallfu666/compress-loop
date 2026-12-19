import torch

from solutions.v17_pca_allpos import rope, rope_cos_sin


def fit(streams, energy):
    """Fit on [K, V] without the sink, with RoPE already removed from K."""
    if not 0 < energy <= 1:
        raise ValueError("energy must be in (0, 1]")
    h = streams[0].new_ones((1, 1))
    while h.size(0) < 32:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)))
    h /= 32 ** 0.5
    asset = []
    for layer in zip(*streams):
        for stream in layer:
            for group in stream.split(512, dim=-1):
                mean = group.mean(0)
                x = group - mean
                values, vectors = torch.linalg.eigh(x.T @ x / len(x))
                cumulative = values.flip(0).clamp_min(0).cumsum(0, dtype=torch.float64)
                index = int(torch.searchsorted(cumulative, energy * cumulative[-1]))
                rank = min(512, (index // 32 + 1) * 32)
                # Mix adjacent directions of similar variance within each quantization block.
                basis = vectors[:, -rank:].unflatten(1, (-1, 32)) @ h
                asset.append((mean.cpu(), basis.flatten(1).half().cpu()))
    return asset


def ranks(asset):
    return [basis.size(1) for _, basis in asset]


def _encode(z, bits):
    z = z.unflatten(1, (-1, 32))
    low, high = torch.aminmax(z, dim=-1, keepdim=True)
    limit = (1 << bits) - 1
    step = ((high - low) / limit).clamp_min_(1e-12)
    q = ((z - low) / step).round_().clamp_(0, limit).byte()
    if bits == 4:
        q = q[..., ::2] | (q[..., 1::2] << 4)
    return q, low, step


def _decode(frame, bits, device):
    q, low, step = (t.to(device) for t in frame)
    if bits == 4:
        q = torch.stack((q & 15, q >> 4), -1).flatten(-2)
    return (q * step + low).flatten(1)


class KVCompressor:
    def __init__(self, path, bits):
        if bits not in (4, 8):
            raise ValueError("bits must be 4 or 8")
        self.bits = bits
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.asset = torch.load(path, map_location=self.device, weights_only=True)

    def compress(self, kv, queries, info):
        n = kv[0][0].size(2)
        sink = torch.stack([t[0, :, 0] for layer in kv for t in layer])
        frames = []
        if n > 1:
            cos, sin = rope_cos_sin(n, 128, self.device)
            params = iter(self.asset)
            for layer in kv:
                for kind, t in enumerate(layer):
                    x = t[0, :, 1:].transpose(0, 1).float()
                    if kind == 0:
                        x = rope(x, cos[1:], sin[1:], inverse=True)
                    for group in x.flatten(1).split(512, dim=-1):
                        mean, basis = next(params)
                        frames.append(_encode((group - mean) @ basis.float(), self.bits))
        return n, sink, frames

    def decompress(self, wire):
        n, sink, frames = wire
        cos, sin = rope_cos_sin(n, 128, self.device)
        params, frames = iter(self.asset), iter(frames)
        result = []
        for i, first in enumerate(sink.to(self.device)):
            out = first.new_empty((1, 8, n, 128))
            out[0, :, 0] = first
            if n > 1:
                groups = []
                for _ in range(2):
                    mean, basis = next(params)
                    z = _decode(next(frames), self.bits, self.device)
                    groups.append(z @ basis.float().T + mean)
                x = torch.cat(groups, 1).view(n - 1, 8, 128)
                if i % 2 == 0:
                    x = rope(x, cos[1:], sin[1:])
                out[0, :, 1:] = x.transpose(0, 1)
            result.append(out)
        return list(zip(result[::2], result[1::2]))
