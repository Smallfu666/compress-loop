"""Prompt-local joint K/V dictionaries. Every position has a decoded key and value."""
import torch


def pack_bits(x, bits):
    # Group by eights. Store a byte per plane for each group.
    flat = x.flatten().to(torch.int32)
    flat = torch.nn.functional.pad(flat, (0, -len(flat) % 8)).view(-1, 8)
    shift = torch.arange(8, dtype=torch.int32, device=x.device)
    return torch.stack([(((flat >> j) & 1) << shift).sum(1, dtype=torch.int32).byte()
                        for j in range(bits)])


def unpack_bits(data, shape):
    count = 1
    for size in shape:
        count *= size
    if data.ndim != 2 or data.shape[1] != (count + 7)//8:
        raise ValueError("invalid packed shape")
    shift = torch.arange(8, device=data.device, dtype=torch.int32)
    x = torch.zeros(data.shape[1], 8, dtype=torch.int32, device=data.device)
    for j, plane in enumerate(data):
        x |= ((plane[:, None].int() >> shift) & 1) << j
    return x.flatten()[:count].view(shape)


def angles(n, d, dev):
    freq = 1_000_000.0 ** (-torch.arange(0, d, 2, device=dev, dtype=torch.float32) / d)
    a = torch.arange(n, device=dev, dtype=torch.float32)[:, None] * freq
    return a.cos(), a.sin()


def rotate(x, cos, sin):
    a, b = x.chunk(2, -1)
    return torch.cat((a*cos - b*sin, b*cos + a*sin), -1)


def geometry(n):
    count = min(n, max(1, n//48))
    tail = min(n-1, min(32, count//4))
    return count-tail, tail


def fit(x, count):
    # The dictionary is fitted within the current prompt, separately per KV head.
    heads, n, d = x.shape
    seeds = ((2*torch.arange(count, device=x.device)+1)*n)//(2*count)
    centers = x[:, seeds]
    low = x.half() if x.is_cuda else x
    for _ in range(3):
        affinity = torch.bmm(low, centers.to(low.dtype).transpose(1, 2)).float()
        affinity -= .5 * centers.square().sum(-1)[:, None, :]
        labels = affinity.argmax(-1)
        freq = x.new_zeros(heads, count)
        freq.scatter_add_(1, labels, x.new_ones(heads, n))
        total = torch.zeros_like(centers)
        total.scatter_add_(1, labels[..., None].expand(-1, -1, d), x)
        centers = torch.where((freq > 0)[..., None], total / freq.clamp_min(1)[..., None], centers)
    return labels, centers


class KVCompressor:
    query_window = 1

    def __init__(self, model, tokenizer):
        pass

    @torch.no_grad()
    def compress(self, kv, queries, info):
        _, heads, length, d = kv[0][0].shape
        dev = kv[0][0].device
        if length < 1 or d % 2:
            raise ValueError("expected a nonempty cache with even head width")
        ns = min(4, length)
        # Clone the prefix so torch.save cannot retain the input's backing storage.
        sinks = torch.stack([torch.stack((k[0, :, :ns], v[0, :, :ns])) for k, v in kv])
        wire = dict(length=length, sinks=sinks)
        n = length - ns
        if n == 0:
            return wire
        cos, sin = angles(length, d, dev)
        count, tail = geometry(n)
        body = n-tail
        labels, means, scales, codes = [], [], [], []
        for k, v in kv:
            key = rotate(k[0, :, ns:].float(), cos[ns:], -sin[ns:])
            pair = torch.stack((key, v[0, :, ns:].float()), dim=2)
            mean = pair.mean(1, keepdim=True).half()
            residual = pair - mean.float()
            spread = residual.square().mean((1, 3), keepdim=True).sqrt().clamp_min_(1e-6)
            x = (residual[:, :body] / spread).flatten(2)
            ids, center = fit(x, count)
            table = center.view(heads, count, 2, d) * spread
            table = torch.cat((table, residual[:, body:]), 1)
            step = (.72 * table.square().mean(-1, keepdim=True).sqrt()).clamp_min_(1e-6).half()
            symbol = (table / step.float()).round().clamp_(-3, 3).to(torch.int8) + 3
            labels.append(ids)
            means.append(mean)
            scales.append(step)
            codes.append(symbol)
        wire.update(labels=pack_bits(torch.stack(labels), max(1, (count-1).bit_length())),
                    means=torch.stack(means), scales=torch.stack(scales), codes=pack_bits(torch.stack(codes), 3))
        return wire

    @torch.no_grad()
    def decompress(self, wire):
        length, sinks = wire["length"], wire["sinks"]
        layers, _, heads, ns, d = sinks.shape
        n = length - ns
        if n == 0:
            return [(k[None], v[None]) for k, v in sinks]
        cos, sin = angles(length, d, sinks.device)
        count, tail = geometry(n)
        ids = unpack_bits(wire["labels"], (layers, heads, n-tail))
        q = unpack_bits(wire["codes"], (layers, heads, count+tail, 2, d))
        table = (q.float() - 3) * wire["scales"].float() + wire["means"].float()
        rows = torch.arange(heads, device=sinks.device)[:, None]
        result = []
        for i, (ks, vs) in enumerate(sinks):
            pair = torch.cat((table[i, rows, ids[i]], table[i, :, count:]), 1)
            k = rotate(pair[:, :, 0], cos[ns:], sin[ns:])
            result.append((torch.cat((ks, k.to(ks.dtype)), dim=1)[None],
                           torch.cat((vs, pair[:, :, 1].to(vs.dtype)), dim=1)[None]))
        return result
