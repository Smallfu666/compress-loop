"""Whole-cache two-point quadrature in post-RoPE response groups. No fixed assets."""
import torch


def _total(x, labels, groups):
    out = x.new_zeros((x.shape[0], groups, x.shape[-1]))
    return out.scatter_add_(1, labels[..., None].expand_as(x), x)


def _lookup(table, labels):
    return table.gather(1, labels[..., None].expand(-1, -1, table.shape[-1]))


def _means(k, v, labels, groups):
    count = _total(torch.ones_like(k[..., :1]), labels, groups)
    denom = count.clamp_min(1)
    return _total(k, labels, groups) / denom, _total(v, labels, groups) / denom, count


def moments(k, v, directions, labels):
    """Match each group's means and its K and V cross moments with projected K."""
    groups = directions.shape[1]
    mk, mv, count = _means(k, v, labels, groups)
    denom = count.clamp_min(1)
    x = k - _lookup(mk, labels)
    y = v - _lookup(mv, labels)
    t = (x * _lookup(directions, labels)).sum(-1, keepdim=True)
    t -= _lookup(_total(t, labels, groups) / denom, labels)
    sigma = (_total(t.square(), labels, groups) / denom).sqrt()
    z = t / _lookup(sigma.clamp_min(1e-7), labels)
    # Positive skew gives fewer, larger positive representatives. Integer
    # rounding changes skew but preserves the first two projected moments.
    skew = _total(z.pow(3), labels, groups) / denom
    prob = .5 * (1 - skew / (skew.square() + 4).sqrt())
    pos = torch.minimum((count * prob).round().clamp_min(1), (count - 1).clamp_min(0))
    neg = count - pos
    factors = torch.stack(((neg / pos.clamp_min(1)).sqrt(),
                           -(pos / neg.clamp_min(1)).sqrt()), dim=2)

    def pair(mean, residual):
        delta = _total(residual * z, labels, groups) / denom
        return (mean[:, :, None] + factors * delta[:, :, None]).flatten(1, 2)

    mass = torch.cat((pos, neg), dim=-1).flatten(1, 2).to(torch.int16)
    return pair(mk, x), pair(mv, y), mass


def _reduce(k, v, directions, mode):
    # Use a standardized response per direction, so a large-norm query does
    # not absorb all positions. No row is selected for deletion.
    response = k @ directions.mT
    response -= response.mean(1, keepdim=True)
    response /= response.square().mean(1, keepdim=True).clamp_min(1e-12).sqrt()
    labels = response.argmax(-1)
    if mode == "mean":
        mk, mv, sizes = _means(k, v, labels, directions.shape[1])
        return mk, mv, sizes.squeeze(-1).to(torch.int16)
    return moments(k, v, directions, labels)


def _pack(x):
    width = x.shape[-1]
    rows = x.float().unflatten(-1, (width // 32, 32))
    scale = (rows.abs().amax(-1, keepdim=True) / 7).clamp_min(1e-6).half()
    q = ((rows / scale.float()).round().clamp(-7, 7).short() & 15).byte()
    return q[..., 0::2] | (q[..., 1::2] << 4), scale


def _unpack(payload):
    code, scale = payload
    q = torch.stack((code & 15, code >> 4), dim=-1).flatten(-2).to(torch.int16)
    return (((q ^ 8) - 8).float() * scale.float()).flatten(-2).bfloat16()


class KVCompressor:
    query_window = 1

    def __init__(self, model, tokenizer):
        self.mode = "pair"
        self.seen = {}

    @torch.no_grad()
    def observe_prefill(self, layer_idx, hidden_states, queries, keys, values):
        heads, n, d = keys.shape[1:]
        if n <= 16:
            return
        bins = (n - 16 + 159) // 160
        b = 2 * bins if self.mode == "mean" else bins
        ids = torch.arange(b, device=keys.device)
        locations = 4 + (2 * ids + 1) * (n - 16) // (2 * b)
        q = queries[0].reshape(heads, -1, n, d)
        self.seen[layer_idx] = q[:, ids % q.shape[1], locations].float()

    @torch.no_grad()
    def compress(self, kv, queries, info):
        n = info["context_length"]
        parts, counts = [], []
        try:
            for i, (key, value) in enumerate(kv):
                # Store ordinary post-RoPE boundary vectors and two synthetic
                # vectors per group. The original sequence order is never needed.
                pair = torch.stack((key[0], value[0]))
                if n <= 16:
                    parts.append(pair)
                    counts.append(torch.ones(key.shape[1:3], device=key.device, dtype=torch.int16))
                    continue
                k, v, mult = _reduce(key[0, :, 4:-12].float(), value[0, :, 4:-12].float(),
                                     self.seen[i], self.mode)
                pairs = torch.stack((k, v)).bfloat16()
                parts.append(torch.cat((pair[:, :, :4], pairs, pair[:, :, -12:]), dim=2))
                counts.append(torch.nn.functional.pad(mult, (4, 12), value=1))
        finally:
            self.seen.clear()
        summary = torch.stack(parts)
        payload = summary if self.mode == "bf16" else _pack(summary)
        return n, torch.stack(counts), payload

    @torch.no_grad()
    def decompress(self, compressed):
        n, counts, payload = compressed
        data = payload if isinstance(payload, torch.Tensor) else _unpack(payload)
        layers, heads, columns = counts.shape
        if not (counts.sum(-1) == n).all() or (counts < 0).any():
            raise ValueError("invalid response-group masses")
        result = []
        for layer in range(layers):
            # Repeat within the original length. The head dimension is included
            # in the flattened source index, so repeats cannot cross heads.
            index = torch.arange(heads * columns, device=data.device).repeat_interleave(
                counts[layer].long().flatten(), output_size=heads * n)
            kv = data[layer].flatten(1, 2).index_select(1, index).view(2, heads, n, -1)
            result.append((kv[0:1], kv[1:2]))
        return result
