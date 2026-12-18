"""Share PCA anchors across matching trailing contexts, then code KV innovations."""
import torch

from solutions import corrections
from solutions import v17_pca_allpos as pca


def _groups(ids, window):
    # Number groups by first occurrence so indices disclose no vocabulary ordering.
    tokens = [None] * (window - 1) + ids[0].tolist()
    groups = {}
    indices = []
    for i in range(1, ids.shape[1]):
        key = tuple(tokens[i:i + window])
        indices.append(groups.setdefault(key, len(groups)))
    count = len(groups)
    if count == len(indices):
        return None, count
    dtype = torch.uint8 if count <= 256 else torch.int16 if count <= 32768 else torch.int32
    return torch.tensor(indices, dtype=dtype), count


def _anchors(kv, groups, count):
    key = kv[0][0]
    index = groups.to(device=key.device, dtype=torch.long)
    sizes = torch.bincount(index, minlength=count).float()[:, None, None]
    cos, sin = pca.rope_cos_sin(key.shape[2], key.shape[3], key.device)

    def center(t, is_key):
        x = t[0].transpose(0, 1).float()
        if is_key:
            x = pca.rope(x, cos, sin, inverse=True)
        means = x.new_empty((count + 1, *x.shape[1:]))
        means[0] = x[0]
        means[1:].zero_().index_add_(0, index, x[1:]).div_(sizes)
        if is_key:
            means = pca.rope(means, cos[:count + 1], sin[:count + 1])
        return means.to(t.dtype).transpose(0, 1).unsqueeze(0)

    return [(center(k, True), center(v, False)) for k, v in kv]


def _expand(anchors, groups):
    key = anchors[0][0]
    index = groups.to(device=key.device, dtype=torch.long) + 1
    index = torch.cat((index.new_zeros(1), index))
    cos, sin = pca.rope_cos_sin(index.numel(), key.shape[3], key.device)
    n = key.shape[2]
    out = []
    for k, v in anchors:
        x = pca.rope(k[0].transpose(0, 1).float(), cos[:n], sin[:n], inverse=True)
        x = pca.rope(x.index_select(0, index), cos, sin)
        out.append((x.to(k.dtype).transpose(0, 1).unsqueeze(0).contiguous(), v.index_select(2, index)))
    return out


class KVCompressor:
    def __init__(self, model, tokenizer, *, window, step, rank, forecast=True):
        if window < 0 or rank < 0 or not step > 0:
            raise ValueError("window and rank must be nonnegative and step must be positive")
        self.window = window
        self.rank = rank
        self.forecast = forecast
        self.pca = pca.KVCompressor(model, tokenizer)
        self.pca.fk = self.pca.fv = step

    @torch.no_grad()
    def compress(self, kv, queries, info):
        n = kv[0][0].shape[2]
        if n == 1:
            return {"sink": torch.stack([torch.stack(pair) for pair in kv])}
        groups = None
        anchors = kv
        if 0 < self.window < n:
            ids = info["input_ids"]
            if ids.shape != (1, n):
                raise ValueError("input_ids must match KV length")
            groups, count = _groups(ids, self.window)
            if groups is not None:
                anchors = _anchors(kv, groups, count)
        wire = {"anchors": self.pca.compress(anchors, queries, info), "groups": groups}
        del anchors
        if self.rank:
            base = self.decompress(wire)
            wire["corrections"] = corrections.encode(kv, base, self.pca, self.rank, forecast=self.forecast)
        return wire

    @torch.no_grad()
    def decompress(self, wire):
        if "sink" in wire:
            return [(k, v) for k, v in wire["sink"]]
        base = self.pca.decompress(wire["anchors"])
        if wire["groups"] is not None:
            base = _expand(base, wire["groups"])
        if "corrections" in wire:
            return corrections.decode(base, self.pca, wire["corrections"], forecast=self.forecast)
        return base
