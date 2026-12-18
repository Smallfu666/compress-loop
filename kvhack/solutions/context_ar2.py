"""Share PCA anchors across matching trailing contexts, then code KV innovations."""
import os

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


def _priority(kv, seen, groups, count):
    if seen:
        scores = torch.stack(list(seen.values())).amax(0)
    else:  # Synthetic contract calls have no prefill.
        scores = torch.stack([k[0].float().norm(dim=-1).amax(0) for k, _ in kv]).amax(0)
    scores = scores[1:]
    if groups is not None:
        index = groups.to(device=scores.device, dtype=torch.long)
        scores = scores.new_full((count,), -torch.inf).scatter_reduce_(0, index, scores, "amax")
    mask = torch.zeros_like(scores, dtype=torch.bool)
    mask[scores.topk(max(1, round(count * 0.15))).indices] = True
    return mask.cpu()


def _rescale(anchors, codec, mask, factor):
    key = anchors[0][0]
    _, heads, n, dim = key.shape
    index = (mask.nonzero().flatten() + 1).to(key.device)
    cos, sin = pca.rope_cos_sin(n, dim, key.device)
    cos, sin = cos[index], sin[index]
    out = [(k.clone(), v.clone()) for k, v in anchors]
    for m, mat in enumerate(codec._mats(key.device)):
        layers, j = codec.blocks[m // 2], m % 2
        offsets = mat["off"].view(len(layers), heads, dim)
        for layer, offset in zip(layers, offsets):
            # Rotate only the offset to scale around the PCA origin in stored coordinates.
            if j == 0:
                offset = pca.rope(offset, cos, sin)
            rows = out[layer][j][0].transpose(0, 1)
            selected = rows.index_select(0, index).float()
            selected.sub_(offset).mul_(factor).add_(offset)
            rows.index_copy_(0, index, selected.to(rows.dtype))
    return out


class KVCompressor:
    def __init__(self, model, tokenizer, *, window, step, rank, forecast=True, weighted=False):
        if window < 0 or rank < 0 or not step > 0:
            raise ValueError("window and rank must be nonnegative and step must be positive")
        self.window = window
        self.rank = rank
        self.forecast = forecast
        self.pca = pca.KVCompressor(model, tokenizer)
        self.pca.fk = self.pca.fv = step
        self.weighted = weighted
        if weighted:
            assets = torch.load(os.environ["KVH_PCA_ASSETS"], map_location="cpu", weights_only=True)
            self.w, self.b = assets["w"], assets["b"]
            self.seen = {}
            self.observe_prefill = self._observe

    @torch.no_grad()
    def _observe(self, layer_idx, hidden_states, queries, keys, values):
        h = hidden_states[0]
        scores = torch.nn.functional.linear(h, self.w[layer_idx].to(h), self.b[layer_idx].to(h))
        self.seen[layer_idx] = scores.float().amax(-1)

    @torch.no_grad()
    def compress(self, kv, queries, info):
        n = kv[0][0].shape[2]
        if self.weighted:
            seen, self.seen = self.seen, {}
            if seen and (seen.keys() != set(range(len(kv))) or any(s.numel() != n for s in seen.values())):
                raise ValueError("incomplete prefill scores")
        if n == 1:
            return {"sink": torch.stack([torch.stack(pair) for pair in kv])}
        groups = None
        count = n - 1
        anchors = kv
        if 0 < self.window < n:
            ids = info["input_ids"]
            if ids.shape != (1, n):
                raise ValueError("input_ids must match KV length")
            groups, count = _groups(ids, self.window)
            if groups is not None:
                anchors = _anchors(kv, groups, count)
        wire = {"groups": groups}
        if self.weighted:
            wire["weighted"] = _priority(kv, seen, groups, count)
            anchors = _rescale(anchors, self.pca, wire["weighted"], self.pca.fk / 2.8)
        wire["anchors"] = self.pca.compress(anchors, queries, info)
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
        if "weighted" in wire:
            step = float(wire["anchors"]["steps"][0])
            base = _rescale(base, self.pca, wire["weighted"], 2.8 / step)
        if wire["groups"] is not None:
            base = _expand(base, wire["groups"])
        if "corrections" in wire:
            return corrections.decode(base, self.pca, wire["corrections"], forecast=self.forecast)
        return base
