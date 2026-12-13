"""Local dictionary of repeated causal token fragments. Keep every destination."""
import torch

THETA = 1_000_000.0


def rope(x, cos, sin, inverse=False):
    # Halves, not interleaved pairs: Qwen3 uses rotate_half with duplicated frequencies.
    half = x.shape[-1] // 2
    a, b = x[..., :half], x[..., half:]
    if inverse:  # undo x -> x*cos + rotate_half(x)*sin
        return torch.cat([a * cos + b * sin, b * cos - a * sin], -1)
    return torch.cat([a * cos - b * sin, b * cos + a * sin], -1)


def mapping(ids, width):
    seq = ids[0].tolist()
    first, index, seen = [], [], {}
    for i in range(len(seq)):
        if i < 32 or i >= len(seq)-64:
            code = len(first)
        else:
            key = tuple(seq[i+1-width:i+1])
            code = seen.setdefault(key, len(first))
        if code == len(first):
            first.append(i)
        index.append(code)
    return (torch.tensor(first, device=ids.device, dtype=torch.long),
            torch.tensor(index, device=ids.device, dtype=torch.long))


def relative(first, index):
    # Each dictionary key is stored in the frame of its first occurrence.
    delta = torch.arange(len(index), device=index.device) - first[index]
    inv = THETA ** (-torch.arange(0, 128, 2, device=index.device).float() / 128)
    ang = delta.float()[:, None] * inv
    return ang.cos()[:, None], ang.sin()[:, None]


class KVCompressor:
    query_window = 1

    def __init__(self, model, tokenizer):
        self.width = 2
        self.mean = True

    @torch.no_grad()
    def compress(self, kv, queries, info):
        first, index = mapping(info["input_ids"], self.width)
        rot = relative(first, index)
        counts = torch.bincount(index, minlength=len(first)).float()[:, None, None]
        packed = torch.empty(len(kv), 2, len(first), 8, 128, dtype=kv[0][0].dtype, device=index.device)
        for layer, pair in enumerate(kv):
            for j, raw in enumerate(pair):
                x = raw[0].transpose(0, 1)
                if self.mean:
                    data = x.float() if j else rope(x.float(), *rot, inverse=True)
                    avg = torch.zeros_like(packed[layer,j], dtype=torch.float32)
                    avg.index_add_(0, index, data)
                    packed[layer,j] = avg / counts
                else:
                    packed[layer,j] = x[first]
        return packed, first.short(), index.short()

    @torch.no_grad()
    def decompress(self, archive):
        packed, first, index = archive
        first, index = first.long(), index.long()
        rot = relative(first, index)
        result = []
        for k, v in packed:
            key = rope(k[index].float(), *rot).to(k.dtype)
            val = v[index]
            result.append((key.transpose(0,1)[None].contiguous(), val.transpose(0,1)[None].contiguous()))
        return result
