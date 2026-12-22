import hashlib
import importlib.util
from itertools import groupby

import torch

from solutions.latent_residual import _rotate, _tree

SOURCE = "710db9f1eb34afd899dde3d4920514709ea8e1d51bf34cd900487a5dff472832"
ASSET = "0b5a70c07c101f3cf291f96c03732d7eda481f1b24e47247dc6b2255dac189d0"
DEPTH = {"p82": 0, "p82tree": 1, "p82pair": 2}


def layout(ids, depth):
    tokens = ids.tolist()
    keys = [tokens[max(0, i - 7):i + 1][::-1] for i in range(len(tokens))]
    order = sorted(range(len(tokens)), key=keys.__getitem__)
    sizes = [len(list(group)) for _, group in groupby(order, lambda i: keys[i][:depth])]
    dtype = torch.int16 if len(order) < 32768 else torch.int32
    return torch.tensor(order, dtype=dtype), torch.tensor(sizes, dtype=dtype)


def load_frozen(root):
    path = root / "compress.py"
    asset = root / "assets.pt"
    if (hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE
            or asset.stat().st_size != 86716109 or hashlib.sha256(asset.read_bytes()).hexdigest() != ASSET):
        raise ValueError("expected the frozen P82 309x code and asset pair")
    spec = importlib.util.spec_from_file_location("frozen_p82", path)
    frozen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(frozen)
    return frozen


def factory(root):
    frozen = load_frozen(root)

    class Tree(frozen.KVCompressor):
        def quantized(self, codes, n):
            for k, v, _ in codes:
                _rotate(k, self.plan)
                _rotate(v, self.plan)
            return super().quantized(codes, n)

        def symbols(self, archive):
            restored_integers = super().symbols(archive)
            if not self.plan:
                return restored_integers
            coeff = restored_integers.T.contiguous().float()
            _rotate(coeff, reversed(self.plan))
            return coeff.T

        def compress(self, kv, queries, info):
            ids = info["input_ids"][0, 1:]
            if len(ids) != kv[0][0].size(2) - 1:
                raise ValueError("prefix length mismatch")
            order, sizes = layout(ids, self.depth)
            _, self.plan = _tree(order.tolist(), sizes.tolist(), kv[0][0].device)
            try:
                return order, sizes, super().compress(kv, queries, info)
            finally:
                del self.plan

        def decompress(self, packet):
            order, sizes, archive = packet
            if len(order) != archive[0][0][0] - 1:
                raise ValueError("invalid tree length")
            _, self.plan = _tree(order.tolist(), sizes.tolist(), "cuda")
            try:
                return super().decompress(archive)
            finally:
                del self.plan

    def make(model, tok, *, p82):
        depth = DEPTH[p82]
        if not depth:
            return frozen.KVCompressor(model, tok)
        result = Tree(model, tok)
        result.depth = depth
        return result

    return make
