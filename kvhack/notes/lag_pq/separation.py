import torch

from solutions import identity


CONTROLS = ("projection", "project_k", "project_v", "coding", "coded_k", "coded_v")


def combine(name, original, projection, coded):
    if name == "coding":
        return tuple((x.float() + (c.float() - a.float())).bfloat16()
                     for x, a, c in zip(original, projection, coded, strict=True))
    if name == "projection":
        return projection
    if name not in CONTROLS:
        raise ValueError("unknown separation control")
    pair = projection if name.startswith("project_") else coded
    return (pair[0], original[1]) if name.endswith("_k") else (original[0], pair[1])


class Control(identity.KVCompressor):
    def __init__(self, name, floating, anchor):
        self.name = name
        self.floating = floating
        self.anchor = anchor

    def compress(self, kv, queries, info):
        projected = coded = None
        if self.name in ("projection", "project_k", "project_v", "coding"):
            enc, dec = self.floating
            projected = dec.decompress(enc.compress(kv, queries, info))
        if self.name in ("coded_k", "coded_v", "coding"):
            enc, dec = self.anchor
            coded = dec.decompress(enc.compress(kv, queries, info))
        packet = []
        for i, src in enumerate(kv):
            pair = combine(self.name, src, projected[i] if projected else None, coded[i] if coded else None)
            for x, y in zip(src, pair, strict=True):
                assert y.shape == x.shape and y.dtype == x.dtype and torch.isfinite(y).all()
                assert torch.equal(x[:, :, 0], y[:, :, 0])
            packet.append(tuple(y.contiguous() for y in pair))
        return packet


def check():
    x, a, c = [(i, i + 1) for i in torch.arange(0, 12, 4, dtype=torch.bfloat16, device="cuda")]
    assert combine("projection", x, a, None) == a
    assert combine("project_k", x, a, None) == (a[0], x[1])
    assert combine("project_v", x, a, None) == (x[0], a[1])
    assert combine("coded_k", x, None, c) == (c[0], x[1])
    assert combine("coded_v", x, None, c) == (x[0], c[1])
    assert combine("coding", x, a, c) == a
    assert combine("coding", x, a, a) == x
    assert combine("coding", x, x, c) == c
