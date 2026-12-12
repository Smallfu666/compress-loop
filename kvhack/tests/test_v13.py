"""CPU contract test for v13: the container changes must not move a single bit of the reconstruction.

Synthetic shapes (36 layers x 8 heads x dim 16, 1024 tokens) with a fitted-style basis, so the whole codec path runs
(selection, layout, rANS, mask, sink, tail) without a model or a GPU. v13 may only differ from v10 in the serialised
size, and only downwards at this size.
"""
import io
import os
import sys
import tempfile
import unittest

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from solutions import v10, v13  # noqa: E402

L, H, D, N = 36, 8, 16, 1024
KEEP, SK, SV = 0.20, 1.6, 1.5


def make_assets(path):
    g = torch.Generator().manual_seed(7)
    basis = torch.empty(L, 2, H, D, D, dtype=torch.float16)
    var = torch.empty(L, 2, H, D)
    for l in range(L):
        for j in (0, 1):
            for h in range(H):
                q, _ = torch.linalg.qr(torch.randn(D, D, generator=g, dtype=torch.float64))
                basis[l, j, h] = q.float().half()
                w = 0.2 + 3 * torch.rand(D, generator=g)
                var[l, j, h] = w * (D / w.sum())
    q, scale = torch.empty_like(basis, dtype=torch.int8), torch.empty(L, 2, H, D)
    b = basis.float()
    sc = b.abs().amax(-2).clamp_min(1e-30) / 127
    q = (b / sc[..., None, :]).round().clamp(-127, 127).to(torch.int8)
    torch.save(dict(w=torch.zeros(L, H, 8), b=torch.zeros(L, H), q=q, scale=sc, var=var, unit="head"), path)


def make_kv():
    g = torch.Generator().manual_seed(11)
    kv = []
    for _ in range(L):
        pair = []
        for _j in (0, 1):
            x = torch.randn(1, H, N, D, generator=g) * 0.3 + torch.randn(1, H, 1, D, generator=g)
            pair.append(x.bfloat16())
        kv.append(tuple(pair))
    return kv


def run(cls, assets, kv, scores):
    os.environ.update(KVH_ASSETS=assets, KVH_KEEP=str(KEEP), KVH_STEP_K=str(SK), KVH_STEP_V=str(SV),
                      KVH_LOG="")
    comp = cls(None, None)
    comp.seen = {l: s.clone() for l, s in scores.items()}
    with torch.inference_mode():
        obj = comp.compress(kv, None, {})
        out = comp.decompress(obj)
    with io.BytesIO() as buf:
        torch.save(obj, buf)
        nbytes = buf.tell()
    return obj, out, nbytes


class V13Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.assets = os.path.join(cls.tmp.name, "assets.pt")
        make_assets(cls.assets)
        cls.kv = make_kv()
        g = torch.Generator().manual_seed(3)
        cls.scores = {l: torch.rand(H, N, generator=g) for l in range(L)}
        cls.obj10, cls.out10, cls.bytes10 = run(v10.KVCompressor, cls.assets, cls.kv, cls.scores)
        cls.obj13, cls.out13, cls.bytes13 = run(v13.KVCompressor, cls.assets, cls.kv, cls.scores)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_reconstruction_is_bit_identical(self):
        self.assertEqual(len(self.out10), len(self.out13))
        for l, (a, b) in enumerate(zip(self.out10, self.out13)):
            for t, (x, y) in enumerate(zip(a, b)):
                self.assertEqual(x.dtype, y.dtype)
                self.assertTrue(torch.equal(x, y), f"layer {l} tensor {t} differs")

    def test_container_is_smaller(self):
        self.assertLess(self.bytes13, self.bytes10, f"v13 {self.bytes13} v10 {self.bytes10}")
        self.assertLess(v13._nbytes(self.obj13["mask"]), v10._nbytes(self.obj10["mask"]))

    def test_streams_are_halved(self):
        n = int(self.obj13["rans"]["n"])
        import math
        v10_streams = min(max(1 << int(round(math.log2(max(1, n // 3000)))), 256), 131072)
        self.assertEqual(v13.rans_streams(n) * 2, v10_streams)
        self.assertLess(self.obj13["rans"]["states"].numel(), self.obj10["rans"]["states"].numel())

    def test_roundtrip_of_the_mask_stream(self):
        dev = torch.device("cpu")
        m = torch.zeros(L * H, N - v10.SINK, dtype=torch.bool)
        m[torch.randint(0, m.shape[0], (500,)), torch.randint(0, m.shape[1], (500,))] = True
        packed = v13._mask_encode(m, m.shape[0], m.shape[1], dev)
        self.assertTrue(torch.equal(v13._mask_decode(packed, m.shape[0], m.shape[1], dev), m))


if __name__ == "__main__":
    unittest.main()
