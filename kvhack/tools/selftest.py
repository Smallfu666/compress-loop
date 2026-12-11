"""CPU round-trip check of a solution: shapes, masks, kept-token reconstruction and serialized size."""
import importlib.util
import io
import sys

import torch

torch.Tensor.cuda = lambda self, *a, **k: self
spec = importlib.util.spec_from_file_location("sol", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
torch.manual_seed(0)
n, W = 1000, 64
kv = [(torch.randn(1, 8, n, 128).bfloat16(), torch.randn(1, 8, n, 128).bfloat16()) for _ in range(3)]
qs = [torch.randn(1, 32, W, 128).bfloat16() for _ in range(3)]
c = mod.KVCompressor(None, None)
obj = c.compress(kv, qs, {"input_ids": torch.zeros(1, n, dtype=torch.long), "context_length": n, "query_window": W})
buf = io.BytesIO(); torch.save(obj, buf)
orig = sum(k.numel() * 4 for k, _ in kv)
out = mod.KVCompressor(None, None).decompress(torch.load(io.BytesIO(buf.getvalue()), weights_only=False))
for (k, v), e in zip(kv, out):
    K, V = e[0], e[1]
    m = e[2] if len(e) == 3 else torch.ones(K.shape[:3], dtype=torch.bool)
    assert K.shape == V.shape and K.shape[:2] == (1, 8) and m.shape == K.shape[:3] and m.dtype == torch.bool
    for h in range(8):
        kh = K[0, h][m[0, h]].float()
        # every kept row must be close to some original row of the same head
        d = torch.cdist(kh, k[0, h].float()).min(1).values / k[0, h].float().norm(dim=1).mean()
        assert d.max() < 1.0, d.max()
print("ok ratio=%.2f kept=%.3f relerr_max=%.3f" % (orig / buf.tell(), float(sum(e[2].sum() if len(e) == 3 else e[0].shape[2] * 8 for e in out)) / (3 * 8 * n), d.max()))
