import torch
from transformers import DynamicCache


PROFILES = ("reread_v", "reread_kv")


def _fold(frozen, kv, second, name):
    n = kv[0][0].size(2)
    cos, sin = (x[-1] for x in frozen.rope_cos_sin(n, 128, kv[0][0].device))

    def mix(x, y):
        middle = torch.lerp(x[:, :, 1:].float(), y.float(), .5).to(x.dtype)
        return torch.cat((x[:, :, :1], middle), 2)

    result = []
    for (k, v), (k2, v2) in zip(kv, second, strict=True):
        if k2.shape != k[:, :, 1:].shape or v2.shape != v[:, :, 1:].shape:
            raise ValueError("second read length mismatch")
        if name == "reread_kv":
            k = mix(k, frozen.rope(k2.float(), cos, sin, inverse=True))
        result.append((k, mix(v, v2)))
    return result


def factory(parent, frozen, name, model):
    if name not in PROFILES:
        raise ValueError("unknown second read profile")

    class Reread(parent):
        def compress(self, kv, queries, info):
            ids = info["input_ids"]
            n = ids.size(1)
            cache = DynamicCache()
            for i, (k, v) in enumerate(kv):
                cache.update(k, v, i)
            positions = torch.arange(n, 2 * n - 1, device=ids.device)[None]
            model(input_ids=ids[:, 1:], position_ids=positions, past_key_values=cache,
                  use_cache=True, logits_to_keep=1)
            second = ((layer.keys[:, :, n:], layer.values[:, :, n:]) for layer in cache.layers)
            folded = _fold(frozen, kv, second, name)
            del cache
            body = super().compress(folded, queries, info)
            self.last_stats.update(repeated=n - 1)
            return body

    return Reread


def check(frozen):
    n = 37
    cos, sin = frozen.rope_cos_sin(2 * n - 1, 128, "cuda")
    x = torch.randn(n, 8, 128, device="cuda")
    k = frozen.rope(x, cos[:n], sin[:n]).transpose(0, 1)[None]
    v = torch.ones_like(k)
    k2 = frozen.rope(3 * x[1:], cos[n:], sin[n:]).transpose(0, 1)[None]
    for name in PROFILES:
        (a, b), = _fold(frozen, [(k, v)], [(k2, 3 * v[:, :, 1:])], name)
        assert torch.equal(a[:, :, 0], k[:, :, 0]) and torch.equal(b[:, :, 0], v[:, :, 0])
        assert (b[:, :, 1:] == 2).all()
        target = k[:, :, 1:] * (2 if name == "reread_kv" else 1)
        torch.testing.assert_close(a[:, :, 1:], target, atol=5e-5, rtol=5e-5)
