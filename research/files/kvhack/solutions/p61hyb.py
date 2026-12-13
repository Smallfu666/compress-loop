"""p61hyb: P61 all-position base (budget 593, about 208x) under exact GM rows from v10, to spend the 208x -> 150x room.

Compress stores {"base": P61 archive, "rows": v10 archive with KVH_SCORE=kvzip+gm}. Decompress decodes both and
overwrites the base wherever v10's per-head mask is set: K and V, or only V when KVH_HYB_VONLY=1 (then run v10 with a
huge KVH_STEP_K so its K rows cost almost nothing). The P61 code and assets come from KVH_P61_DIR (compress.py +
assets.pt); the base budget is patched from 840 to KVH_P61_BUDGET. Neither half runs the model at decompress.
"""
import importlib.util
import io
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v10  # noqa: E402


def _load_p61():
    d = os.environ["KVH_P61_DIR"]
    src = open(os.path.join(d, "compress.py")).read()
    budget = os.environ.get("KVH_P61_BUDGET", "593")
    assert src.count("budget = 8 * (840 - 171000/n)") == 1
    src = src.replace("budget = 8 * (840 - 171000/n)", f"budget = 8 * ({budget} - 171000/n)")
    spec = importlib.util.spec_from_loader("p61base", loader=None, origin=os.path.join(d, "compress.py"))
    mod = importlib.util.module_from_spec(spec)
    mod.__file__ = os.path.join(d, "compress.py")
    exec(compile(src, mod.__file__, "exec"), mod.__dict__)
    return mod


class KVCompressor:
    def __init__(self, model, tokenizer):
        self.base = _load_p61().KVCompressor(model, tokenizer)
        self.rows = v10.KVCompressor(model, tokenizer)
        self.vonly = os.environ.get("KVH_HYB_VONLY", "0") == "1"
        self.query_window = getattr(self.rows, "query_window", 64)

    def observe_prefill(self, *a):
        return self.rows.observe_prefill(*a)

    @torch.no_grad()
    def compress(self, kv, queries, info):
        c = {"base": self.base.compress(kv, queries, info), "rows": self.rows.compress(kv, queries, info)}
        if log := os.environ.get("KVH_HYB_LOG", ""):
            sz = {}
            for k, v in c.items():
                b = io.BytesIO()
                torch.save(v, b)
                sz[k] = b.tell()
            with open(log, "a") as fh:
                fh.write(json.dumps(dict(n=kv[0][0].shape[2], **sz)) + "\n")
        return c

    @torch.no_grad()
    def decompress(self, c):
        base = self.base.decompress(c["base"])
        rows = self.rows.decompress(c["rows"])
        out = []
        for (kb, vb), e in zip(base, rows):
            k, v, m = e[0], e[1], e[2]
            n = kb.shape[2]
            assert k.shape[2] == n and m.shape[-1] == n, (k.shape, m.shape, n)
            sel = m.view(1, m.shape[-2], n, 1)
            kk = kb if self.vonly else torch.where(sel, k.to(kb.dtype), kb)
            out.append((kk.contiguous(), torch.where(sel, v.to(vb.dtype), vb).contiguous()))
        return out
