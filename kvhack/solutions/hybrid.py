"""hybrid: an all-position PCA base under exact GM rows (#158, H0 / H1).

Compress stores two archives:
  * base: solutions/pca.py, a fixed cross-layer block PCA of every token (de-RoPEd K, V), quantised and rANS-coded;
  * rows: solutions/v10.py with KVH_SCORE=kvzip+gm, i.e. the selected rows, sinks and tail through the v10 codec.
Decompress decodes both and overwrites the base with the v10 rows wherever v10's per-head mask is set. It returns
full-length K, V (every position present, no mask), so positions that eviction would drop keep an approximate row.
Neither half runs the model at decompress. Env: the KVH_PCA_* variables of pca.py and the KVH_* variables of v10.py.
"""
import io
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pca  # noqa: E402
import v10  # noqa: E402


class KVCompressor:
    def __init__(self, model, tokenizer):
        self.base = pca.KVCompressor(model, tokenizer)
        self.rows = v10.KVCompressor(model, tokenizer)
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
            out.append((torch.where(sel, k.to(kb.dtype), kb).contiguous(), torch.where(sel, v.to(vb.dtype), vb).contiguous()))
        return out
