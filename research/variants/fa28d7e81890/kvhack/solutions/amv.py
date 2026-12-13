"""#151: GM .078 with anchored, quantization-aware value restoration (Codex round 10, frozen).

1. v10 (KVH_SCORE=kvzip+gm) selects rows; the scores are computed once and pinned, so both passes keep the same rows.
2. Pass 1 compresses the original cache and decodes it, to get the quantized keys the judge will see.
3. Per KV head, with AMV_Q repeat-prefill reference queries per layer (pooled over the GQA group):
     Y = softmax(Q K_full^T / sqrt d) V_full,  A = softmax(Q K_hat_S^T / sqrt d) over the kept rows (decoded keys),
     R = Y - A V0,  dV_b = (A_b^T A_b + lam I)^-1 A_b^T R,  lam = AMV_RIDGE * mean diag(A_b^T A_b),
   body rows only (sinks and tail unchanged), each row's correction capped at AMV_CAP * ||V0_i||.
4. Pass 2 compresses the cache with the corrected values through the unchanged v10 codec. Decompress is plain v10.
"""
import io, json, math, os, sys
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v10  # noqa: E402
import am  # noqa: E402

am.AM_Q = int(os.environ.get("AMV_Q", "4096"))
RIDGE = float(os.environ.get("AMV_RIDGE", "0.1"))
CAP = float(os.environ.get("AMV_CAP", "0.5"))
LOG = os.environ.get("AMV_LOG", "")
QCHUNK = int(os.environ.get("AMV_QCHUNK", "2048"))


class KVCompressor:
    def __init__(self, model, tokenizer):
        self.base = v10.KVCompressor(model, tokenizer)
        self.dec = v10.KVCompressor(model, tokenizer)
        self.model, self.tok = model, tokenizer
        self.query_window = getattr(self.base, "query_window", 64)

    def observe_prefill(self, *a):
        return self.base.observe_prefill(*a)

    @torch.no_grad()
    def compress(self, kv, queries, info):
        b = self.base
        if b.score != "kvzip+gm":
            raise ValueError("amv needs KVH_SCORE=kvzip+gm")
        n, H, d = kv[0][0].shape[2], kv[0][0].shape[1], kv[0][0].shape[3]
        nsink = min(v10.SINK, n)
        ntail = min(v10.TAIL, max(n - v10.SINK, 0))
        scores = b._recon_scores(kv, info)
        b._recon_scores = lambda kv_, info_: scores  # pin the selection for both passes
        try:
            c0 = b.compress(kv, queries, info)
            buf = io.BytesIO()
            torch.save(c0, buf)
            n0 = buf.tell()
            dec = self.dec.decompress(torch.load(io.BytesIO(buf.getvalue()), weights_only=False))
            del c0, buf
            Q = am.KVCompressor._ref_queries(self, kv, info)
            new, stats = [], [0.0, 0.0, 0]
            pos = torch.arange(n, device=kv[0][0].device)
            body_pos = (pos >= nsink) & (pos < n - ntail)
            for l, (k, v) in enumerate(kv):
                Kd, Md = dec[l][0][0], dec[l][2][0]  # [H, n, d], [H, n]
                assert Kd.shape[1] == n and Md.shape[1] == n, (Kd.shape, n)
                g = Q[l].shape[0] // H
                v2 = v.clone()
                for h in range(H):
                    kept = Md[h].nonzero().squeeze(1)
                    bcol = body_pos[kept].nonzero().squeeze(1)
                    if bcol.numel() == 0:
                        continue
                    qa = Q[l][h * g:(h + 1) * g].reshape(-1, d)
                    K, V = k[0, h].float(), v[0, h].float()
                    Ks, V0 = Kd[h, kept].float(), V[kept]
                    G = torch.zeros(bcol.numel(), bcol.numel(), device=K.device)
                    B = torch.zeros(bcol.numel(), d, device=K.device)
                    for c0 in range(0, qa.shape[0], QCHUNK):  # accumulate the normal equations over query chunks
                        q = qa[c0:c0 + QCHUNK].float()
                        Y = torch.softmax(q @ K.T / math.sqrt(d), -1) @ V
                        A = torch.softmax(q @ Ks.T / math.sqrt(d), -1)
                        R = Y - A @ V0
                        Ab = A[:, bcol]
                        G += Ab.T @ Ab
                        B += Ab.T @ R
                        del q, Y, A, R, Ab
                    G.diagonal().add_(RIDGE * G.diagonal().mean())
                    dV = torch.cholesky_solve(B, torch.linalg.cholesky(G))
                    v0b = V0[bcol]
                    s = (CAP * v0b.norm(dim=1) / (dV.norm(dim=1) + 1e-8)).clamp(max=1)
                    dV = dV * s[:, None]
                    v2[0, h, kept[bcol]] = (v0b + dV).to(v.dtype)
                    stats[0] += float((s < 1).float().sum()); stats[1] += float((dV.norm(dim=1) / (v0b.norm(dim=1) + 1e-8)).sum())
                    stats[2] += bcol.numel()
                    del G, B, dV
                new.append((k, v2))
            del Q, dec
            c1 = b.compress(new, queries, info)
        finally:
            del b._recon_scores
        if LOG:
            buf = io.BytesIO()
            torch.save(c1, buf)
            with open(LOG, "a") as fh:
                fh.write(json.dumps(dict(n=n, bytes0=n0, bytes1=buf.tell(), capped=stats[0] / max(stats[2], 1),
                                         rel=stats[1] / max(stats[2], 1), rows=stats[2])) + "\n")
        return c1

    def decompress(self, c):
        return self.base.decompress(c)
