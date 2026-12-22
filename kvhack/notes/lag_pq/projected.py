import torch

from solutions import identity


WIDTH = {"out16": 16, "out48": 48, "out96": 96}
CONTROLS = ("top29", "bottom144")


def metric(p, weights, errors):
    groups, heads, queries, _ = p.shape
    a = p.flatten(2)
    overlap = (a @ a.mT) / queries
    mixed = (overlap @ weights.flatten(2)).view_as(weights)
    w = weights.transpose(1, 2).flatten(2)
    g = w @ mixed.transpose(1, 2).flatten(2).mT
    c = errors.mT @ errors / errors.size(1)
    read = (p.flatten(1, 2) @ errors).view(groups, heads, queries, -1)
    projected = read.transpose(1, 2).flatten(2) @ weights.flatten(1, 2)
    return c, g, projected.square().sum((1, 2)) / queries


def statistics(model, source, decoded, queries):
    layers = []
    for i, ((_, v), (k, restored), q) in enumerate(zip(source, decoded, queries, strict=True)):
        q = q[0, :, -64:].float().reshape(8, 4 * 64, 128) * (128 ** -.5)
        p = (q @ k[0, :, :-64].float().mT).softmax(-1)
        p = p.view(8, 4, 64, -1)[..., 1:]
        e = v[0, :, 1:-64].float() - restored[0, :, 1:-64].float()
        weights = model.model.layers[i].self_attn.o_proj.weight
        assert weights.shape == (4096, 4096)
        layers.append(metric(p, weights.T.float().reshape(8, 4, 128, 4096), e))
    return tuple(torch.cat(parts) for parts in zip(*layers, strict=True))


def directions(c, g):
    c = c.clone()
    diag = c.diagonal(dim1=-2, dim2=-1)
    diag.add_(diag.mean(1, keepdim=True).clamp_min(1e-10) * 1e-4)
    lower = torch.linalg.cholesky(c)
    core = lower.mT @ g @ lower
    scores, u = torch.linalg.eigh((core + core.mT) * .5)
    analysis = torch.linalg.solve_triangular(lower.mT, u, upper=True)
    return scores, analysis.mT, (lower @ u).mT


def fit(stats):
    c, g, actual = (torch.stack(parts).mean(0) for parts in zip(*stats, strict=True))
    predicted = (c * g.mT).sum((1, 2))
    order = predicted.argsort(descending=True, stable=True)
    score, a, b = directions(c, g)
    ids = score.flatten().topk(max(WIDTH.values())).indices
    heads, col = ids // 128, ids % 128
    asset = heads.cpu(), a[heads, col].cpu(), b[heads, col].cpu(), order.cpu()
    info = dict(heads=int(heads.unique().numel()), energy=float(score[heads, col].sum() / score.sum()),
                predicted_top=float(predicted[order[:29]].sum() / predicted.sum()),
                actual_top=float(actual[order[:29]].sum() / actual.sum()),
                actual_bottom=float(actual[order[-144:]].sum() / actual.sum()))
    return asset, info


def load(asset):
    heads, analysis, synthesis, order = asset
    rank = max(WIDTH.values())
    if (heads.shape != (rank,) or heads.dtype != torch.long or not ((0 <= heads) & (heads < 288)).all()
            or order.shape != (288,) or order.dtype != torch.long or sorted(order.tolist()) != list(range(288))):
        raise ValueError("invalid projected head index")

    def expand(x):
        if x.shape != (rank, 128) or x.dtype != torch.float32 or not torch.isfinite(x).all():
            raise ValueError("invalid projected basis")
        full = torch.zeros(rank, 288, 128, device="cuda", dtype=x.dtype)
        full[torch.arange(rank, device="cuda"), heads.cuda()] = x.cuda()
        return full.flatten(1)

    return expand(analysis), expand(synthesis), None, None


class Control(identity.KVCompressor):
    def __init__(self, name, anchor, order):
        if name not in CONTROLS:
            raise ValueError("invalid restoration control")
        self.enc, self.dec = anchor
        selected = order[:29] if name == "top29" else order[-144:]
        mask = torch.zeros(288, dtype=torch.bool)
        mask[selected] = True
        self.mask = mask.reshape(36, 1, 8, 1, 1).cuda()

    def compress(self, kv, queries, info):
        coded = self.dec.decompress(self.enc.compress(kv, queries, info))
        return [(k.contiguous(), torch.where(mask, original, v).contiguous())
                for (k, v), (_, original), mask in zip(coded, kv, self.mask, strict=True)]


def check():
    p = torch.rand(2, 4, 3, 7, device="cuda") / 7
    w = torch.randn(2, 4, 5, 8, device="cuda")
    e = torch.randn(2, 7, 5, device="cuda")
    c, g, actual = metric(p, w, e)
    projected = torch.einsum("ghqt,gtd,ghdo->gqto", p, e, w)
    torch.testing.assert_close(actual, projected.sum(2).square().sum((1, 2)) / 3)
    torch.testing.assert_close((c * g.mT).sum((1, 2)),
                               torch.einsum("ghqt,gsd,ghdo->gqtso", p, e, w).square().sum((1, 2, 3, 4)) / 21)
    scores, a, b = directions(c, g)
    assert (scores[:, 1:] >= scores[:, :-1]).all()
    torch.testing.assert_close((e @ a.mT) @ b, e, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close((b @ g @ b.mT).diagonal(dim1=-2, dim2=-1), scores, atol=1e-4, rtol=1e-4)
