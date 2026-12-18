"""AR(2) innovations of deviations from a decoded cache, coded by online SVD."""
import torch

from solutions import v17_pca_allpos as p1


def _predictors(u, depth):
    # Infer common PCA coordinates from two layers, damping weakly observed modes.
    b = u[:, :64].reshape(depth, -1, min(64, u.shape[1])).contiguous()
    gram = b.mT @ b
    joint = gram[:-2] + gram[1:-1]
    joint.diagonal(dim1=-2, dim2=-1).add_(0.05)
    return b, 0.75 * torch.linalg.solve(joint, b[2:].mT)


@torch.no_grad()
def encode(kv, base, pca, rank, *, forecast=True):
    if rank < 1:
        raise ValueError("correction rank must be positive")
    dev = kv[0][0].device
    _, _, n, d = kv[0][0].shape
    cos, sin = p1.rope_cos_sin(n, d, dev)
    wire = []
    with torch.random.fork_rng():
        torch.manual_seed(0)
        for m, mat in enumerate(pca._mats(dev)):
            layers, j = pca.blocks[m // 2], m % 2
            u = mat["U"]
            x = u.new_empty((len(layers), n - 1, u.shape[0] // len(layers)))
            for i, layer in enumerate(layers):
                # The offset cancels, and inverse RoPE is linear.
                delta = (kv[layer][j][0, :, 1:].float() - base[layer][j][0, :, 1:]).transpose(0, 1)
                if j == 0:
                    delta = p1.rope(delta, cos[1:], sin[1:], inverse=True)
                x[i] = delta.flatten(1)
            x.div_(mat["scale"].view(len(layers), 1, -1))
            if forecast:
                b, right = _predictors(u, len(layers))
                z = x[:-1] @ b[:-1]
                x[2:].baddbmm_(z[:-1] + z[1:], right, alpha=-1)
                del z
            codes = x.transpose(0, 1).flatten(1) @ u
            del x
            k = min(rank, *codes.shape)
            left, s, v = torch.svd_lowrank(codes, q=min(k + 8, *codes.shape), niter=2)
            wire.append(((left[:, :k] * s[:k]).half().cpu(), v[:, :k].T.contiguous().half().cpu()))
    return wire


@torch.no_grad()
def decode(base, pca, wire, *, forecast=True):
    dev = base[0][0].device
    _, heads, n, d = base[0][0].shape
    cos, sin = p1.rope_cos_sin(n, d, dev)
    out = [(k.clone(), v.clone()) for k, v in base]
    for m, mat in enumerate(pca._mats(dev)):
        layers, j = pca.blocks[m // 2], m % 2
        u = mat["U"]
        left, vt = (t.to(dev, dtype=torch.float32) for t in wire[m])
        # Linear recurrence commutes with left multiplication, so synthesize only k rows.
        x = (vt @ u.T).view(len(vt), len(layers), -1)
        scale = mat["scale"].view(len(layers), -1)
        if forecast:
            b, right = _predictors(u, len(layers))
            history = []
        for i, layer in enumerate(layers):
            row = x[:, i]
            if forecast:
                if i >= 2:
                    row.addmm_(history[-2] + history[-1], right[i - 2])
                history.append(row @ b[i])
            delta = ((left @ row) * scale[i]).view(n - 1, heads, d)
            if j == 0:
                delta = p1.rope(delta, cos[1:], sin[1:])
            out[layer][j][0, :, 1:].add_(delta.transpose(0, 1))
    return out
