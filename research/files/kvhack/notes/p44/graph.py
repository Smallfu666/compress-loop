import torch
import torch.nn.functional as F

SINK = 4


def _graph_score(q, k, steps):
    heads, n, d = k.shape
    groups = q.shape[0] // heads
    width = 64
    blocks = (n + width - 1) // width
    ends = ((torch.arange(blocks, device=k.device) + 1) * width - 1).clamp_max(n - 1)
    x = q.reshape(heads, groups, n, d)[:, :, ends]
    # Only allocate a sampled [head, query group, block, token] slice at once.
    # Keep within-block probabilities, exclude sinks which are always protected.
    col = torch.arange(n, device=k.device)
    attention = torch.empty((heads, blocks, n), dtype=torch.float32, device=k.device)
    for start in range(0, blocks, 32):
        batch = x[:, :, start:start+32]
        rows = batch.shape[2]
        scores = torch.bmm(batch.flatten(1, 2), k.mT).float().mul_(d ** -.5)
        scores = scores.reshape(heads, groups, rows, n)
        valid = (col[None] >= SINK) & (col[None] <= ends[start:start+rows, None])
        weights = scores.masked_fill_(~valid[None, None], -torch.inf).softmax(-1)
        attention[:, start:start+rows] = weights.mean(1)
    # Each edge touches one earlier block or remains within its own block.
    transition = F.pad(attention, (0, blocks * width - n)).reshape(heads, blocks, blocks, width).sum(-1)
    prior = attention.new_full((heads, 1, blocks), 1. / blocks)
    rank = prior
    for _ in range(steps):
        rank = .15 * prior + .85 * torch.bmm(rank, transition)
    mass = torch.bmm(rank, attention).squeeze(1)
    if not torch.allclose(mass.sum(-1), torch.ones_like(mass[:, 0]), atol=2e-5, rtol=0):
        raise ValueError("invalid transition mass")
    return mass


