"""Budget-preserving, question-independent window and semantic coverage masks."""
import torch
import torch.nn.functional as F


def boundaries(hidden):
    """Return a uniform partition and a shifted partition, both of the unforced positions."""
    x = hidden[0, 4:-128]
    n = len(x)
    count = max(1, (n + 256)//512)
    grid = [round(i*n/count) for i in range(count+1)]
    if count == 1:
        return grid, grid
    blocks = x[:n//32*32].reshape(-1, 32, x.shape[-1]).float().mean(1)
    similarity = F.cosine_similarity(blocks[1:], blocks[:-1], dim=-1)
    pos = torch.arange(1, len(blocks), device=x.device) * 32
    anchors = torch.tensor(grid[1:-1], device=x.device)
    allowed = (anchors[:, None] - pos[None, :]).abs() <= 128
    cut = pos[similarity[None, :].expand_as(allowed).masked_fill(~allowed, torch.inf).argmin(-1)]
    return grid, [0, *cut.tolist(), n]


def cover(scores, original, edges):
    """Replace the minimum number of original rows needed to attain each head's 30% reserve."""
    s = scores[..., 4:-128]
    body = original[..., 4:-128]
    n = s.shape[-1]
    assert edges[0] == 0 and edges[-1] == n
    budget = body.sum(-1, keepdim=True)
    reserve = budget * 3 // 10
    chosen = torch.zeros_like(body)
    for a, b in zip(edges, edges[1:]):
        assert a < b
        # Cumulative integer apportionment makes the allocations add up to reserve.
        floor = reserve * b // n - reserve * a // n
        # Prefer current members on a tie to avoid unnecessary swaps.
        current = body[..., a:b]
        priority = s[..., a:b].double() + current.double() * 1e-10
        order = priority.argsort(dim=-1, descending=True)
        take = torch.arange(b-a, device=s.device) < floor
        chosen[..., a:b].scatter_(-1, order, take)
    # Keep all possible original survivors. The original set contained budget positions.
    order = s.masked_fill(~body | chosen, -torch.inf).argsort(dim=-1, descending=True)
    fill = torch.arange(n, device=s.device) < budget - reserve
    chosen |= torch.zeros_like(chosen).scatter_(-1, order, fill)
    result = original.clone()
    result[..., 4:-128] = chosen
    return result


def misses(mask, edges):
    """Count empty regions for heads with enough reserve to represent all regions."""
    body = mask[..., 4:-128]
    # Require a mathematically possible floor of at least one slot in the shortest episode.
    eligible = (body.sum(-1)*3//10) * min(b-a for a, b in zip(edges, edges[1:])) >= body.shape[-1]
    holes = torch.stack([~body[..., a:b].any(-1) for a, b in zip(edges, edges[1:])])
    return int((holes & eligible).sum()), int(eligible.sum()) * (len(edges)-1)
