"""Real rows only. Each retained representative stands for one disjoint stratum."""
import torch


def partition(scores, keep, by_score):
    n = scores.shape[-1]
    index = torch.arange(n, device=keep.device)[None, :]
    forced = (index < 4) | (index >= n-128)
    body = keep & ~forced
    budget = body.sum(-1, keepdim=True)
    spare = budget//4
    order = scores.masked_fill(~body, -torch.inf).argsort(dim=-1, descending=True)
    protected = torch.zeros_like(keep).scatter_(-1, order, index < budget-spare) | forced
    # Candidates are all remaining body positions, including the non-core original selections.
    rank = scores if by_score else index.expand_as(scores).float()
    population = rank.masked_fill(protected, torch.inf).argsort(dim=-1, stable=True)
    count = (~protected).sum(-1, keepdim=True)
    begin = index * count // spare.clamp_min(1)
    end = (index+1) * count // spare.clamp_min(1)
    size = torch.where(index < spare, end-begin, 0)
    return protected, population, begin, size


def sample(parts, generator):
    protected, population, begin, size = parts
    u = torch.rand(size.shape, device=size.device, generator=generator, dtype=torch.float64)
    offset = torch.where(size > 0, begin + (size * u).long(), 0)
    chosen = population.gather(-1, offset)
    # Inactive columns all have size zero, including heads with no discretionary slot.
    return protected.long().scatter_add_(-1, chosen, size)
