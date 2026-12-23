import torch

from notes.lag_pq import entropy, moments, pq, predictor, value


PROFILES = {
    "scalar": (244, False, 1),
    "query": (244, True, 1),
    "side2": (244, True, 2),
    "wide": (344, True, 2),
}
DEFAULT_PROFILES = tuple(PROFILES)
ATTENTION = {"blend": 0.25, "output": 0.90}
JOINT = ("blend", "anchor", "feedback", "coupled")
ATTENTION.update(dict.fromkeys(JOINT[1:], ATTENTION["blend"]))
ATTENTION.update(dict.fromkeys(moments.KINDS, ATTENTION["blend"]))
ATTENTION.update(dict.fromkeys(value.WIDTH, ATTENTION["blend"]))
ATTENTION.update(dict.fromkeys(predictor.PROFILES, ATTENTION["blend"]))
INDEPENDENT = ("marginal", *ATTENTION)
for profile in INDEPENDENT:
    PROFILES[profile] = PROFILES["query"]
CORRECTIONS = ("regression", "energy", "probe", "combined")
PROBES = ("probe", "combined")
VALUE_FITS = ("row_refit", "pq_seed", "matched", "matched_refit")


def synthesis_weights(x, restored, weights, name):
    norm = restored.square().sum(0)
    denom = norm.clamp_min(1e-12)
    if name == "energy":
        gain = (x.square().sum(0) / denom).sqrt()
    else:
        gain = (x * restored).sum(0) / denom
    gain = torch.where(norm > 0, gain.clamp(0.625, 1.375), 1.0)
    return (weights.float() / gain).half()


def importance(blocks, queries):
    weights = []
    for i, (_, scale, basis, *_) in enumerate(blocks):
        q = torch.stack(queries[i * 18:(i + 1) * 18]).float().reshape(18, 8, -1, 2, 64)
        energy = q.square().mean((2, 3)).repeat(1, 1, 2).flatten()
        weights.append(basis.square() @ (energy * scale.flatten().square()))
    weights = torch.cat(weights)
    return (weights / weights.mean().clamp_min(1e-8)).sqrt().clamp(0.5, 2).half()


def key_packet(codes, blocks, queries, name, *, saved):
    cap, weighted, minimum = PROFILES["query" if name in CORRECTIONS else name]
    x = torch.cat([k for k, _, _ in codes], 1)
    m = len(x)
    weights = importance(blocks, queries) if weighted else x.new_ones(2048, dtype=torch.float16)
    room = cap * (m + 1) - 168000 - 40 * m - (m + 3) // 4 + saved
    budget = max(8192 + 16 * m, room - minimum * m * 24)
    packet, delta, restored = entropy.encode(x * weights, budget)
    if name in ("regression", "energy", "combined"):
        weights = synthesis_weights(x * weights, restored, weights, name)
    k = (restored / weights).view(m, 2, 1024)
    groups = max(m, min(4 * m, (room - entropy.size(packet)) // 24))
    return k, weights, packet, delta, groups


def encode(codes, blocks, queries, books, name, *, saved=0, refit=False, stats=None):
    k, weights, packet, delta, groups = key_packet(codes, blocks, queries, name, saved=saved)
    ids, scale, _ = pq._values(pq._innovations(codes, k), books[2], refit=refit, stats=stats)
    return (ids.contiguous().cpu(), (scale.cpu(), weights.cpu(), packet, delta)), groups


def decode(ids, extra, books):
    scale, weights, packet, delta = extra
    m = len(ids)
    if (ids.shape != (m, 32) or ids.dtype != torch.uint8
            or weights.shape != (2048,) or weights.dtype != torch.float16
            or scale.shape != (m,) or scale.dtype != torch.float16
            or not ((weights >= 0.25) & (weights <= 4)).all()
            or not torch.isfinite(scale).all() or not (scale > 0).all()):
        raise ValueError("invalid entropy packet")
    k = entropy.decode(packet, delta, m) / weights.cuda()
    v = pq._lookup(ids.cuda(), books[2].cuda().float()) * scale.cuda().float()[:, None, None]
    return torch.cat((k.view(m, 2, 1024), v), 2).flatten(1)
