"""Fit sparse V signs in the output projection metric, without sampling attention."""

import torch

from notes.lag_pq import omitted_side, response, signs


def _gram(weight):
    blocks = weight.double().reshape(-1, 8, 4, 128).transpose(0, 1).reshape(8, -1, 128)
    return blocks.transpose(1, 2) @ blocks


def _layer(src, dst, weight):
    gram = _gram(weight)
    old = dst[0, :, 1:-64].float()
    error = src[0, :, 1:-64].double() - old.double()
    direction = torch.where(error >= 0, 1., -1.).double()
    projected = direction @ gram
    denom = (projected * direction).sum(-1)
    t = ((projected * error).sum(-1) / denom.masked_fill(denom <= 0, 1)).half()
    t = t.masked_fill((denom <= 0) | ~torch.isfinite(t), 0)
    direction = torch.where(t[..., None] < 0, -direction, direction)
    scale = t.abs()
    new = (old + direction.float() * scale[..., None].float()).bfloat16()
    change = new.double() - old.double()
    gain = ((change @ gram) * (2 * error - change)).sum(-1)
    before = ((error @ gram) * error).sum(-1)
    residual = error - change
    after = ((residual @ gram) * residual).sum(-1)
    valid = torch.isfinite(gain) & (gain > 0) & (after < before) & (scale > 0)
    return gain.masked_fill(~valid, 0), direction.to(torch.int8), scale, before.sum()


def _repair(kv, decoded, weights, packet, limit, stats):
    stats.update(projected_rows=0, projected_energy=0., projected_gain=0.)
    room = limit - stats["inner_bytes"]
    if room < 22 or kv[0][1].size(2) <= 65:
        return packet
    layers = [_layer(v, w, weight) for (_, v), (_, w), weight in zip(kv, decoded, weights, strict=True)]
    gains, directions, scales, energies = zip(*layers, strict=True)
    stats["projected_energy"] = float(torch.stack(energies).sum())
    gain = torch.stack(gains).flatten()
    top = gain.argsort(descending=True, stable=True)[:room // 22]
    ids = top[gain[top] > 0]
    if not len(ids):
        return packet
    rows = torch.stack(directions).view(-1, 128)[ids].float()
    data = signs.pack(rows)
    data[:, :2] = torch.stack(scales).flatten()[ids].cpu().view(-1, 1).view(torch.uint8)
    result = omitted_side._allocate(packet, ids.int().cpu(), data, limit)
    if len(result) == 3:
        count = len(result[2][0])
        stats.update(projected_rows=count, projected_gain=float(gain[ids[:count]].sum()))
    return result


def factory(aligned, cap, model):
    class ProjectedValue(aligned):
        @torch.no_grad()
        def compress(self, kv, queries, info):
            packet = super().compress(kv, queries, info)
            decoded = super().decompress(packet)
            weights = (layer.self_attn.o_proj.weight for layer in model.model.layers)
            return _repair(kv, decoded, weights, packet, cap * kv[0][0].size(2), self.last_stats)

        def decompress(self, packet):
            if len(packet) == 3:
                return signs.apply(super().decompress(packet[:2]), packet[2], require_change=True)
            return super().decompress(packet)

    return ProjectedValue


def check():
    signs.check()
    weight = torch.zeros(2, 8, 4, 128, device="cuda")
    weight[0, 3, 0, :2] = weight.new_tensor([1., -2.])
    weight[1, 3, 1, 0] = .5
    blocks = weight[:, 3].double().transpose(0, 1)
    gram = _gram(weight.flatten(1))
    assert torch.equal(gram[3], sum(w.T @ w for w in blocks))
    x = torch.zeros(1, 8, 67, 128, device="cuda", dtype=torch.bfloat16)
    v = x.clone()
    v[0, 3, 1:3, :2] = v.new_tensor([4., 1.])
    packet = (torch.ones(1), None)
    stats = dict(inner_bytes=response._size(packet))

    def repair(w, limit):
        return _repair([(x, v)], [(x, x)], [w.flatten(1)], packet, limit, stats)

    assert repair(weight, stats["inner_bytes"]) is packet
    assert repair(weight * 0, 10000) is packet
    full = repair(weight, 10000)
    ids, data = full[2]
    assert ids.tolist() == [6, 7] and stats["projected_rows"] == 2
    assert torch.equal(signs.unpack(data), torch.full_like(v[0, 3, 1:3], -.8, dtype=torch.float16).float())
    _, updated = signs.apply([(x, x.clone())], full[2], require_change=True)[0]

    def energy(tensor):
        return sum((tensor[0, 3].double() @ w.T).square().sum() for w in blocks)

    torch.testing.assert_close(float(energy(v) - energy(v.double() - updated.double())), stats["projected_gain"])
    smaller = repair(weight, response._size(full) - 1)
    assert smaller is packet or smaller[2][0].tolist() == [6]
    bad = data.clone()
    bad[0, 1] = 0xFC
    for code, base in ((None, x), ((ids[:0], data[:0]), x), ((ids * 0, data), x),
                       ((ids + 16, data), x), ((ids, data * 0), x), ((ids, bad), x),
                       ((ids, data[:, :-1]), x), (full[2], torch.full_like(x, 1024))):
        try:
            signs.apply([(x, base.clone())], code, require_change=True)
        except ValueError:
            continue
        raise AssertionError("accepted invalid projected value patch")
