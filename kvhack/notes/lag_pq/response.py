import io

import torch


PROFILES = {"from_v": (1,), "from_k": (0,), "either": (0, 1), "weighted": (0, 1)}


def _update(feature, value, factors):
    a, b = factors.float().unbind(-2)
    scalar = (feature.float() * a.unsqueeze(-2)).sum(-1, keepdim=True)
    return (value.float() + scalar * b.unsqueeze(-2)).to(value.dtype)


def _proposals(frozen, original, decoded, queries, sources, *, weighted=False):
    stop = original[0].size(2) - 64
    q = queries[0, :, -64:-16].float().reshape(8, 4 * 48, 128) * (128 ** -.5)

    def read(pair):
        k, v = (t[0, :, :stop].float() for t in pair)
        weights = (q @ k.mT).softmax(-1)
        return weights @ v, weights[:, :, 1:]

    target, _ = read(original)
    base, p = read(decoded)
    y = (target - base).view(8, 4, 48, 128)
    v = decoded[1][0, :, 1:stop]
    if weighted:
        mass = p.reshape(8, 4, 48, -1)[:, :, :32].sum((1, 2)).unsqueeze(-1)
        scale = mass.sqrt()
        residual = original[1][0, :, 1:stop].float() - v.float()
        target_fit = residual * scale
    else:
        target_fit = y[:, :, :32].reshape(8, -1, 128)
    proposals = []
    for source in sources:
        feature = decoded[source][0, :, 1:stop]
        if weighted:
            x = feature.float() * scale
        else:
            x = (p @ feature.float()).view_as(y)[:, :, :32].reshape(8, -1, 128)
        a, b = frozen.KVCompressor.fit(x, target_fit, 1)
        factors = torch.stack((a.squeeze(-1), b.squeeze(1)), 1)
        delta = _update(feature, v, factors).float() - v.float()
        change = (p @ delta).view_as(y)
        gain = (change * (2 * y - change)).sum((1, 3))
        fit, valid = gain[:, :32].sum(1), gain[:, 32:].sum(1)
        score = torch.minimum(fit * .5, valid)
        if weighted:
            reduction = (mass * delta * (2 * residual - delta)).sum((1, 2))
            score = torch.where(reduction > 0, score, 0.)
        proposals.append((score, factors))
    gains, factors = (torch.stack(parts, 1) for parts in zip(*proposals, strict=True))
    best, choice = gains.max(1)
    kind = choice if len(sources) == 2 else torch.full_like(choice, sources[0])
    return best, kind, factors[torch.arange(8, device=q.device), choice]


def _size(packet):
    buf = io.BytesIO()
    torch.save(packet, buf)
    return buf.tell()


def _allocate(body, ids, factors, limit):
    def pack(count):
        if not count:
            return body, None
        return body, (ids[:count].clone(), factors[:count].clone())

    lo, hi = 0, len(ids)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _size(pack(mid)) <= limit:
            lo = mid
        else:
            hi = mid - 1
    return pack(lo)


def apply(decoded, code, sources):
    if code is None:
        return decoded
    ids, factors = code
    if (decoded[0][0].size(2) <= 65 or ids.ndim != 1 or ids.dtype != torch.int16 or not 0 < len(ids) <= 288
            or factors.shape != (len(ids), 2, 128) or factors.dtype != torch.float16
            or not torch.isfinite(factors).all() or not ((ids >= 0) & (ids < 576)).all()
            or len((ids // 2).unique()) != len(ids)):
        raise ValueError("invalid response factors")
    indices = ids.tolist()
    if any(i % 2 not in sources for i in indices):
        raise ValueError("unexpected response feature")
    for index, row in zip(indices, factors.cuda(), strict=True):
        layer, head = divmod(index // 2, 8)
        feature = decoded[layer][index % 2][0, head, 1:-64]
        value = decoded[layer][1][0, head, 1:-64]
        value.copy_(_update(feature, value, row))
    return decoded


def factory(frozen, calibrated, name, cap):
    sources = PROFILES[name]

    class Response(calibrated):
        def compress(self, kv, queries, info):
            body = super().compress(kv, queries, info)
            n = body[0][0]
            self.last_stats.update(maps=0, key_maps=0)
            if n <= 65 or any(q.size(2) < 64 for q in queries):
                return body, None
            decoded = super().decompress(body)
            rows = [_proposals(frozen, x, y, q, sources, weighted=name == "weighted")
                    for x, y, q in zip(kv, decoded, queries, strict=True)]
            score, kind, factors = (torch.cat(parts) for parts in zip(*rows, strict=True))
            order = score.argsort(descending=True, stable=True)
            keep = order[score[order] > 0]
            ids = (2 * keep + kind[keep]).short().cpu()
            packet = _allocate(body, ids, factors[keep].cpu(), cap * n)
            if packet[1] is not None:
                selected = packet[1][0]
                self.last_stats.update(maps=len(selected), key_maps=int((selected % 2 == 0).sum()))
            return packet

        def decompress(self, packet):
            body, code = packet
            return apply(super().decompress(body), code, sources)

    return Response


def check(frozen):
    k = torch.zeros(1, 8, 68, 128, dtype=torch.bfloat16, device="cuda")
    v = torch.zeros_like(k)
    k[:, :, 1:, 0] = 1
    v[:, :, 1:, 1] = 1
    q = k.new_zeros(1, 32, 64, 128)
    original = k, 1.25 * v
    for source, weighted in ((0, False), (1, False), (0, True), (1, True)):
        score, kind, factors = _proposals(frozen, original, (k, v), q, (source,), weighted=weighted)
        assert (score > 0).all() and (kind == source).all()
        ids = (2 * torch.arange(8, dtype=torch.int16) + source)
        wire = factors.cpu()
        limit = _size((None, (ids[:2].clone(), wire[:2].clone())))
        packet = _allocate(None, ids, wire, limit)
        assert len(packet[1][0]) == 2 and _size(packet) == limit
        assert _allocate(None, ids, wire, _size((None, None))) == (None, None)
        before = (original[1] - v).float().square().sum()
        got = apply([(k.clone(), v.clone())], packet[1], (source,))[0]
        assert torch.equal(got[0], k) and torch.equal(got[1][:, :, 0], v[:, :, 0])
        assert torch.equal(got[1][:, :, -64:], v[:, :, -64:])
        assert torch.equal(got[1][:, 2:], v[:, 2:]) and (original[1] - got[1]).float().square().sum() < before
        for bad in ((ids * 0, wire), (ids, wire[:, :, :-1]), (ids, torch.full_like(wire, torch.nan))):
            try:
                apply([(k, v)], bad, (0, 1))
            except ValueError:
                continue
            raise AssertionError("invalid map accepted")
    score, _, _ = _proposals(frozen, (k, v), (k, v), q, (0, 1))
    assert not (score > 0).any()

    # Equal and opposite residuals cancel unless the fit uses each head's attention mass.
    k[:, :, 2, 0], k[:, :, 3, 0] = -1, 0
    target = v.clone()
    target[:, :, 1, 1], target[:, :, 2, 1] = 1.25, .75
    q[..., 0] = 32
    q.view(8, 4, 64, 128)[1::2, :, :, 0] = -32
    score, _, fitted = _proposals(frozen, (k, target), (k, v), q, (1,), weighted=True)
    change = _update(v[0, :, 1:4], v[0, :, 1:4], fitted)[:, 0, 1] - 1
    assert (score > 0).all() and (change[::2] > 0).all() and (change[1::2] < 0).all()
    q[:, :, 32:48].neg_()
    score, _, again = _proposals(frozen, (k, target), (k, v), q, (1,), weighted=True)
    assert (score < 0).all() and torch.equal(again, fitted)
