import torch

from notes.lag_pq import attention, response


PROFILES = {"exact_k": (0,), "exact_v": (1,), "exact_mix": (0, 1)}


def _scores(source, decoded, query, kinds):
    stop = source[0].size(2) - 64
    q = query[0, :, -64:-16].float().reshape(8, -1, 128) * (128 ** -.5)
    k, v = (x[0, :, :stop].float() for x in decoded)
    weights = (q @ k.mT).softmax(-1)
    score = k.new_zeros(2, 8, stop - 1)
    if 0 in kinds:
        dk = source[0][0, :, :stop].float() - k
        output = weights @ v
        zero = torch.zeros_like(v[0])
        for h in range(8):
            score[0, h] = -attention._gain(q[h], weights[h], v[h], output[h], dk[h], zero)[1:]
    if 1 in kinds:
        dv = source[1][0, :, 1:stop].float() - v[:, 1:]
        score[1] = weights[:, :, 1:].square().sum(1) * dv.square().sum(2)
    return score


def _select(source, decoded, queries, kinds, body, limit):
    scores = torch.stack([_scores(x, y, q, kinds)
                          for x, y, q in zip(source, decoded, queries, strict=True)]).flatten()
    if not torch.isfinite(scores).all():
        raise ValueError("nonfinite repair scores")
    room = max(0, limit - response._size((body, None)))
    top = scores.argsort(descending=True, stable=True)[:room // 260]
    chosen = top[scores[top] > 0]
    rows = torch.stack([x[0, :, 1:-64] for pair in source for x in pair]).view(-1, 128)
    return response._allocate(body, chosen.int().cpu(), rows[chosen].cpu(), limit)


def apply(decoded, code, kinds):
    if code is None:
        return decoded
    ids, vectors = code
    m = decoded[0][0].size(2) - 65
    if (m <= 0 or not isinstance(ids, torch.Tensor) or ids.device.type != "cpu"
            or ids.ndim != 1 or ids.dtype != torch.int32 or not 0 < len(ids) <= len(decoded) * 16 * m
            or not ((ids >= 0) & (ids < len(decoded) * 16 * m)).all()
            or not isinstance(vectors, torch.Tensor) or vectors.device.type != "cpu"
            or vectors.dtype != torch.bfloat16 or vectors.shape != (len(ids), 128)
            or not torch.isfinite(vectors).all()):
        raise ValueError("invalid exact repair packet")
    index, order = ids.long().sort()
    streams = index // (8 * m)
    if (index[1:] == index[:-1]).any() or (len(kinds) == 1 and not (streams % 2 == kinds[0]).all()):
        raise ValueError("duplicate repair or wrong stream")
    counts = torch.bincount(streams, minlength=len(decoded) * 2).tolist()
    tensors = (x for pair in decoded for x in pair)
    for tensor, slots, values in zip(tensors, index.cuda().split(counts), vectors[order].cuda().split(counts), strict=True):
        if len(slots):
            tensor[0, slots // m % 8, 1 + slots % m] = values
    return decoded


def factory(parent, name, cap):
    kinds = PROFILES[name]

    class Repairs(parent):
        def compress(self, kv, queries, info):
            body = super().compress(kv, queries, info)
            n = body[0][0]
            self.last_stats.update(repairs=0, keys_repaired=0)
            if n <= 65 or any(q.size(2) < 64 for q in queries):
                return body, None
            packet = _select(kv, super().decompress(body), queries, kinds, body, cap * n)
            if packet[1] is not None:
                ids = packet[1][0]
                keys = (ids // (8 * (n - 65)) % 2 == 0).sum()
                self.last_stats.update(repairs=len(ids), keys_repaired=int(keys))
            return packet

        def decompress(self, packet):
            body, code = packet
            return apply(super().decompress(body), code, kinds)

    return Repairs


def check():
    k = torch.zeros(1, 8, 68, 128, dtype=torch.bfloat16, device="cuda")
    v = k.clone()
    v[0, 6, 3, 0] = 1
    src = k.clone(), v.clone()
    src[0][0, 6, 3, 0] = 2
    src[1][0, 2, 1, 1] = 3
    q = k.new_zeros(1, 32, 64, 128)
    q[:, :, :, 0] = 8
    original = (k, v)
    scores = _scores(src, original, q, (0, 1))
    probes = q[0, :, :48].float().reshape(8, -1, 128) * (128 ** -.5)

    def read(key, val):
        return (probes @ key[0, :, :4].float().mT).softmax(-1) @ val[0, :, :4].float()

    baseline = read(k, v)
    for kind, pair in enumerate(((src[0], v), (k, src[1]))):
        torch.testing.assert_close(scores[kind].sum(), (read(*pair) - baseline).square().sum())
    for kinds in PROFILES.values():
        _, code = _select([original, src], [original, original], [q, q], kinds, None, 8192)
        assert len(code[0]) == len(kinds)
        decoded = [(k.clone(), v.clone()) for _ in range(2)]
        got = apply(decoded, code, kinds)
        for i in (0, 1):
            assert torch.equal(got[0][i], original[i])
            assert torch.equal(got[1][i], src[i] if i in kinds else original[i])
    ids, rows = code
    assert _select([src], [original], [q], (0, 1), None, response._size((None, None)))[1] is None
    for kinds, bad in (((0, 1), (ids * 0, rows)), ((0, 1), (ids + 96, rows)),
                       ((0, 1), (ids, rows.half())), ((0, 1), (ids, rows[:, 1:])),
                       ((0, 1), (ids, torch.full_like(rows, torch.nan))), ((0,), (ids, rows))):
        try:
            apply(decoded, bad, kinds)
        except ValueError:
            continue
        raise AssertionError("accepted invalid repair")
