import torch

from notes.lag_pq import channel, response, signs


def _gain(truth, decoded, shift):
    # A saturated maximum needs its competitors' log mass even if softmax rounds to one.
    log_r = decoded.log_softmax(-1)
    peak = log_r.argmax(-1, keepdim=True)
    rest = log_r.scatter(-1, peak, -torch.inf).logsumexp(-1, keepdim=True)
    other = torch.log1p(-log_r.exp().clamp_max(.5)).scatter_(-1, peak, rest)
    rows = slice(1, 1 + shift.size(-1))
    p = truth.softmax(-1)[..., rows]
    r, s = log_r[..., rows], other[..., rows]
    cost = torch.logaddexp(s, r + shift) - torch.logaddexp(s, r)
    return (p * shift - cost).sum(-2)


def _score(src, dst, queries, m, *, axis=False):
    x = dst[0, :, 1:m+1].float()
    error = src[0, :, 1:m+1].float() - x
    q = queries[0, :, -64:-16].float().reshape(8, 4 * 48, 128) * (128 ** -.5)
    n = src.size(2)
    pos = torch.arange(n - 64, n - 16, device=q.device).repeat(4)
    future = torch.arange(n, device=q.device) > pos[:, None]

    def logits(keys):
        return (q @ keys[0].float().mT).masked_fill_(future, -torch.inf)

    truth = logits(src)
    if axis:
        mass = truth.softmax(-1)[:, :, 1:m+1].sum(-1)
        direction = (q * mass[..., None]).sum(1)
        peak = direction.abs().amax(1, keepdim=True).clamp_min(1e-20)
        packed = channel.pack(direction / peak * (7 * channel.STEP))
        vector = channel.offsets(packed.cuda())[:, None]
        coeff = ((error * vector).sum(-1) / vector.square().sum(-1).clamp_min(1e-12)).half()
        change = coeff.float()[..., None] * vector
        payload = coeff, packed
    else:
        scale = error.abs().mean(-1, keepdim=True).half().float()
        change = torch.where(error >= 0, scale, -scale)
        payload = error
    rounded = (x + change).to(dst.dtype)
    return _gain(truth, logits(dst), q @ (rounded.float() - x).mT), payload


def _groups(labels):
    _, inverse, counts = torch.unique(labels[:-signs.DISTANT_TAIL], sorted=True,
                                      return_inverse=True, return_counts=True)
    return inverse, counts


def _value_score(src, dst, queries, order, inverse, counts):
    n = src[0].size(2)
    q = queries[0, :, -64:-16].float().reshape(8, 4 * 48, 128) * (128 ** -.5)
    pos = torch.arange(n - 64, n - 16, device=q.device).repeat(4)
    logits = q @ dst[0][0].float().mT
    probs = logits.masked_fill_(torch.arange(n, device=q.device) > pos[:, None], -torch.inf).softmax(-1)
    mass = probs[:, :, 1:1 + len(inverse)].sum(1)
    x = dst[1][0, :, 1:1 + len(inverse)].float()
    error = src[1][0, :, 1:1 + len(inverse)].float() - x
    mean = torch.segment_reduce(error.transpose(0, 1)[order], "mean", lengths=counts).transpose(0, 1)
    scale = mean.abs().mean(-1, keepdim=True).half().float()
    change = torch.where(mean >= 0, scale, -scale)[:, inverse]
    delta = (x + change).bfloat16().float() - x
    gain = (delta * (2 * error - delta)).sum(-1)
    both = torch.stack((gain, mass * gain), -1).transpose(0, 1)[order]
    raw, weighted = torch.segment_reduce(both, "sum", lengths=counts).transpose(0, 1).unbind(-1)
    return weighted.masked_fill((counts < 2) | (raw <= 0), 0), mean


def repair(kv, decoded, queries, packet, limit, stats, labels=None, *, axis=False):
    m = kv[0][0].size(2) - signs.DISTANT_TAIL - 1
    cost = 6 if axis else 22
    room = limit - response._size((packet, None)) - (len(kv) * 8 * 64 if axis else 0)
    if m <= 0 or room < cost:
        return packet
    triples = zip(kv, decoded, queries, strict=True)
    if labels is None:
        layers = [_score(src[0], dst[0], q, m, axis=axis) for src, dst, q in triples]
    else:
        inverse, counts = _groups(labels)
        order = inverse.argsort(stable=True).cuda()
        inverse, counts = inverse.cuda(), counts.cuda()
        layers = [_value_score(src, dst, q, order, inverse, counts) for src, dst, q in triples]
    gains, errors = zip(*layers)
    gains = torch.stack(gains).flatten()
    if not torch.isfinite(gains).all():
        raise ValueError("nonfinite distant repair gain")
    top = gains.argsort(descending=True, stable=True)[:room // cost]
    ids = top[gains[top] > 0]
    if not len(ids):
        return packet
    if axis:
        coeffs, directions = zip(*errors)
        values = torch.stack(coeffs).flatten()[ids].cpu()
        basis = torch.stack(directions)
        _, code = response._allocate((*packet, basis), ids.int().cpu(), values, limit)
    else:
        rows = torch.stack(errors).view(-1, 128)[ids]
        _, code = response._allocate(packet, ids.int().cpu(), signs.pack(rows), limit)
    if code is None:
        return packet
    count = len(code[0])
    stats.update(distant_rows=count, isolated_gain=float(gains[ids[:count]].sum()))
    if axis:
        stats.update(axis_bytes=basis.nbytes, axis_heads=len((code[0] // m).unique()))
        code = (*code, basis)
    if labels is not None:
        stats.update(covered_rows=int(counts[ids[:count] % len(counts)].sum()))
    result = (*packet, code)
    assert response._size(result) <= limit
    return result


def apply_values(decoded, code, labels):
    if not isinstance(code, tuple) or len(code) != 2:
        raise ValueError("invalid shared value packet")
    ids, payload = code
    inverse, counts = _groups(labels)
    width = len(counts)
    if (not isinstance(ids, torch.Tensor) or ids.device.type != "cpu" or ids.dtype != torch.int32
            or ids.ndim != 1 or not 0 < len(ids) <= len(decoded) * 8 * width
            or not ((ids >= 0) & (ids < len(decoded) * 8 * width)).all()
            or len(ids.unique()) != len(ids) or (counts[ids.long() % width] < 2).any()
            or not isinstance(payload, torch.Tensor) or payload.shape != (len(ids), 18)):
        raise ValueError("invalid shared value indices")
    values = signs.unpack(payload)
    table = torch.zeros(len(decoded) * 8 * width, dtype=torch.long)
    table[ids.long()] = torch.arange(1, len(ids) + 1)
    rows = table.view(len(decoded), 8, width).cuda()
    offsets = torch.cat((values.new_zeros(1, 128), values))
    inverse = inverse.cuda()
    for (_, v), layer in zip(decoded, rows, strict=True):
        v[0, :, 1:1 + len(inverse)] += offsets[layer[:, inverse]]
    return decoded


def check_axis():
    check()
    k = torch.zeros(1, 8, 322, 128, device="cuda", dtype=torch.bfloat16)
    target = k.clone()
    target[0, 3, 1], target[0, 6, 2] = 1, -1
    target[0, 4, 1, 64:] = 1
    q = [k.new_ones(1, 32, 64, 128)]
    q[0][:, 16:20, :, 64:] = 0
    src, dst = [(target, k)], [(k.clone(), k)]
    packet = (None, None)
    assert repair(src, dst, q, packet, 1, {}, axis=True) == packet
    stats = {}
    _, _, patch = repair(src, dst, q, packet, 8192, stats, axis=True)
    ids, coeff, basis = patch
    assert sorted(ids.tolist()) == [6, 13] and stats["axis_heads"] == 2
    assert stats["axis_bytes"] == 512 and stats["distant_rows"] == 2
    keys, values = signs.apply(dst, patch, distant_keys=True, axis=True)[0]
    target[0, 4, 1] = 0
    assert values is k and torch.equal(keys, target)
    assert repair(src, dst, q, packet, 8192, {}, axis=True) == packet
    for bad in ((ids, coeff * float("nan"), basis), (ids * 0, coeff, basis), (ids, coeff, basis[:, :7]),
                (ids, coeff, basis | 15), (ids + 16, coeff, basis)):
        try:
            signs.apply(dst, bad, distant_keys=True, axis=True)
        except ValueError:
            continue
        raise AssertionError("invalid key direction packet accepted")


def check_values():
    signs.check()
    labels = torch.zeros(322, dtype=torch.int16)
    labels[:3] = torch.tensor([2, -1, 2])
    k = torch.zeros(1, 8, 323, 128, dtype=torch.bfloat16, device="cuda")
    v = k.clone()
    v[0, 3, 1], v[0, 3, 2], v[0, 3, 3] = 1, 100, 3
    src, dst = [(k, v)], [(k, k.clone())]
    queries = [k.new_zeros(1, 32, 64, 128)]
    packet = (None, None)
    stats = {}
    assert repair(src, dst, queries, packet, 1, stats, labels) == packet
    _, _, code = repair(src, dst, queries, packet, 8192, stats, labels)
    assert code[0].tolist() == [7] and stats["covered_rows"] == 2
    expected = 4 * sum(1024 / t for t in range(260, 308))
    assert abs(stats["isolated_gain"] - expected) < 1e-4 * expected
    key, value = apply_values(dst, code, labels)[0]
    target = torch.zeros_like(v)
    target[0, 3, [1, 3]] = 2
    assert key is k and torch.equal(value, target)
    assert repair(src, dst, queries, packet, 8192, {}, labels) == packet
    ids, data = code
    for invalid in ((ids - 1, data), (ids + 9, data), (ids.repeat(2), data.repeat(2, 1))):
        try:
            apply_values(dst, invalid, labels)
        except ValueError:
            continue
        raise AssertionError("accepted invalid shared value repair")


def check():
    signs.check()
    logits = torch.tensor([[0., 100., 1., -torch.inf], [2., -1., 3., 1.]], device="cuda")
    target = logits.clone()
    target[:, 1] = 1
    delta = logits.new_tensor([[-99., 2.], [1., -3.]])

    def loss(z):
        return -(target.softmax(-1) * z.log_softmax(-1).masked_fill(z == -torch.inf, 0)).sum()

    direct = []
    for i in range(2):
        changed = logits.clone()
        changed[:, i+1] += delta[:, i]
        direct.append(loss(logits) - loss(changed))
    torch.testing.assert_close(_gain(target, logits, delta), torch.stack(direct), atol=2e-5, rtol=1e-5)
    x = torch.zeros(1, 8, 321, 128, dtype=torch.bfloat16, device="cuda")
    y = x.clone()
    y[0, 3, 1:3] = 1
    q = x.new_ones(1, 32, 64, 128)
    score, _ = _score(y, x, q, 1)
    y[:, :, -1] = 100
    torch.testing.assert_close(_score(y, x, q, 1)[0], score, rtol=0, atol=0)
    src, dst = [(y, x)], [(x.clone(), x)]
    packet = (None, None)
    assert score[3, 0] < 0 and repair(src, dst, [q], packet, 8192, {}) == packet
    y[0, 3, 2] = .5
    assert _score(y, x, q, 1)[0][3, 0] > 0
    assert repair(src, dst, [q], packet, 1, {}) == packet
    _, _, code = repair(src, dst, [q], packet, 8192, {})
    assert code[0].tolist() == [3]
    k, v = signs.apply(dst, code, distant_keys=True)[0]
    assert v is x and torch.equal(k[:, :, 1], y[:, :, 1]) and not k[:, :, 2:].any()
    try:
        signs.apply(dst, (code[0] + 5, code[1]), distant_keys=True)
    except ValueError:
        return
    raise AssertionError("accepted out-of-range distant repair")
