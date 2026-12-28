import torch

from notes.lag_pq import disjoint_side, omitted_side as side, response


def _fit(h, gram):
    axes = h.new_zeros(5, 96)
    values, vectors = torch.linalg.eigh(gram)
    keep = values > values[-1].clamp_min(0) * 1e-6
    if keep.any():
        whitening = vectors[:, keep] * values[keep].rsqrt()
        y = h @ whitening
        energy, u = torch.linalg.eigh(y.T @ y)
        u = u[:, -5:]
        scores = (y @ u).abs().sort(dim=0, descending=True).values.cumsum(0)
        count = torch.arange(1, len(h) + 1, device=h.device)[:, None]
        best = (scores.square() / count).argmax(dim=0, keepdim=True)
        amplitude = scores.gather(0, best) / (best + 1)
        axes[:u.size(1)] = (whitening @ (u * amplitude * (energy[-5:] > 0))).T
    scale = (axes.abs().amax(1) / 127).half()
    valid = scale.isfinite() & (scale > 0)
    scale = scale.masked_fill(~valid, 1)
    q = (axes.masked_fill(~valid[:, None], 0) / scale[:, None]).round().clamp(-127, 127)
    return q.to(torch.int8), scale


def _book(q, scale):
    ids = torch.arange(243, device=q.device)[:, None]
    z = ids // (3 ** torch.arange(5, device=q.device)) % 3
    return torch.where(z == 2, -1, z).double() @ (q.double() * scale[:, None])


def _project(frozen, rot, entries, original, cache, rows):
    h = torch.empty(len(rows), 96, device=rows.device, dtype=torch.float64)
    gram = h.new_zeros(96, 96)
    for key, cols, matrix in entries:
        error = side._middle(original, key)[rows].double() - side._middle(cache, key)[rows].double()
        if not key[1]:
            error = frozen.rope(error[:, None], *rot, inverse=True)[:, 0]
        h[:, cols] = error @ matrix.double().T
        gram[cols, cols] = matrix.double() @ matrix.double().T
    return h, gram


def _updates(frozen, rot, entries, cache, rows, book, codes):
    # Keep identical matmul shapes on both ends, even for rejected rows.
    coeff = book[codes.long()].float()
    for entry in entries:
        key = entry[0]
        dst = side._middle(cache, key)
        value = (dst[rows].float() + side._direction(frozen, rot, coeff, entry)).bfloat16()
        yield key, dst, value


def _unpack(groups, patch, m):
    if (not isinstance(patch, tuple) or len(patch) != 5 or
            any(not isinstance(t, torch.Tensor) or t.device.type != "cpu" or not t.is_contiguous() for t in patch)):
        raise ValueError("invalid residual byte packet")
    bitmap, data, codes, q, scale = patch
    if (bitmap.dtype != torch.uint8 or q.dtype != torch.int8 or q.shape != (4, 5, 96)
            or scale.dtype != torch.float16 or scale.shape != (4, 5) or not (scale.isfinite() & (scale > 0)).all()
            or (q == -128).any()):
        raise ValueError("invalid residual dictionary")
    ids = disjoint_side.unpack(bitmap, groups, m)
    if (not len(ids) or (ids[1:] // 4 == ids[:-1] // 4).any() or codes.shape != ids.shape
            or codes.dtype != torch.uint8 or (codes >= 243).any() or data.shape != (len(ids), 14)
            or data.dtype != torch.uint8):
        raise ValueError("invalid residual rows")
    for g in range(4):
        if not (ids % 4 == g).any() and (q[g].any() or (scale[g] != 1).any()):
            raise ValueError("dictionary for absent group")
    return ids, data


def apply(frozen, basis, cache, mask, patch):
    n = cache[0][0].size(2)
    groups = side._groups(basis)
    ids, data = _unpack(groups, patch, n - 65)
    side.apply(frozen, basis, cache, mask, (ids, data))
    codes, q, scale = (x.cuda() for x in patch[2:])
    rotation = side._rotation(frozen, n)
    for g, entries in enumerate(groups):
        take = ids % 4 == g
        if not take.any():
            continue
        rows = (ids[take].long() // 4).cuda()
        rot = tuple(x[rows] for x in rotation)
        chosen = codes[take.cuda()]
        active = chosen != 0
        for _, dst, new in _updates(frozen, rot, entries, cache, rows, _book(q[g], scale[g]), chosen):
            if not new.isfinite().all():
                raise ValueError("nonfinite residual update")
            dst[rows[active]] = new[active]
    return cache


def extend(frozen, basis, original, cache, first, limit, stats):
    size, digest = disjoint_side._fingerprint(first)
    stats.update(first_wire=size, first_sha256=digest, packed_sha256=digest, refined=0, rejected=0, byte_gain=0.)
    if len(first) == 2:
        return first
    m = cache[0][0].size(2) - 65
    ids, data = first[2]
    selected = torch.zeros(m, 4, dtype=torch.bool)
    selected.view(-1)[ids.long()] = True
    bitmap = disjoint_side._pack(selected)
    order = ids.argsort()
    ids, data = ids[order], data[order]
    codes = torch.zeros_like(ids, dtype=torch.uint8)
    q = torch.zeros(4, 5, 96, dtype=torch.int8)
    scale = torch.ones(4, 5, dtype=torch.float16)
    patch = bitmap, data, codes, q, scale
    result = (*first[:2], patch)
    if response._size(result) > min(limit, size):
        return first
    groups = side._groups(basis)
    if not torch.equal(_unpack(groups, patch, m)[0], ids):
        raise ValueError("changed omitted-group selection")
    side.apply(frozen, basis, cache, first[0][1][0], first[2])
    rotation = side._rotation(frozen, m + 65)
    total, rejected = 0., 0
    for g, entries in enumerate(groups):
        take = ids % 4 == g
        if not take.any():
            continue
        rows = (ids[take].long() // 4).cuda()
        rot = tuple(x[rows] for x in rotation)
        h, gram = _project(frozen, rot, entries, original, cache, rows)
        q[g], scale[g] = _fit(h, gram)
        book = _book(q[g].cuda(), scale[g].cuda())
        score = 2 * (h @ book.T) - ((book @ gram) * book).sum(1)
        chosen = score.argmax(1)
        gain = h.new_zeros(len(rows))
        for key, dst, new in _updates(frozen, rot, entries, cache, rows, book, chosen):
            old = dst[rows].double()
            delta = new.double() - old
            gain += (delta * (2 * (side._middle(original, key)[rows].double() - old) - delta)).sum(1)
        if not gain.isfinite().all() or not score.isfinite().all():
            raise ValueError("nonfinite residual score")
        keep = (gain > 0) & (chosen != 0)
        codes[take] = chosen.masked_fill(~keep, 0).byte().cpu()
        total += float(gain[keep].sum())
        rejected += int(((chosen != 0) & ~keep).sum())
    stats["rejected"] = rejected
    if not codes.any():
        return first
    actual, wire = disjoint_side._fingerprint(result)
    if actual > min(limit, size):
        return first
    stats.update(packed_sha256=wire, refined=int((codes != 0).sum()), byte_gain=total)
    return result


def check(frozen):
    q0 = torch.zeros(5, 96, dtype=torch.int8, device="cuda")
    q0[0, 0], q0[0, 1] = 127, 2
    book = _book(q0, torch.ones(5, dtype=torch.float16, device="cuda"))
    physical = book[:, :2] * book.new_tensor([2 / 127, 1.])
    error = book.new_tensor([1., .9])
    assert (physical - error).square().sum(1).argmin().item() == 0
    assert torch.equal(physical[1], -physical[2]) and physical[1].tolist() == [2., 2.]
    assert not _fit(book[:1], book.new_zeros(96, 96))[0].any()
    n = 2052
    matrix = torch.eye(96, 128, device="cuda")
    matrix[2:] = 0
    basis = [(i, None, None, matrix) for i in range(4)]
    blank = torch.zeros(1, 8, n, 128, device="cuda", dtype=torch.bfloat16)
    target = blank.clone()
    target[0, 0, 1:-64, :2] = target.new_tensor([1., 3.])
    mask = torch.zeros(n // 2, dtype=torch.uint8)
    packet = ((None, (mask,)), None)
    stats = {}

    def empty():
        return [(blank.clone(), blank.clone())]

    original = [(target, blank)]
    first = side.repair(frozen, basis, original, empty(), packet, n * 244, stats)
    assert extend(frozen, basis, original, empty(), packet, 1, stats) is packet
    assert extend(frozen, basis, original, empty(), first, 1, stats) is first
    result = extend(frozen, basis, original, empty(), first, n * 244, stats)
    assert result is not first and response._size(result) <= response._size(first)
    bitmap, data, codes, q, scale = result[2]
    old = side.apply(frozen, basis, empty(), mask, first[2])[0][0]
    same = apply(frozen, basis, empty(), mask, (bitmap, data, codes * 0, q, scale))[0][0]
    assert torch.equal(old, same)
    new, value = apply(frozen, basis, empty(), mask, result[2])[0]
    gain = ((old.double() - target).square() - (new.double() - target).square()).sum((0, 1, 3))
    assert (gain >= 0).all() and int((gain > 0).sum()) == stats["refined"] > 0
    torch.testing.assert_close(float(gain.sum()), stats["byte_gain"])
    assert torch.equal(new[:, :, :1], blank[:, :, :1]) and torch.equal(new[:, :, -64:], blank[:, :, -64:])
    assert torch.equal(new[:, 1:], blank[:, 1:]) and torch.equal(value, blank)
    assert extend(frozen, basis, [(old, blank)], empty(), first, n * 244, stats) is first
    bad_pad, overlap = bitmap.clone(), bitmap.clone()
    bad_pad[-1] |= 16
    overlap[0] |= 3
    for i, bad in ((0, bad_pad), (0, overlap), (1, data[:-1]), (2, codes[:-1]), (2, torch.full_like(codes, 243)),
                   (3, q.long()), (4, scale * 0), (4, scale * torch.inf)):
        broken = list(result[2])
        broken[i] = bad
        try:
            _unpack(side._groups(basis), tuple(broken), n - 65)
        except ValueError:
            continue
        raise AssertionError("accepted corrupt residual packet")
