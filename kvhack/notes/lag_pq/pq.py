import torch


def _nearest(x, book):
    # Drop the squared input norm, common to all 256 choices.
    scores = x @ book.mT
    scores.sub_(0.5 * book.square().sum(-1)[:, None])
    return scores.argmax(-1)


def _scale(x):
    # Use the actual wire precision for both assignment and K prediction.
    scale = x.square().mean((1, 2)).sqrt().clamp_min_(1e-6).half()
    if not torch.isfinite(scale).all():
        raise ValueError("invalid PQ row scale")
    return scale


def _lookup(ids, book):
    rows = book.gather(1, ids.T.long()[..., None].expand(-1, -1, book.size(2)))
    return rows.transpose(0, 1).reshape(len(ids), 2, 512)


def _group(x, width, book):
    groups = x.reshape(len(x), -1, width).transpose(0, 1).contiguous()
    if book is None:
        if len(x) < 256:
            raise ValueError("need at least 256 calibration rows")
        seeds = torch.randperm(len(x), device=x.device)[:256]
        book = groups[:, seeds].contiguous()
        for _ in range(7):
            labels = _nearest(groups, book)
            book.scatter_reduce_(1, labels[..., None].expand_as(groups), groups, "mean", include_self=False)
        book = book.half().cpu()
    centers = book.to(device=x.device, dtype=torch.float32)
    ids = _nearest(groups, centers).T.byte()
    return ids, book


def _keys(k, a, b):
    sk = _scale(k)
    k = k / sk.float()[:, None, None]
    ia, a = _group(k[:, :, :512], 16, a)
    ib, b = _group(k[:, :, 512:], 32, b)
    return torch.cat((ia, ib), 1), sk, a, b


def _decode_keys(ids, scale, books):
    ia, ib = ids.split((64, 32), 1)
    ka = _lookup(ia, books[0].cuda().float())
    kb = _lookup(ib, books[1].cuda().float())
    return torch.cat((ka, kb), 2) * scale.float()[:, None, None]


def _innovations(codes, received):
    return torch.stack([y - received[:, i] @ cross if cross is not None else y
                        for i, (_, y, cross) in enumerate(codes)], 1)


def _values(v, c):
    sv = _scale(v)
    ic, c = _group(v / sv.float()[:, None, None], 32, c)
    return ic, sv, c


def _assign(codes, books):
    k = torch.stack([x for x, _, _ in codes], 1)
    ik, sk, a, b = _keys(k, *books[:2])
    v = _innovations(codes, _decode_keys(ik, sk, (a, b)))
    iv, sv, c = _values(v, books[2])
    return (a, b, c), torch.cat((ik, iv), 1), torch.stack((sk, sv), 1)


@torch.no_grad()
def train(codes):
    books, _, _ = _assign(codes, (None, None, None))
    assert sum(t.numel() * t.element_size() for t in books) == 1572864
    return books


@torch.no_grad()
def encode(codes, books):
    _, ids, scales = _assign(codes, books)
    assert ids.shape == (len(scales), 128) and scales.shape[1] == 2
    return ids.cpu(), scales.cpu()


@torch.no_grad()
def decode(ids, scales, books):
    if (ids.dtype != torch.uint8 or ids.shape != (len(ids), 128)
            or scales.dtype != torch.float16 or scales.shape != (len(ids), 2)
            or not torch.isfinite(scales).all() or not (scales > 0).all()):
        raise ValueError("invalid PQ packet")
    ik, iv = ids.cuda().split((96, 32), 1)
    sk, sv = scales.cuda().float().unbind(1)
    k = _decode_keys(ik, sk, books)
    v = _lookup(iv, books[2].cuda().float())
    return torch.cat((k, v * sv[:, None, None]), 2).flatten(1)


def encode_mixed(codes, books, only):
    k = torch.stack([x for x, _, _ in codes], 1)
    if only == "k":
        ids, scale, _, _ = _keys(k, *books[:2])
        exact = _innovations(codes, _decode_keys(ids, scale, books))
    elif only == "v":
        ids, scale, _ = _values(_innovations(codes, k), books[2])
        exact = k
    else:
        raise ValueError("expected k or v")
    return ids.contiguous().cpu(), (scale.cpu(), exact.cpu())


def decode_mixed(ids, extra, books, only):
    scale, exact = extra
    width, dim = {"k": (96, 512), "v": (32, 1024)}[only]
    n = len(ids)
    if (ids.shape != (n, width) or ids.dtype != torch.uint8
            or scale.shape != (n,) or scale.dtype != torch.float16
            or not torch.isfinite(scale).all() or not (scale > 0).all()
            or exact.shape != (n, 2, dim) or exact.dtype != torch.float32
            or not torch.isfinite(exact).all()):
        raise ValueError("invalid mixed PQ packet")
    if only == "k":
        k = _decode_keys(ids.cuda(), scale.cuda(), books)
        v = exact.cuda()
    else:
        k = exact.cuda()
        v = _lookup(ids.cuda(), books[2].cuda().float()) * scale.cuda().float()[:, None, None]
    return torch.cat((k, v), 2).flatten(1)
