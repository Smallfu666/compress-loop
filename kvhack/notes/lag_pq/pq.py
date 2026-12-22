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


def _assign(codes, books):
    (k0, v0, c0), (k1, v1, c1) = codes
    k = torch.stack((k0, k1), 1)
    sk = _scale(k)
    k = k / sk.float()[:, None, None]
    a, b, c = books
    ia, a = _group(k[:, :, :512], 16, a)
    ib, b = _group(k[:, :, 512:], 32, b)
    ka = _lookup(ia, a.cuda().float())
    kb = _lookup(ib, b.cuda().float())
    received = torch.cat((ka, kb), 2) * sk.float()[:, None, None]
    v = torch.stack([y - received[:, i] @ cross if cross is not None else y
                     for i, (y, cross) in enumerate(((v0, c0), (v1, c1)))], 1)
    sv = _scale(v)
    ic, c = _group(v / sv.float()[:, None, None], 32, c)
    return (a, b, c), torch.cat((ia, ib, ic), 1), torch.stack((sk, sv), 1)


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
    a, b, v = [_lookup(i, book.cuda().float()) for i, book in
               zip(ids.cuda().split((64, 32, 32), 1), books, strict=True)]
    sk, sv = scales.cuda().float().unbind(1)
    k = torch.cat((a, b), 2) * sk[:, None, None]
    return torch.cat((k, v * sv[:, None, None]), 2).flatten(1)
