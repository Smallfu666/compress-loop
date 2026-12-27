import io

import torch

from notes.lag_pq import channel


DISTANT_TAIL = 64 + 256 - 1


def pack(error):
    if error.ndim != 2 or error.size(1) != 128 or not error.is_cuda or error.dtype != torch.float32:
        raise ValueError("expected CUDA FP32 value errors")
    scale = error.abs().mean(1, keepdim=True).half()
    if not torch.isfinite(scale).all():
        raise ValueError("invalid sign scale")
    bits = (error >= 0).byte().reshape(len(error), 16, 8)
    shifts = torch.arange(8, device=error.device, dtype=torch.uint8)
    return torch.cat((scale.view(torch.uint8), (bits << shifts).sum(2).byte()), 1).contiguous().cpu()


def unpack(payload):
    if (not isinstance(payload, torch.Tensor) or payload.device.type != "cpu" or payload.dtype != torch.uint8
            or payload.ndim != 2 or payload.size(1) != 18 or not payload.is_contiguous()):
        raise ValueError("invalid sign payload")
    data = payload.cuda()
    scale = data[:, :2].view(torch.float16).float()
    if not (torch.isfinite(scale) & (scale >= 0)).all():
        raise ValueError("invalid sign scale")
    shifts = torch.arange(8, device=data.device, dtype=torch.uint8)
    positive = ((data[:, 2:, None] >> shifts) & 1).flatten(1).bool()
    return torch.where(positive, scale, -scale)


def apply(decoded, code, *, distant_keys=False, axis=False, require_change=False):
    if code is None and not distant_keys and not require_change:
        return decoded
    if not isinstance(code, tuple) or len(code) != (3 if axis else 2):
        raise ValueError("invalid sign packet")
    ids, payload = code[:2]
    n = decoded[0][1].size(2)
    m = n - 1 - (DISTANT_TAIL if distant_keys else 64)
    if (m <= 0 or not isinstance(ids, torch.Tensor) or ids.device.type != "cpu" or ids.dtype != torch.int32
            or ids.ndim != 1 or ((distant_keys or require_change) and not len(ids))
            or not isinstance(payload, torch.Tensor) or payload.shape != ((len(ids),) if axis else (len(ids), 18))
            or not ((ids >= 0) & (ids < len(decoded) * 8 * m)).all()):
        raise ValueError("invalid sign indices")
    index, order = ids.long().sort()
    if (index[1:] == index[:-1]).any():
        raise ValueError("duplicate sign indices")
    if any(t.shape != (1, 8, n, 128) or not t.is_cuda or t.dtype != torch.bfloat16
           for pair in decoded for t in pair):
        raise ValueError("invalid decoded cache")
    if axis:
        basis = code[2]
        if (not distant_keys or payload.device.type != "cpu" or payload.dtype != torch.float16
                or not torch.isfinite(payload).all() or not isinstance(basis, torch.Tensor)
                or basis.device.type != "cpu" or basis.dtype != torch.uint8 or basis.shape != (len(decoded), 8, 64)
                or ((basis & 15) == 15).any() or (basis >> 4 == 15).any()):
            raise ValueError("invalid key direction")
        vectors = channel.offsets(basis.cuda()).view(-1, 128)
        values = vectors[ids.long().cuda() // m] * payload.cuda().float()[:, None]
    else:
        values = unpack(payload)
    counts = torch.bincount(index // (8 * m), minlength=len(decoded)).tolist()
    for pair, idx, rows in zip(decoded, index.cuda().split(counts), order.cuda().split(counts), strict=True):
        if len(idx):
            stream = pair[0 if distant_keys else 1]
            at = (0, idx // m % 8, 1 + idx % m)
            if not require_change:
                stream[at] += values[rows]
                continue
            old = stream[at]
            new = (old.float() + values[rows]).bfloat16()
            if not (torch.isfinite(new).all() and (new != old).any(-1).all()):
                raise ValueError("invalid or ineffective sign update")
            stream[at] = new
    return decoded


def check():
    error = torch.tensor([[-1., 0., 2., -1.], [2., -2., -2., 2.]], device="cuda").repeat(1, 32)
    ids = torch.tensor([31, 0], dtype=torch.int32)
    buf = io.BytesIO()
    torch.save((ids, pack(error)), buf)
    buf.seek(0)
    ids, payload = torch.load(buf, weights_only=True)
    assert payload.shape == (2, 18) and payload.is_contiguous()
    assert (payload[0, 2:] == 0x66).all() and (payload[1, 2:] == 0x99).all()
    expected = torch.where(error >= 0, 1., -1.) * error.abs().mean(1, keepdim=True)
    assert torch.equal(unpack(payload), expected)
    k = torch.zeros(1, 8, 67, 128, device="cuda", dtype=torch.bfloat16)
    decoded = [(k.clone(), torch.ones_like(k)) for _ in range(2)]
    assert apply(decoded, None) is decoded and apply(decoded, (ids, payload)) is decoded
    for i, (key, value) in enumerate(decoded):
        target = torch.ones_like(k)
        target[0, 7 * i, 1 + i] += expected[1 - i]
        assert torch.equal(key, k) and torch.equal(value, target)
    for bad in (ids.long(), ids + 1, ids - 1, ids * 0, ids[:1]):
        try:
            apply(decoded, (bad, payload))
        except ValueError:
            continue
        raise AssertionError("accepted invalid sign indices")
