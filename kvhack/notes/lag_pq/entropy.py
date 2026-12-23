import math

import torch

from solutions.latent_residual import _pack, _unpack
from solutions.v17_pca_allpos import entropy_bits


def size(packet):
    return sum(packet[k].nbytes for k in ("h", "t", "w")) + (packet["bands"].nbytes if "bands" in packet else 0)


def _order(labels, rows):
    length = (rows + 3) // 4
    if (not isinstance(labels, torch.Tensor) or labels.device.type != "cpu"
            or labels.dtype != torch.uint8 or labels.shape != (length,)):
        raise ValueError("invalid row labels")
    ids = ((labels[:, None] >> torch.arange(0, 8, 2)) & 3).flatten()
    expected = torch.arange(rows) // length
    order = ids[:rows].argsort(stable=True)
    if ids[rows:].any() or not torch.equal(ids[order], expected):
        raise ValueError("invalid band counts or padding")
    return order.cuda()


def _bands(x):
    rows, width = x.shape
    length = (rows + 3) // 4
    labels = torch.zeros(4 * length, dtype=torch.long)
    labels[x.abs().mean(1).argsort(stable=True).cpu()] = torch.arange(rows) // length
    labels = (labels.view(-1, 4) << torch.arange(0, 8, 2)).sum(1).byte()
    order = _order(labels, rows)
    padded = torch.cat((x[order], x.new_zeros((-rows % 4, width))))
    return padded.view(4, length, width).transpose(0, 1).reshape(length, 4 * width), labels, order


def _unband(x, order):
    flat = x.view(len(x), 4, -1).transpose(0, 1).reshape(4 * len(x), -1)
    if flat[len(order):].any():
        raise ValueError("nonzero band padding")
    return flat[:len(order)][order.argsort()]


def repack(x, packet, step):
    bands, labels, _ = _bands(x)
    candidate = _pack((bands / step).round().int())
    candidate["bands"] = labels
    # Keep the original when the saving cannot cover an extra tensor header.
    if size(candidate) + 512 >= size(packet):
        return packet
    assert torch.equal(decode(candidate, 1., len(x), width=x.size(1)),
                       decode(packet, 1., len(x), width=x.size(1)))
    return candidate


def _levels(x, symbols, step):
    bins = symbols.abs().reshape(len(x), -1, 8)
    magnitude = (x.abs() / step).reshape_as(bins)
    columns = []
    for j in range(1, 5):
        mask = bins == j
        count = mask.sum((0, 2))
        mean = (magnitude * mask).sum((0, 2)) / count.clamp_min(1)
        columns.append(torch.where(count > 0, mean, j))
    return torch.stack(columns, 1).half().cpu()


def _restore(symbols, step, table):
    if table is not None:
        group = torch.arange(symbols.size(1), device=symbols.device) // 8
        bins = symbols.abs()
        level = table.to(symbols)[group, bins.long().clamp_(1, 4).sub_(1)]
        symbols = torch.where((bins >= 1) & (bins <= 4), symbols.sign() * level, symbols)
    return symbols * step


def encode(x, budget: int, *, levels=False, banded=False):
    if (x.ndim != 2 or x.shape[1] not in (1024, 2048) or not len(x) or x.dtype != torch.float32
            or not x.is_cuda or not isinstance(budget, int) or budget <= 0):
        raise ValueError("expected nonempty CUDA rows of width 1024 or 2048 and a positive byte budget")
    if banded:
        if levels:
            raise ValueError("conditional levels require the original layout")
        if budget <= (len(x) + 3) // 4:
            raise ValueError("no entropy budget after row labels")
        bands, labels, order = _bands(x)
        packed, step, restored = _encode(bands, budget - labels.nbytes, False)
        packed["bands"] = labels
        return packed, step, _unband(restored, order)
    return _encode(x, budget, levels)


def _encode(x, budget, levels):
    peak = float(x.abs().amax())
    if not math.isfinite(peak):
        raise ValueError("nonfinite coefficient")

    groups = x.reshape(len(x), -1, 8).transpose(1, 2).reshape(len(x) * 8, -1)
    states = max(128, x.numel() // 1400)
    target = 8 * max(0, 0.97 * budget - 4 * states - 4096)
    lo = max(peak / 32767, torch.finfo(x.dtype).tiny)
    hi = max(2.01 * peak, lo) if peak else 1.0
    for _ in range(11 if peak else 0):
        step = math.sqrt(lo * hi)
        q = (groups / step).round().int()
        escape = q.abs() > 127
        bits = entropy_bits(q.masked_fill_(escape, 128)) + 16 * int(escape.sum())
        if bits > target:
            lo = step
        else:
            hi = step

    delta = hi
    while True:
        symbols = (x / delta).round().int()
        packet = _pack(symbols)
        paid = size(packet)
        if paid <= budget:
            table = _levels(x, symbols, delta) if levels else None
            restored = _restore(symbols.float(), delta, table)
            if not torch.isfinite(restored).all():
                raise ValueError("nonfinite restored coefficients")
            return packet, (delta, table) if levels else delta, restored
        if delta >= 2 * peak:
            raise ValueError("budget smaller than the empty rANS stream")
        delta = min(2.01 * peak, delta * max(1.06, paid / budget))


def decode(packed, delta, rows, *, width=2048):
    if not isinstance(width, int) or width not in (1024, 2048) or not 1 <= rows <= 32767:
        raise ValueError("invalid stream dimensions")
    order = None
    if "bands" in packed:
        if isinstance(delta, tuple):
            raise ValueError("invalid banded step")
        order = _order(packed["bands"], rows)
        rows, width = (rows + 3) // 4, width * 4
    if packed["m"][:2] != [rows * width, width // 8]:
        raise ValueError("invalid stream dimensions")
    table = None
    if isinstance(delta, tuple):
        delta, table = delta
        if (not isinstance(table, torch.Tensor) or table.device.type != "cpu" or table.dtype != torch.float16
                or table.shape != (width // 8, 4) or not table.is_contiguous() or not torch.isfinite(table).all()
                or not ((table.float() - torch.arange(1, 5)).abs() <= .5).all()):
            raise ValueError("invalid conditional levels")
    if not isinstance(delta, (int, float)) or not 0 < delta < math.inf:
        raise ValueError("invalid stream step")
    x = _restore(_unpack(packed, rows, width, "cuda"), delta, table)
    if not torch.isfinite(x).all():
        raise ValueError("nonfinite decoded coefficients")
    return _unband(x, order) if order is not None else x


def check_bands():
    for rows in (1, 2, 3, 4, 193):
        x = torch.arange(rows * 8, device="cuda").float().view(rows, 8).flip(0)
        bands, labels, order = _bands(x)
        assert torch.equal(x, _unband(bands, _order(labels, rows)))
        if rows % 4:
            bands[-1, -1] = 1
            try:
                _unband(bands, order)
            except ValueError:
                pass
            else:
                raise AssertionError("accepted nonzero padding")
    for width in (1024, 2048):
        x = torch.randn(193, width, device="cuda")
        x[:96] = 0
        try:
            encode(x, 49, banded=True)
        except ValueError:
            pass
        else:
            raise AssertionError("accepted a budget entirely consumed by labels")
        packed, step, restored = encode(x, 32768, banded=True)
        assert size(packed) <= 32768 and torch.equal(restored, (x / step).round() * step)
        assert torch.equal(decode(packed, step, len(x), width=width), restored)
        labels = packed["bands"]
        for bad in (labels[:-1], labels.float(), labels * 0, labels | 192):
            try:
                decode({**packed, "bands": bad}, step, len(x), width=width)
            except ValueError:
                continue
            raise AssertionError("accepted malformed band labels")


def check():
    sample = torch.tensor([.75, -.75, 2.25, -2.25, 0., 5., -6., 0.], device="cuda").repeat(8, 128)
    labels = sample.round().int()
    spec = 1., _levels(sample, labels, 1.)
    assert torch.equal(decode(_pack(labels), spec, len(sample), width=1024), sample)
    x = torch.randn(193, 2048, device="cuda")
    x[:, :16] = 0
    budget = 193 * 128
    for width, wrong in ((2048, 1024), (1024, 2048)):
        rows = x[:, :width]
        rows[0, -1] = 1024
        packed, delta, restored = encode(rows, budget)
        assert size(packed) <= budget and restored[0, -1] != 0
        assert torch.equal(restored, (rows / delta).round() * delta)
        received = (decode(packed, delta, len(x)) if width == 2048
                    else decode(packed, delta, len(x), width=width))
        assert torch.equal(restored, received)
        try:
            decode(packed, delta, len(x), width=wrong)
        except ValueError:
            pass
        else:
            raise AssertionError("accepted an entropy packet with the wrong width")
        fitted, spec, actual = encode(rows, budget, levels=True)
        step, table = spec
        assert step == delta and torch.equal(_unpack(fitted, len(x), width, "cuda"), (rows / delta).round())
        assert torch.equal(table[0], torch.arange(1, 5, dtype=torch.float16))
        assert torch.equal(actual, decode(fitted, spec, len(x), width=width))
        assert not actual[:, :16].any() and actual[0, -1] == restored[0, -1]
        assert (actual - rows).square().sum() <= (restored - rows).square().sum()
        for bad in (table[:-1], table.float(), table + 1, torch.full_like(table, float("nan"))):
            try:
                decode(fitted, (step, bad), len(x), width=width)
            except ValueError:
                continue
            raise AssertionError("accepted invalid conditional levels")
