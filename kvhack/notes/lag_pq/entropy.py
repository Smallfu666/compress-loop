import math

import torch

from solutions.latent_residual import _pack, _unpack
from solutions.v17_pca_allpos import entropy_bits
from solutions.v5 import hadamard, pack_bits, unpack_bits


def size(packet):
    return (sum(packet[k].nbytes for k in ("h", "t", "w"))
            + sum(packet[k].nbytes for k in ("bands", "plane") if k in packet))


def _apply_plane(coarse, step, plane):
    if (coarse.size(1) != 2048 or not isinstance(plane, torch.Tensor) or plane.device.type != "cpu"
            or plane.dtype != torch.uint8 or plane.ndim != 2 or plane.size(0) != 1
            or not 256 < plane.size(1) <= 256 + coarse.numel() // 8):
        raise ValueError("invalid key bit plane")
    bits = unpack_bits(plane.cuda(), 1, plane.numel() * 8).bool()
    columns = bits[:2048]
    selected = (coarse != 0) & columns
    count = int(selected.sum())
    if (not torch.equal(selected.any(0), columns) or plane.numel() != 256 + (count + 7) // 8
            or bits[2048 + count:].any()):
        raise ValueError("invalid key bit count or padding")
    coarse[selected] += torch.where(bits[2048:2048 + count], step / 4, -step / 4)
    return coarse


def refine_keys(x, coarse, step, sensitivity, budget, stats):
    stats.update(plane_budget=budget, plane_bytes=0, plane_bits=0, plane_columns=0)
    if budget <= 256:
        return None
    nonzero = coarse != 0
    cost = nonzero.sum(0)
    error = x - coarse
    gain = ((error.abs() * (step / 2) - step ** 2 / 16) * nonzero).sum(0)
    score = gain * sensitivity.float().square() / cost.clamp_min(1)
    order = score.argsort(descending=True, stable=True)
    keep = (score[order] > 0) & (cost[order].cumsum(0) <= (budget - 256) * 8)
    if not keep.any():
        return None
    columns = torch.zeros_like(keep)
    columns[order[keep]] = True
    residual = error[nonzero & columns]
    plane = pack_bits(torch.cat((columns, residual >= 0)).byte(), 1).cpu()
    stats.update(plane_bytes=plane.nbytes, plane_bits=len(residual), plane_columns=int(columns.sum()))
    assert plane.nbytes <= budget
    return plane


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


def _band_rows(x, order):
    rows, width = x.shape
    padded = torch.cat((x[order], x.new_zeros((-rows % 4, width))))
    return padded.view(4, -1, width).transpose(0, 1).reshape((rows + 3) // 4, 4 * width)


def _bands(x):
    rows, width = x.shape
    length = (rows + 3) // 4
    labels = torch.zeros(4 * length, dtype=torch.long)
    labels[x.abs().mean(1).argsort(stable=True).cpu()] = torch.arange(rows) // length
    labels = (labels.view(-1, 4) << torch.arange(0, 8, 2)).sum(1).byte()
    order = _order(labels, rows)
    return _band_rows(x, order), labels, order


def pack_swaps(symbols, packet):
    if "bands" not in packet:
        return _pack(symbols.int())
    labels = packet["bands"]
    packed = _pack(_band_rows(symbols.int(), _order(labels, len(symbols))))
    packed["bands"] = labels
    return packed


def _unband(x, order):
    flat = x.view(len(x), 4, -1).transpose(0, 1).reshape(4 * len(x), -1)
    if flat[len(order):].any():
        raise ValueError("nonzero band padding")
    return flat[:len(order)][order.argsort()]


def _symbols(x, step, deadzone):
    scaled = x / step
    if deadzone:
        scaled.masked_fill_(scaled.abs() < .75, 0)
    return scaled.round().int()


def repack(x, packet, step, *, deadzone=False):
    bands, labels, _ = _bands(x)
    candidate = _pack(_symbols(bands, step, deadzone))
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


def encode(x, budget: int, *, levels=False, banded=False, deadzone=False, expanded=False):
    if expanded and (levels or deadzone):
        raise ValueError("expanded keys require ordinary scalar symbols")
    widths = (2056,) if expanded else (1024, 2048)
    if (x.ndim != 2 or x.shape[1] not in widths or not len(x) or x.dtype != torch.float32
            or not x.is_cuda or not isinstance(budget, int) or budget <= 0):
        raise ValueError(f"expected nonempty CUDA rows with width in {widths} and a positive byte budget")
    if banded:
        if levels:
            raise ValueError("conditional levels require the original layout")
        if budget <= (len(x) + 3) // 4:
            raise ValueError("no entropy budget after row labels")
        bands, labels, order = _bands(x)
        packed, step, restored = _encode(bands, budget - labels.nbytes, False, deadzone)
        packed["bands"] = labels
        return packed, step, _unband(restored, order)
    return _encode(x, budget, levels, deadzone)


def estimate_step(x, budget, rows, deadzone=False):
    peak = float(x.abs().amax())
    if not math.isfinite(peak):
        raise ValueError("nonfinite coefficient")

    groups = x.reshape(len(x), -1, 8).transpose(1, 2).reshape(len(x) * 8, -1)
    states = max(128, rows * x.size(1) // 1400)
    target = 8 * max(0, 0.97 * budget - 4 * states - 4096)
    if rows != len(x):
        target *= len(x) / rows
    lo = max(peak / 32767, torch.finfo(x.dtype).tiny)
    hi = max(2.01 * peak, lo) if peak else 1.0
    for _ in range(11 if peak else 0):
        step = math.sqrt(lo * hi)
        q = _symbols(groups, step, deadzone)
        escape = q.abs() > 127
        bits = entropy_bits(q.masked_fill_(escape, 128)) + 16 * int(escape.sum())
        if bits > target:
            lo = step
        else:
            hi = step

    return hi, peak


def _encode(x, budget, levels, deadzone):
    delta, peak = estimate_step(x, budget, len(x), deadzone)
    while True:
        symbols = _symbols(x, delta, deadzone)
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


def _rotate_v(x, mask):
    a, b = x.reshape(len(x), 512, 2).unbind(-1)
    rotated = torch.stack((a + b, a - b), -1) * math.sqrt(.5)
    return torch.where(mask[:, None], rotated, x.reshape_as(rotated)).flatten(1)


def pair_values(x, stats):
    a, b = x.abs().reshape(len(x), 512, 2).unbind(-1)
    high = torch.maximum(a, b).sum(0, dtype=torch.float64)
    low = torch.minimum(a, b).sum(0, dtype=torch.float64)
    # |a+b| + |a-b| = 2 max(|a|, |b|).
    mask = low > (math.sqrt(2) - 1) * high
    count = int(mask.sum())
    stats.update(v_pairs=count, v_l1_before=float((high + low).sum()),
                 v_l1_after=float(torch.where(mask, math.sqrt(2) * high, high + low).sum()))
    if not count:
        return x, None
    return _rotate_v(x, mask), pack_bits(mask.byte(), 1).cpu()


def _walsh_values(coarse, step, code):
    if (not isinstance(code, torch.Tensor) or code.device.type != "cpu" or code.dtype != torch.int16
            or code.shape != (len(coarse), 2) or not code.is_contiguous() or not code.any()):
        raise ValueError("invalid Walsh payload")
    indices = code.flatten().long()
    gain, row = indices // 512, indices % 512
    if (gain < -63).any() or ((gain == 0) & (row != 0)).any():
        raise ValueError("invalid Walsh code")
    blocks = coarse.reshape(-1, 512)
    mask = blocks == 0
    if ((gain.cuda() != 0) & ~mask.any(1)).any():
        raise ValueError("Walsh correction has empty support")
    correction = hadamard(512).sign().cuda()[row.cuda()] * (gain.cuda().float()[:, None] * (step / 126))
    return torch.where(mask, correction, blocks).reshape_as(coarse)


def walsh_values(x, coarse, step, budget, stats):
    stats.update(walsh_bytes=0, walsh_blocks=0)
    if budget < 4 * len(x) + 512:
        return None
    blocks = x.reshape(-1, 512)
    mask = coarse.reshape_as(blocks) == 0
    # All masked Walsh rows have the same squared norm, even when no longer orthogonal.
    corr = (blocks * mask).double() @ hadamard(512).sign().cuda().double()
    row = corr.abs().argmax(1)
    best = corr.gather(1, row[:, None]).flatten()
    gain = (best / mask.sum(1).clamp_min(1) * (126 / step)).round().clamp(-63, 63)
    if not gain.any():
        return None
    code = torch.where(gain != 0, gain.long() * 512 + row, 0).short().view(-1, 2).cpu()
    received = _walsh_values(coarse, step, code).reshape_as(blocks)
    before = (blocks * mask).double().square().sum(1)
    after = ((blocks - received) * mask).double().square().sum(1)
    code.view(-1)[(after >= before).cpu()] = 0
    active = int(code.count_nonzero())
    if not active:
        return None
    stats.update(walsh_bytes=code.nbytes, walsh_blocks=active)
    return code


def decode(packed, delta, rows, *, width=2048, v_pair=False, walsh_v=False):
    if not isinstance(width, int) or width not in (1024, 2048, 2056) or not 1 <= rows <= 32767:
        raise ValueError("invalid stream dimensions")
    if width == 2056 and (v_pair or walsh_v or not isinstance(delta, float) or "plane" in packed
                          or len(packed["m"]) != 7 or packed["m"][5] != 0):
        raise ValueError("invalid expanded key stream")
    code = None
    if walsh_v and isinstance(delta, tuple):
        if width != 1024 or v_pair or len(delta) != 2 or "plane" in packed:
            raise ValueError("invalid Walsh stream")
        delta, code = delta
        if not isinstance(delta, float) or code is None:
            raise ValueError("invalid Walsh step or code")
    mask = None
    if v_pair and isinstance(delta, tuple):
        if width != 1024 or len(delta) != 2 or "plane" in packed:
            raise ValueError("invalid V pair stream")
        delta, bits = delta
        if (not isinstance(delta, float) or not isinstance(bits, torch.Tensor) or bits.device.type != "cpu"
                or bits.dtype != torch.uint8 or bits.shape != (1, 64) or not bits.is_contiguous() or not bits.any()):
            raise ValueError("invalid V pair mask")
        mask = unpack_bits(bits.cuda(), 1, 512).bool()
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
    if order is not None:
        x = _unband(x, order)
    if code is not None:
        x = _walsh_values(x, delta, code)
        if not torch.isfinite(x).all():
            raise ValueError("nonfinite Walsh reconstruction")
    if mask is not None:
        x = _rotate_v(x, mask)
        if not torch.isfinite(x).all():
            raise ValueError("nonfinite V pair reconstruction")
    if "plane" in packed:
        if order is None:
            raise ValueError("key bit plane requires banded keys")
        return _apply_plane(x, delta, packed["plane"])
    return x


def check_walsh():
    x = torch.zeros(3, 1024, device="cuda")
    x[0, :512] = .5
    x[0, 512::2], x[0, 513::2] = -.5, .5
    x[1, :512] = 1.
    x[1, 512:] = .25
    x[1, -1] = 2.
    x[2, :512] = 1/512
    x[2, 512:] = 1.
    x[2, -1] = -.5
    coarse = x.round()
    stats = {}
    assert walsh_values(x, coarse, 1., 523, stats) is None
    assert walsh_values(coarse, coarse, 1., 524, stats) is None
    code = walsh_values(x, coarse, 1., 524, stats)
    assert code.tolist() == [[32256, -32255], [0, 16384], [0, -32256]]
    assert stats == {"walsh_bytes": 12, "walsh_blocks": 4}
    expected = x.clone()
    expected[1, 512:-1] = 32/126
    expected[2, :512] = 0.
    for packet in (_pack(coarse.int()), pack_swaps(coarse, {"bands": _bands(x)[1]})):
        torch.testing.assert_close(decode(packet, (1., code), 3, width=1024, walsh_v=True), expected)
    for bad in (None, code.float(), code.flatten(), code * 0, code.clone().fill_(-32768),
                code.clone().fill_(1), code.clone().fill_(512)):
        try:
            decode(packet, (1., bad), 3, width=1024, walsh_v=True)
        except ValueError:
            continue
        raise AssertionError("accepted malformed Walsh payload")


def check_v_pair():
    x = torch.zeros(5, 1024, device="cuda")
    x[:4, :2] = x.new_tensor([[1, 1], [1, -1], [-1, 1], [-1, -1]])
    x[:, 510:514] = x.new_tensor([3, 0, 2, -2])
    x[-1, -2:] = -4.
    stats = {}
    y, bits = pair_values(x, stats)
    assert stats["v_pairs"] == 3 and stats["v_l1_after"] < stats["v_l1_before"]
    assert bits.shape == (1, 64) and bits[0, [0, 32, 63]].tolist() == [128, 128, 1]
    assert torch.equal(x[:, 2:512], y[:, 2:512]) and not y[:, 512].any() and not y[:, -1].any()
    mask = unpack_bits(bits.cuda(), 1, 512).bool()
    torch.testing.assert_close(y.square().sum(1), x.square().sum(1))
    torch.testing.assert_close(_rotate_v(y, mask), x)
    # Integer sign pairs have lower transformed L1 but worse unit-step distortion.
    assert not torch.equal(_rotate_v(y.round(), mask)[:, :2], x[:, :2])
    zero = torch.zeros_like(x)
    assert pair_values(zero, {})[1] is None
    for banded in (False, True):
        packet, step, received = encode(y, 32768, banded=banded)
        assert torch.equal(decode(packet, step, 5, width=1024, v_pair=True), received)
        assert torch.equal(decode(packet, (step, bits), 5, width=1024, v_pair=True), _rotate_v(received, mask))
        for width, enabled, bad in ((2048, True, bits), (1024, False, bits), (1024, True, bits.float()),
                                    (1024, True, bits.flatten()), (1024, True, bits * 0), (1024, True, None)):
            try:
                decode(packet, (step, bad), 5, width=width, v_pair=enabled)
            except ValueError:
                continue
            raise AssertionError("accepted invalid V pair stream")


def check_plane():
    x = torch.zeros(5, 2048, device="cuda")
    x[:, :3] = x.new_tensor([1.375, -1.3125, 1.])
    x[0, 1] = -.75
    x[1, 1] = .25
    coarse = x.round()
    weight = x.new_ones(2048)
    weight[1] = 1.5
    stats = {}
    assert refine_keys(x, coarse, 1., weight, 256, stats) is None
    assert refine_keys(coarse, coarse, 1., weight, 257, stats) is None
    plane = refine_keys(x, coarse, 1., weight, 257, stats)
    assert stats["plane_bits"] == 4 and stats["plane_columns"] == 1
    expected = coarse.clone()
    expected[:, 1] = x.new_tensor([-.75, 0., -1.25, -1.25, -1.25])
    assert torch.equal(_apply_plane(coarse.clone(), 1., plane), expected)
    bad = plane.clone()
    bad[0, -1] |= 1
    for invalid in (bad, plane[:, :-1], plane.float(), plane * 0):
        try:
            _apply_plane(coarse.clone(), 1., invalid)
        except ValueError:
            continue
        raise AssertionError("accepted malformed key bit plane")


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


def check_deadzone():
    edges = torch.tensor([-1.5, -.75, -.625, 0., .5, .625, .75, 2.5], device="cuda")
    assert _symbols(edges * 2, 2., True).tolist() == [-2, -1, 0, 0, 0, 0, 1, 2]
    assert torch.equal(_symbols(edges, 1., False), edges.round().int())
    x = torch.arange(193 * 1024, device="cuda").float().view(193, 1024) % 113 - 56
    x[:96] = 0
    packed, step, restored = encode(x, 32768, deadzone=True)
    scaled = x / step
    expected = torch.where(scaled.abs() < .75, 0., scaled.round()) * step
    assert torch.equal(restored, expected) and (restored != scaled.round() * step).any()
    wire = repack(x, packed, step, deadzone=True)
    assert size(wire) <= size(packed) <= 32768
    assert torch.equal(decode(wire, step, len(x), width=1024), expected)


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
