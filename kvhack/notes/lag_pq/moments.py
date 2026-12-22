import io

import torch

from notes.lag_pq import side


KINDS = {"key_mean": (0,), "value_mean": (1,), "both_mean": (0, 1),
         "moments": (0, 1), "response": (1,)}


def _pack(bias, gain):
    step = (bias.abs().amax(-1, keepdim=True) / 7).clamp_min(1e-7).half()
    q = ((bias / step.float()).round().clamp(-7, 7) + 7).byte()
    return q[..., ::2] | (q[..., 1::2] << 4), torch.cat((step, gain), -1)


def _unpack(table, shape, device):
    code, scales = table
    if (code.shape != (*shape, 64) or code.dtype != torch.uint8
            or scales.shape != (*shape, 2) or scales.dtype != torch.float16
            or not torch.isfinite(scales).all() or not (scales[..., 0] > 0).all()
            or not ((scales[..., 1] >= .75) & (scales[..., 1] <= 1.5)).all()
            or ((code & 15) == 15).any() or (code >> 4 == 15).any()):
        raise ValueError("invalid moment table")
    code = code.to(device)
    q = torch.stack((code & 15, code >> 4), -1).flatten(-2).float() - 7
    step, gain = scales.to(device=device, dtype=torch.float32).chunk(2, -1)
    return q * step, gain


def _response(source, decoded, query, prior):
    stop = source[0].size(2) - 64
    if stop <= 1:
        return prior
    q = query[0, :, -64:-16].reshape(8, -1, 128).float() * (128 ** -.5)

    def attend(pair):
        k, v = (x[0, :, :stop].float() for x in pair)
        p = (q @ k.mT).softmax(-1)
        return p @ v, 1 - p[..., :1]

    target, _ = attend(source)
    restored, mass = attend(decoded)
    ridge = q.size(1) / 8
    return ((mass * (target - restored)).sum(1) + ridge * prior) / (mass.square().sum(1) + ridge)


def _rotation(frozen, cache):
    k = cache[0][0]
    return tuple(t[1:].transpose(0, 1) for t in frozen.rope_cos_sin(k.size(2), 128, k.device))


def reserve(base, wire, packed, scores, budget, table):
    buf = io.BytesIO()
    torch.save(((base, wire), table), buf)
    excess = buf.tell() - 244 * base[0]
    if excess > 0:
        alignment_margin = 128
        limit = len(wire[1]) - (excess + alignment_margin + 23) // 24
        if limit < 0:
            raise ValueError("correction exceeds the packet budget")
        wire = side.marginal(packed, scores, budget, max_groups=limit)
    return wire


def encode(frozen, codec, name, source, queries, base, wire, packed, scores, budget):
    kinds = KINDS[name]
    shape = (len(source), len(kinds), 8)
    table = torch.zeros(*shape, 64, dtype=torch.uint8), torch.zeros(*shape, 2, dtype=torch.float16)
    wire = reserve(base, wire, packed, scores, budget, table)
    body = base, wire
    decoded = codec._restore(body)
    rot = _rotation(frozen, source)
    for i, (src, rec) in enumerate(zip(source, decoded, strict=True)):
        for j, kind in enumerate(kinds):
            x, y = (p[kind][0, :, 1:].float() for p in (src, rec))
            if kind == 0:
                x = frozen.rope(x, *rot, inverse=True)
                y = frozen.rope(y, *rot, inverse=True)
            mx, my = x.mean(1), y.mean(1)
            gain = x.new_ones(8, 1, dtype=torch.float16)
            if name == "moments":
                sx = (x - mx[:, None]).square().sum((1, 2))
                sy = (y - my[:, None]).square().sum((1, 2))
                gain = ((sx + 1e-8) / (sy + 1e-8)).sqrt().clamp(.75, 1.5).half()[:, None]
            bias = mx - gain.float() * my
            if name == "response":
                bias = _response(src, rec, queries[i], bias)
            code, scales = _pack(bias, gain)
            table[0][i, j].copy_(code)
            table[1][i, j].copy_(scales)
    codec.last_stats.update(side_groups=len(wire[1]), table_bytes=sum(t.nbytes for t in table))
    return body, table


def apply(frozen, name, decoded, table):
    kinds = KINDS[name]
    bias, gain = _unpack(table, (len(decoded), len(kinds), 8), decoded[0][0].device)
    rot = _rotation(frozen, decoded)
    for i, pair in enumerate(decoded):
        for j, kind in enumerate(kinds):
            shift = bias[i, j, :, None]
            if kind == 0:
                shift = frozen.rope(shift, *rot)
            value = pair[kind][0, :, 1:]
            value.copy_(value.float() * gain[i, j, :, None] + shift)
    return decoded


def check(frozen):
    bias = torch.linspace(-1, 1, 128, device="cuda").expand(8, -1)
    gain = torch.full((8, 1), 1.25, device="cuda", dtype=torch.float16)
    code, scales = _pack(bias, gain)
    restored, factor = _unpack((code, scales), (8,), "cuda")
    assert (bias - restored).abs().max() < .072 and torch.equal(factor, gain)
    for bad in (code[:, :-1], torch.full_like(code, 255)):
        try:
            _unpack((bad, scales), (8,), "cuda")
        except ValueError:
            continue
        raise AssertionError("accepted malformed moment code")
    k = torch.zeros(1, 8, 68, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.ones_like(k)
    q = k.new_zeros(1, 32, 64, 128)
    target = v.clone()
    target[:, :, 1:] += 2
    prior = bias.new_zeros(8, 128)
    shift = _response((k, target), (k, v), q, prior)
    torch.testing.assert_close(shift, torch.full_like(shift, 2 * .75**2 / (.75**2 + .125)))
    table = _pack(bias.expand(1, 2, 8, 128), gain.expand(1, 2, 8, 1))
    out = apply(frozen, "moments", [(k, v)], table)
    assert not k[:, :, 0].any() and (v[:, :, 0] == 1).all()
    x = frozen.rope(k[0, :, 1:].float(), *_rotation(frozen, out), inverse=True)
    torch.testing.assert_close(x, restored[:, None].expand_as(x), atol=.006, rtol=0)
    assert torch.equal(v[0, :, 1], (restored + 1.25).bfloat16())
