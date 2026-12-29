"""Choose the physical BF16 reconstruction at each fixed side-group count."""

import hashlib
import io

import torch

from notes.lag_pq import attention, side


def _losses(entries, z, kv, approx, rotation):
    rope, cos, sin = rotation
    masks = torch.arange(16, device=z.device)
    losses = z.new_zeros(len(z), 16, dtype=torch.float64)
    work = torch.empty_like(z)
    for (layer, head), parts in entries.items():
        for kind, (start, mu, matrix) in parts.items():
            end = start + len(matrix)
            first = start // 96
            count = 1 + (end - 1) // 96 - first
            group = torch.arange(start, end, device=z.device) // 96 - first
            raw = approx[layer][kind][0, head, 1:]
            target = kv[layer][kind][0, head, 1:].double()
            # A head sees only the mask bits overlapping its synthesis columns.
            choices = []
            for bits in range(1 << count):
                keep = ((masks[bits] >> group) & 1).bool()
                coords = work[:, start:end]
                coords.copy_(z[:, start:end]).masked_fill_(~keep, 0)
                delta = coords @ matrix + mu
                if kind == 0:
                    delta = rope(delta[:, None], cos, sin)[:, 0]
                received = (raw.float() + delta).to(raw.dtype)
                choices.append((received.double() - target).square().sum(1))
            losses += torch.stack(choices, 1)[:, (masks >> first) & ((1 << count) - 1)]
    return losses


def _choose(losses, original):
    if not torch.isfinite(losses).all():
        raise ValueError("nonfinite mask loss")
    ids = torch.arange(16, device=losses.device)
    bits = (ids[:, None] >> torch.arange(4, device=losses.device)) & 1
    rows = torch.arange(len(losses), device=losses.device)
    old = (original.long() << torch.arange(4, device=losses.device)).sum(1)
    allowed = bits.sum(1) == original.sum(1, keepdim=True)

    def best(cost):
        value, index = cost.masked_fill(~allowed, torch.inf).min(1)
        return torch.where(value < cost[rows, old], index, old)

    joint = best(losses)
    single = losses[:, [1, 2, 4, 8]] - losses[:, :1]
    separate = best((single[:, None] * bits).sum(2))
    before, after, independent = (losses[rows, i] for i in (old, joint, separate))
    assert (after <= independent).all() and torch.equal(after < before, joint != old)
    return joint.byte().cpu(), dict(changed_rows=int((joint != old).sum()),
                                    interaction_rows=int((after < independent).sum()),
                                    mask_before=float(before.sum()), mask_after=float(after.sum()),
                                    singleton_loss=float(independent.sum()))


def _pack(ids, packed):
    code, table = packed
    mask = ids[::2].clone()
    mask[:len(ids) // 2] |= ids[1::2] << 4
    keep = side._mask(mask, len(ids))
    return mask, code.reshape(-1, 24)[keep.flatten()], table


def select(codec, base, wire, packed, restored, kv, approx, rotation):
    buf = io.BytesIO()
    torch.save((base, wire), buf)
    old = side._mask(wire[0], len(restored))
    losses = _losses(attention._heads(codec.side), restored, kv, approx, rotation)
    ids, stats = _choose(losses, old.to(restored.device))
    result = _pack(ids, packed) if stats["changed_rows"] else wire
    keep = side._mask(result[0], len(old))
    assert torch.equal(keep.sum(1), old.sum(1))
    actual = codec.unpack((base[0], result, None))
    assert torch.equal(actual.view(-1, 4, 96), restored.view(-1, 4, 96).masked_fill(~keep.cuda()[:, :, None], 0))
    codec.last_stats.update(original_sha256=hashlib.sha256(buf.getbuffer()).hexdigest(),
                            sparse_groups=len(wire[1]), **stats)
    return result


def check(frozen):
    masks = torch.arange(16, device="cuda")
    bits = ((masks[:, None] >> torch.arange(4, device="cuda")) & 1).bool()
    loss = (10 - (bits * torch.tensor([7, 6, 3, -6], device="cuda")).sum(1)).double().square()
    ids, stats = _choose(loss.repeat(16, 1), bits)
    assert ids[3] == 5 and stats["interaction_rows"] > 0
    for i, chosen in enumerate(ids.tolist()):
        costs = [float(loss[j]) for j in range(16) if j.bit_count() == i.bit_count()]
        assert chosen.bit_count() == i.bit_count() and loss[chosen] == min(costs)
    assert _choose(loss.new_zeros(16, 16), bits)[0].tolist() == list(range(16))
    code = torch.zeros(3, 96, dtype=torch.uint8)
    table = torch.ones(4, 384, dtype=torch.float16)
    wire = _pack(torch.tensor([0, 5, 15], dtype=torch.uint8), (code, table))
    assert wire[0].tolist() == [80, 15]
    z = side.unpack(wire, 4, frozen.Frozen.unpack, independent=True)
    assert torch.equal(z.view(3, 4, 96), bits[[0, 5, 15], :, None].expand(-1, -1, 96).float())
    signal = torch.zeros(1, 384, device="cuda")
    signal[0, ::96] = torch.tensor([8., 6.5, 1.125, 2.375], device="cuda")
    main = torch.tensor([248, 256], device="cuda", dtype=torch.bfloat16).view(1, 1, 1, 2)
    cache = torch.cat((main, main), dim=2)
    target = cache.clone()
    target[0, 0, 1, 0] = 264
    matrix = signal.new_zeros(384, 2)
    matrix[:, 1] = -1
    entries = {(0, 0): {0: (0, signal.new_tensor([0, -8]), matrix)}}
    rotation = frozen.rope, signal.new_zeros(1, 1, 1), signal.new_ones(1, 1, 1)
    errors = _losses(entries, signal, [(target,)], [(cache,)], rotation)
    assert errors[0, 3] == 36 and errors[0, 5] == 4 and errors[0, 10] == 0
    loss[0] = torch.nan
    try:
        _choose(loss.repeat(16, 1), bits)
    except ValueError:
        return
    raise AssertionError("nonfinite mask accepted")
