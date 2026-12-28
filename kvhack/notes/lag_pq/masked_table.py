import hashlib
import io

import torch

from notes.lag_pq import attention, side


def _symbols(wire, n, decode):
    mask, data, _ = wire
    # The identity table reserves zero for absent features, including absent symbol 0.
    levels = torch.arange(1, 5, dtype=torch.float16)[:, None].repeat(1, 384)
    return side.unpack((mask, data, levels), n, decode, independent=True).long()


def _fit(symbols, table, matrix, target):
    x = (symbols[:, None] == torch.arange(1, 5, device=symbols.device)[None, :, None]).flatten(1).double()
    a = matrix.double().repeat(4, 1)
    old = table.flatten().double()
    residual = target.double() - (x * old) @ a
    g = (x * (residual @ a.T)).sum(0)
    h = (x.T @ x) * (a @ a.T)
    values, vectors = torch.linalg.eigh(h)
    keep = values > values[-1].clamp_min(0) * 1e-6
    u = vectors[:, keep]
    delta = u @ ((u.T @ g) / values[keep])
    trial = torch.where(h.diagonal() > 0, old + delta, old).half().view_as(table)
    return trial if torch.isfinite(trial).all() else table


def refit(codec, base, wire, kv, approx, cos, sin):
    stream = io.BytesIO()
    torch.save((base, wire), stream)
    stats = codec.last_stats
    stats.update(original_sha256=hashlib.sha256(stream.getbuffer()).hexdigest(), table_cells=0,
                 table_heads=0, rows_better=0, rows_worse=0, table_k_before=0., table_k_after=0.,
                 table_v_before=0., table_v_after=0.)
    mask, data, table = wire
    symbols = _symbols(wire, base[0], codec.frozen_ops.Frozen.unpack)
    levels = table.cuda()
    z = codec.unpack((base[0], wire, None))
    proposal = z.clone()
    rope = codec.frozen_ops.rope
    for (layer, head), entries in attention._heads(codec.side).items():
        for kind, (start, mu, matrix) in entries.items():
            cols = slice(start, start + len(matrix))
            target = kv[layer][kind][0, head, 1:].float()
            raw = approx[layer][kind][0, head, 1:].float()
            error = target - raw
            if kind == 0:
                error = rope(error[:, None], cos, sin, inverse=True)[:, 0]
            ids = symbols[:, cols]
            trial = _fit(ids, levels[:, cols], matrix, error - mu)
            proposal[:, cols] = trial.float().gather(0, (ids - 1).clamp_min(0)).masked_fill(ids == 0, 0.)

            def loss(coords):
                update = coords[:, cols] @ matrix + mu
                if kind == 0:
                    update = rope(update[:, None], cos, sin)[:, 0]
                return ((raw + update).bfloat16().double() - target.double()).square().sum(1)

            before, after = loss(z), loss(proposal)
            name = "table_v" if kind else "table_k"
            stats[name + "_before"] += float(before.sum())
            if after.sum() < before.sum():
                stats["table_heads"] += 1
                stats["rows_better"] += int((after < before).sum())
                stats["rows_worse"] += int((after > before).sum())
                levels[:, cols] = trial
            else:
                after = before
                proposal[:, cols] = z[:, cols]
            stats[name + "_after"] += float(after.sum())
    result = mask, data, levels.cpu()
    stats["table_cells"] = int((result[2] != table).sum())
    assert torch.equal(codec.unpack((base[0], result, None)), proposal)
    return result


def check(frozen):
    mask = torch.tensor([0x21, 3], dtype=torch.uint8)
    wire = mask, torch.zeros(4, 24, dtype=torch.uint8), torch.ones(4, 384, dtype=torch.float16)
    symbols = _symbols(wire, 4, frozen.Frozen.unpack)
    assert symbols[:, 95:97].tolist() == [[1, 0], [0, 1], [1, 1]]
    old = torch.ones(4, 2, device="cuda", dtype=torch.float16)
    matrix = torch.tensor([[1., 0.], [1., 1.]], device="cuda")
    target = torch.tensor([[-1., 1.]], device="cuda")
    both = symbols[2:, 95:97]
    fit = _fit(both, old, matrix, target)
    assert fit[0].tolist() == [-2., 1.] and torch.equal(fit[1:], old[1:])
    only = _fit(symbols[1:2, 95:97], old, matrix, target)
    assert only[0].tolist() == [1., 0.]
    assert torch.equal(_fit(both * 0, old, matrix, target), old)
    assert torch.equal(_fit(both, old, matrix, target * 1e6), old)
    dependent = _fit(both, old, matrix[:1].expand(2, -1), target)
    assert dependent[0].tolist() == [-.5, -.5]
    assert torch.equal(_fit(both, old, matrix, matrix.sum(0, keepdim=True)), old)
