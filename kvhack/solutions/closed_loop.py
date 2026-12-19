"""Causal DPCM of full pre-RoPE KV. Both sides feed back the same decoded rows."""
import torch

from solutions.palu_ar2 import fit_pair
from solutions.v17_pca_allpos import rope, rope_cos_sin

# Positive Lloyd-Max levels for a standard normal. Sign and magnitude share a code.
LEVELS = ((0.797885,), (0.45278, 1.51042), (0.24509, 0.75601, 1.34391, 2.15195),
          (0.12840, 0.38805, 0.65676, 0.94234, 1.25623, 1.61805, 2.06902, 2.73259))


def allocate(energy, bits):
    """Spend each bit on the largest remaining Gaussian distortion reduction."""
    if not 0 < bits <= 4 * energy.numel():
        raise ValueError("invalid bit budget")
    gains = energy[..., None] * energy.new_tensor([.63662, .24590, .08293, .02505])
    chosen = gains.flatten().topk(bits).indices // 4
    return torch.bincount(chosen, minlength=energy.numel()).reshape_as(energy)


def quantize(z, widths):
    planes = []
    for bits, cols in enumerate(widths, 1):
        if not cols:
            continue
        v = z[:, cols]
        levels = v.new_tensor(LEVELS[bits - 1])
        table = torch.cat((-levels.flip(0), levels))
        code = torch.bucketize(v.contiguous(), (table[1:] + table[:-1]) / 2).byte()
        planes.extend((code >> i) & 1 for i in range(bits))
    return planes


def recover(planes, widths, like):
    z = torch.empty_like(like)
    for bits, cols in enumerate(widths, 1):
        if cols:
            code = sum(next(planes).long() << i for i in range(bits))
            levels = z.new_tensor(LEVELS[bits - 1])
            z[:, cols] = torch.cat((-levels.flip(0), levels))[code]
    return z


def prediction(history, pair):
    if pair is None:
        return 0
    left, right = pair
    z = torch.cat(history[-(left.shape[0] // 2048):], dim=1)
    return (z @ left.float()) @ right.float()


def basis(error):
    _, s, v = torch.svd_lowrank(error, q=144, niter=2)
    return s[:128].square(), v[:, :128].half().contiguous()


def fit(rows, lag, scale, bits):
    """Fit in decoding order. Reallocate once from the measured innovation spectra."""
    if lag not in (0, 1, 2) or bits % 8:
        raise ValueError("unsupported history length or unaligned payload")
    means = rows.mean(1)
    budgets = [bits // len(rows) + int(i < bits % len(rows)) for i in range(len(rows))]
    for iteration in range(2):
        history, params, spectra = [], [], []
        for i, row in enumerate(rows):
            x = (row - means[i]) * scale[i]
            pair = None
            if lag and history:
                pair = fit_pair(torch.cat(history[-lag:], 1), x, 160)
            pred = prediction(history, pair)
            error = x - pred
            power, u = basis(error)
            spectra.append(power)
            counts = plan[i] if iteration else allocate(power, budgets[i])
            cols = (counts > 0).nonzero().flatten()
            u = u[:, cols].contiguous()
            counts = counts[cols]
            widths = [(counts == b).nonzero().flatten().tolist() for b in range(1, 5)]
            scores = error @ u.float()
            std = scores.square().mean(0).sqrt().clamp_min(1e-6)
            planes = quantize(scores / std, widths)
            recon = recover(iter(planes), widths, scores) * std
            history.append(pred + recon @ u.float().T)
            history = history[-2:]
            params.append((pair, u, std, widths))
        if not iteration:
            plan = allocate(torch.stack(spectra), bits)
    return means, scale, params


def pack(planes):
    raw = torch.cat(planes, 1).unflatten(1, (-1, 8))
    return sum(raw[:, :, b] << b for b in range(8)).contiguous()


class KVCompressor:
    def __init__(self, path):
        self.mean, self.scale, self.params = torch.load(path, weights_only=True, map_location="cuda")
        self.splits = [len(cols) for *_, widths in self.params
                       for b, cols in enumerate(widths, 1) if cols for _ in range(b)]

    def _loop(self, n, rows=None, packed=None, trace=None):
        outputs, history, planes = [], [], []
        if packed is not None:
            raw = torch.stack([(packed >> b) & 1 for b in range(8)], 2).flatten(1)
            stream = iter(raw.split(self.splits, 1))
        for i, (pair, u, std, widths) in enumerate(self.params):
            pred = prediction(history, pair)
            if rows is not None:
                x = (next(rows) - self.mean[i]) * self.scale[i]
                current = quantize(((x - pred) @ u.float()) / std, widths)
                planes.extend(current)
                stream = iter(current)
            z = recover(stream, widths, std.expand(n, -1))
            state = pred + (z * std) @ u.float().T
            if trace is not None:
                trace.append(state)
            history.append(state)
            history = history[-2:]
            if packed is not None:
                outputs.append(state / self.scale[i] + self.mean[i])
        return pack(planes) if rows is not None else outputs

    def compress(self, kv, queries, info, *, trace=None):
        sink = torch.stack([torch.stack([x[0, :, 0] for x in pair]) for pair in kv])
        n = kv[0][0].shape[2]
        if n == 1:
            return sink, None
        c, s = rope_cos_sin(n, 128, sink.device)

        def rows():
            for key, value in kv:
                k = rope(key[0, :, 1:].transpose(0, 1).float(), c[1:], s[1:], inverse=True)
                yield torch.cat((k.flatten(1), value[0, :, 1:].transpose(0, 1).flatten(1)), 1)

        return sink, self._loop(n - 1, rows=rows(), trace=trace)

    def decompress(self, wire):
        sink, packed = wire
        sink = sink.to(self.mean.device)
        if packed is None:
            return [tuple(x[None, :, None] for x in pair) for pair in sink]
        packed = packed.to(self.mean.device)
        n = len(packed) + 1
        c, s = rope_cos_sin(n, 128, sink.device)
        out = []
        for first, x in zip(sink, self._loop(n - 1, packed=packed)):
            k, v = x.view(n - 1, 2, 8, 128).unbind(1)
            k = rope(k, c[1:], s[1:])
            out.append(tuple(torch.cat((a[None], b.to(a.dtype)), 0).transpose(0, 1)[None].contiguous()
                             for a, b in zip(first, (k, v))))
        return out
