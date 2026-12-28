import hashlib
import io

import numpy as np
import torch

from notes.lag_pq import anchor
from notes.wide_innovation import wire
from solutions.palu_ar2 import fit_pair
from solutions.v17_pca_allpos import rope, rope_cos_sin


def quantize(matrix):
    step = matrix.abs().amax(0).clamp_min(1e-12) / 127
    return (matrix / step).round().clamp(-127, 127).to(torch.int8).contiguous(), step


def expand(pair):
    q, step = pair
    return q.float() * step


def sources(history, i):
    return torch.cat(history[-(4 + i % 2):], 1) if history else None


def predict(unit, source, n):
    if source is None:
        return unit["bias"].expand(n, -1).clone()
    return (source @ expand(unit["left"])) @ expand(unit["right"]).T + unit["bias"]


def feedback(history, unit, z):
    history.append((z - unit["center"]) * unit["inv"])
    del history[:-5]


def correct(unit, pred, indices, codes):
    if not indices.numel():
        return pred
    level = unit["levels"][codes & 3, indices % pred.shape[1]]
    pred.view(-1)[indices] += torch.where(codes >= 4, -level, level)
    return pred


def select(unit, error, budget):
    count = wire.capacity(error.numel(), budget)
    mag = error.abs()
    levels = unit["levels"]
    best = levels[0] * (2 * mag - levels[0])
    for a in levels[1:]:
        best = torch.maximum(best, a * (2 * mag - a))
    gain, index = (best * unit["weight"]).flatten().topk(count, sorted=False)
    index = index[gain > 0].sort().values
    values = error.flatten()[index]
    choices = levels[:, index % error.shape[1]]
    codes = (choices - values.abs()).abs().argmin(0) + 4 * (values < 0).long()
    return index, codes


def envelopes(shares, budget):
    total = sum(shares)
    used = 0
    for share in shares:
        used += share
        yield int(budget * used / total)


def fit(train, scale, reference):
    n = train.shape[1]
    centered = train - train.mean(1, keepdim=True)
    impact = (centered.square().mean(1) * scale.square()).reshape(72, 1024)
    shares = impact.mean(1).sqrt().tolist()
    history, units = [], []
    used = 0
    for i, (d, limit) in enumerate(zip(wire.WIDTHS, envelopes(shares, 240 * n), strict=True)):
        x = train[i // 2].chunk(2, 1)[i % 2]
        mean = x.mean(0)
        s = scale[i // 2].chunk(2)[i % 2].clone()
        x = (x - mean) * s
        _, vectors = torch.linalg.eigh(x.T @ x)
        basis = quantize(vectors[:, -d:].flip(1))
        u = expand(basis)
        z = x @ u
        weight = impact[i] @ u.square()
        unit = dict(mean=mean, scale=s, basis=basis, weight=weight.clamp_min(weight.mean() * .05),
                    bias=z.mean(0))
        h = sources(history, i)
        if h is not None:
            left, right = fit_pair(h, z - unit["bias"], 64)
            unit.update(left=quantize(left.float()), right=quantize(right.float().T))
        pred = predict(unit, h, n)
        error = z - pred
        rms = error.square().mean(0).sqrt().clamp_min(1e-6)
        unit["levels"] = rms[None] * rms.new_tensor([.85, 1.8, 3.5, 7.0])[:, None]
        index, codes = select(unit, error, limit - used)
        used += wire.size(n * d, index.numel())[2]
        decoded = correct(unit, pred, index, codes)
        unit.update(center=decoded.mean(0), inv=decoded.std(0).maximum(.1 * rms).reciprocal())
        feedback(history, unit, decoded)
        if not torch.isfinite(history[-1]).all():
            raise ValueError("nonfinite calibration history")
        units.append(unit)
    return dict(version=wire.MAGIC.decode(), units=units, shares=shares, reference=reference)


def sink(kv):
    return torch.stack([t[0, :, 0] for pair in kv for t in pair]).cpu().contiguous()


def serialize(packet):
    buf = io.BytesIO()
    torch.save(packet, buf)
    return buf.getvalue()


class KVCompressor:
    def __init__(self, path, digest):
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("asset mismatch")
        asset = torch.load(path, map_location="cuda", weights_only=True)
        if asset["version"] != wire.MAGIC.decode() or len(asset["units"]) != 72:
            raise ValueError("wrong codec")
        self.units = asset["units"]
        self.shares = asset["shares"]
        self.reference = asset["reference"].cpu()

    def compress(self, kv, queries, info, *, trace=None):
        n = kv[0][0].shape[2]
        if not 1 <= n <= wire.MAX_N:
            raise ValueError("unsupported length")
        first = anchor.pack(sink(kv), self.reference).view(torch.uint8).numpy().tobytes()
        budget = 244 * n - wire.HEADER.size - len(first) - 2048
        if budget < 0:
            raise ValueError("metadata exceeds budget")
        cos, sin = rope_cos_sin(n, 128, "cuda")
        history, bodies, counts = [], [], []
        paid = clipped = 0
        for i, (unit, limit) in enumerate(zip(self.units, envelopes(self.shares, budget), strict=True)):
            x = kv[i // 2][i % 2][0].transpose(0, 1).float()
            if i % 2 == 0:
                x = rope(x, cos, sin, inverse=True)
            x = x[1:].flatten(1) - unit["mean"]
            u = expand(unit["basis"])
            z = (x * unit["scale"]) @ u
            pred = predict(unit, sources(history, i), n - 1)
            error = z - pred
            index, codes = select(unit, error, limit - paid)
            body = wire.pack(z.numel(), index.cpu().numpy(), codes.cpu().numpy())
            counts.append(index.numel())
            bodies.append(body)
            paid += len(body)
            clipped += int((error.flatten()[index].abs() > unit["levels"][-1, index % z.shape[1]]).sum())
            if trace is not None:
                only = pred.clone()
            decoded = correct(unit, pred, index, codes)
            feedback(history, unit, decoded)
            if trace is not None:
                energies = [x.square().sum()] + [(x - t @ u.T / unit["scale"]).square().sum()
                                                for t in (only, z, decoded)]
                energies.extend([error.square().sum(), error.flatten()[index].square().sum()])
                trace.append((decoded, torch.stack(energies)))
        header = wire.HEADER.pack(wire.MAGIC, n, len(first), *counts)
        packet = torch.from_numpy(np.frombuffer(bytearray(header + first + b"".join(bodies)), np.uint8))
        data = serialize(packet)
        if paid > budget or len(data) > 244 * n:
            raise ValueError("serialized packet exceeds cap")
        self.last_stats = dict(accepted=bool(sum(counts)), counts=counts, clipped=clipped, first_bytes=len(first),
                               body_bytes=paid, overhead=len(data) - len(packet), packet=hashlib.sha256(data).hexdigest())
        return packet

    def decompress(self, packet, *, trace=None):
        if (not isinstance(packet, torch.Tensor) or packet.dtype != torch.uint8 or packet.ndim != 1
                or packet.device.type != "cpu" or not packet.is_contiguous() or packet.numel() > 244 * wire.MAX_N):
            raise ValueError("invalid packet")
        n, first, bodies = wire.parse(packet.numpy().tobytes())
        first = torch.frombuffer(bytearray(first), dtype=torch.uint8)
        if first.numel() == self.reference.nbytes:
            first = first.view(torch.bfloat16).reshape_as(self.reference)
        first = anchor.unpack(first, self.reference).cuda()
        cos, sin = rope_cos_sin(n, 128, "cuda")
        history, output = [], []
        for i, (unit, (index, codes)) in enumerate(zip(self.units, bodies, strict=True)):
            pred = predict(unit, sources(history, i), n - 1)
            z = correct(unit, pred, torch.from_numpy(index).cuda(), torch.from_numpy(codes).cuda())
            feedback(history, unit, z)
            if trace is not None:
                trace.append(z)
            x = (z @ expand(unit["basis"]).T / unit["scale"] + unit["mean"]).view(n - 1, 8, 128)
            if i % 2 == 0:
                x = rope(x, cos[1:], sin[1:])
            output.append(torch.cat((first[i:i+1], x.bfloat16())).transpose(0, 1)[None].contiguous())
        return list(zip(output[::2], output[1::2], strict=True))
