import math
import os

import torch

from solutions import v17_pca_allpos as pca
from solutions.v18_route import _pack_rans, _unpack_rans, _pack_sink, _unpack_sink

BASE_STEP = 2.45


def _layout(index):
    counts = torch.bincount(index)
    return counts, (counts[index] > 1).nonzero().flatten()


def _groups(rows, width, device):
    # Nearby PCA directions have similar scales. Share a table per eight columns.
    return (torch.arange(width, device=device, dtype=torch.int32) // 8).repeat(rows)


def _pack(q):
    if not q.numel():
        return None
    n, width = q.shape
    if q.abs().amax() > 32767:
        raise ValueError("coefficient outside the signed 16-bit range")
    groups = _groups(n, width, q.device)
    obj = pca.rans_encode(q.flatten(), groups, width // 8, streams=max(128, q.numel() // 1400))
    return _pack_rans(obj, torch.empty(0, dtype=torch.uint8))


def _unpack(packet, rows, width, dev):
    obj, _ = _unpack_rans(packet, dev)
    q = pca.rans_decode(obj, _groups(rows, width, dev))
    return q.reshape(rows, width).float()


def _tree(order, sizes, device, scales=None):
    if (not sizes or len(order) != sum(sizes) or min(sizes) < 1
            or sorted(order) != list(range(len(order)))):
        raise ValueError("invalid token group lengths or permutation")
    roots, levels = [], []
    at = 0
    for n in sizes:
        nodes = [(i, 1 if scales is None else scales[i] ** 2) for i in order[at:at + n]]
        at += n
        depth = 0
        while len(nodes) > 1:
            if depth == len(levels):
                levels.append([])
            parents = []
            for (i, p), (j, q) in zip(nodes[::2], nodes[1::2]):
                levels[depth].append((i, j, math.sqrt(p / (p + q)), math.sqrt(q / (p + q))))
                parents.append((i, p + q))
            if len(nodes) % 2:
                parents.append(nodes[-1])
            nodes = parents
            depth += 1
        roots.append(nodes[0][0])
    plan = []
    for level in levels:
        i, j, a, b = (torch.tensor(x, device=device) for x in zip(*level))
        plan.append((i, j, a[:, None], b[:, None]))
    return torch.tensor(roots, device=device), plan


def _rotate(z, plan):
    for i, j, a, b in plan:
        x, y = z[i], z[j]
        z[i], z[j] = a * x + b * y, b * x - a * y


def _plan(order, sizes, dev, flags, step):
    if flags is None:
        return _tree(order, sizes, dev), None
    if flags.dtype != torch.bool or flags.shape != (len(order),):
        raise ValueError("invalid priority bitmap")
    scales = [step / BASE_STEP if high else 1.0 for high in flags.tolist()]
    return _tree(order, sizes, dev, scales), torch.tensor(scales, device=dev)[:, None]


def _rate_step(bands, n, target):
    sample = bands[::math.ceil(len(bands) / 384)]
    sampled_positions = 4 * len(sample)
    sample = sample.reshape(len(sample), -1, 8).transpose(1, 2).reshape(len(sample) * 8, -1)
    budget = max(0, target - 22 - 125000 / n)
    lo, hi = 3.0, 9.0
    for _ in range(7):
        mid = (lo + hi) / 2
        symbols = (sample / mid).round().int()
        escapes = symbols.abs() > 127
        bits = pca.entropy_bits(symbols.masked_fill_(escapes, 128)) + 16 * int(escapes.sum())
        estimated = bits / (8 * sampled_positions)
        if estimated > budget:
            lo = mid
        else:
            hi = mid
    return hi


def _band_encode(z, step, target, dtype):
    n, width = z.shape
    perm = z.abs().mean(1).argsort()
    rows = torch.cat((z[perm], z.new_zeros((-n % 4, width))))
    bands = rows.view(4, -1, width).transpose(0, 1).reshape(-1, 4 * width)
    delta = _rate_step(bands, n, target) if target else step
    return perm.to(device="cpu", dtype=dtype), _pack((bands / delta).round().int()), delta


def _band_decode(perm, packet, delta, width, dev):
    n = len(perm)
    if sorted(perm.tolist()) != list(range(n)) or not 0 < delta < math.inf:
        raise ValueError("invalid magnitude bands")
    bands = _unpack(packet, (n + 3) // 4, 4 * width, dev)
    rows = bands.view(-1, 4, width).transpose(0, 1).reshape(-1, width)[:n]
    z = torch.empty_like(rows)
    z[perm.to(device=dev, dtype=torch.long)] = rows * delta
    return z


def _haar_encode(z, ids, step, value_scale, ranks, flags=None, target=None):
    tokens = ids.tolist()
    order = sorted(range(len(tokens)), key=lambda i: tokens[max(0, i - 7):i + 1][::-1])
    sizes = torch.unique_consecutive(ids[order], return_counts=True)[1].tolist()
    (roots, plan), scales = _plan(order, sizes, z.device, flags, step)
    if scales is not None:
        z.mul_(scales)
    _rotate(z, plan)
    dtype = torch.int16 if len(order) < 32768 else torch.int32
    layout = torch.tensor(order, dtype=dtype), torch.tensor(sizes, dtype=dtype)
    if target is not None:
        return (*layout, step, flags, _band_encode(z, step, target, dtype))
    base = _pack((z[roots] / (BASE_STEP if scales is None else step)).round().int())
    detail = None
    if plan:
        residual = z[torch.cat([level[1] for level in plan])]
        for v in residual.split(ranks, dim=1)[1::2]:
            v.div_(value_scale)
        detail = _pack((residual / step).round().int())
    body = (*layout, base, detail, step, value_scale)
    return body if flags is None else (*body, flags)


def _haar_decode(body, ranks, dev):
    if len(body) == 5:
        order, sizes, step, flags, bands = body
        (_, plan), scales = _plan(order.tolist(), sizes.tolist(), dev, flags, step)
        z = _band_decode(*bands, sum(ranks), dev)
        if len(order) != len(z) or scales is None:
            raise ValueError("invalid weighted band length or mask")
        _rotate(z, reversed(plan))
        return z.div_(scales)
    order, sizes, base, detail, step, value_scale, flags = (*body, None) if len(body) == 6 else body
    (roots, plan), scales = _plan(order.tolist(), sizes.tolist(), dev, flags, step)
    width = sum(ranks)
    z = torch.empty((len(order), width), device=dev)
    z[roots] = _unpack(base, len(roots), width, dev) * (BASE_STEP if scales is None else step)
    if plan:
        indices = torch.cat([level[1] for level in plan])
        residual = _unpack(detail, len(indices), width, dev) * step
        for v in residual.split(ranks, dim=1)[1::2]:
            v.mul_(value_scale)
        z[indices] = residual
    _rotate(z, reversed(plan))
    if scales is not None:
        z.div_(scales)
    return z


def _analysis(u, scale, queries, strength):
    if not strength:
        return u
    energy = []
    for q in queries:
        if q.ndim != 4 or q.shape[:2] != (1, 32) or not q.size(2) or q.size(3) != 128:
            raise ValueError("expected nonempty Qwen3-8B prefix queries")
        grouped = q[0].float().reshape(8, -1, 2, 64)
        energy.append(grouped.square().mean((1, 2)).repeat(1, 2))
    w = torch.stack(energy).flatten() * scale.square()
    w = w * (strength / w.mean().clamp_min(1e-8))
    weighted = w[:, None] * u
    gram = u.T @ weighted
    cross = weighted - u @ gram
    gram.diagonal().add_(1)
    return u + torch.linalg.solve(gram, cross.T).T


class KVCompressor:
    def __init__(self, model, tokenizer, *, step, boost, residual, haar=False, protect=None, project_only=False,
                 query_weight=0.0, target=None):
        if target is not None and (protect is None or not 0 <= target < math.inf):
            raise ValueError("magnitude bands require weighted mode and a nonnegative rate")
        self.target = target
        if not 0 <= query_weight < math.inf:
            raise ValueError("expected a finite nonnegative query weight")
        self.query_weight = query_weight
        if not (0 < step < math.inf and 0 < boost < math.inf) or (haar and not residual) or (not haar and boost < 1):
            raise ValueError("positive steps required and Haar requires residuals")
        if protect is not None and not (haar and boost == 1 and 0 <= protect <= 1 and step >= BASE_STEP):
            raise ValueError("weighted Haar needs a fraction in [0, 1] and a coarse step")
        self.project_only = project_only
        self.haar, self.protect = haar, protect
        self.pca = pca.KVCompressor(model, tokenizer)
        self.step, self.boost, self.residual = step, boost, residual
        self.seen = {}
        if (not haar and residual and boost > 1) or protect:
            asset = torch.load(os.environ["KVH_PCA_ASSETS"], map_location="cpu", weights_only=True)
            self.w, self.b = asset["w"], asset["b"]
            self.observe_prefill = self._observe

    def _observe(self, layer_idx, hidden_states, queries, keys, values):
        x = hidden_states[0]
        scores = torch.nn.functional.linear(x, self.w[layer_idx].to(x), self.b[layer_idx].to(x))
        self.seen[layer_idx] = scores.float().amax(-1)

    @torch.no_grad()
    def compress(self, kv, queries, info):
        seen, self.seen = self.seen, {}
        dev = kv[0][0].device
        n = kv[0][0].size(2)
        sink = _pack_sink(torch.stack([t[0, :, 0] for pair in kv for t in pair]))
        if n == 1:
            return (sink, None)
        ids = info["input_ids"][0, 1:].to(dev)
        if ids.numel() != n - 1:
            raise ValueError("prefix length mismatch")
        cos, sin = pca.rope_cos_sin(n, 128, dev)
        matrices = []
        body = [(k[:, :, 1:], v[:, :, 1:]) for k, v in kv]
        for m, mat in enumerate(self.pca._mats(dev)):
            layers = self.pca.blocks[m // 2]
            u = mat["U"]
            if m % 2 == 0 and self.query_weight and queries is not None:
                u = _analysis(u, mat["scale"], [queries[i] for i in layers], self.query_weight)
            x = pca.block_matrix(body, layers, m % 2, cos[1:], sin[1:])
            matrices.append(x.sub_(mat["off"]).div_(mat["scale"]) @ u)
        z = torch.cat(matrices, 1)
        if self.project_only:
            return sink, z.cpu()
        if self.haar:
            flags = None
            if self.protect is not None:
                flags = torch.zeros(len(z), device=dev, dtype=torch.bool)
                if self.protect:
                    priority = torch.stack(list(seen.values())).amax(0)[1:] if seen else z.norm(dim=1)
                    flags[priority.topk(max(1, round(self.protect * len(z)))).indices] = True
                    flags[:4] = True
                flags = flags.cpu()
            return sink, _haar_encode(z, ids, self.step, self.boost, [x.size(1) for x in matrices], flags, self.target)
        _, index = torch.unique(ids, return_inverse=True)
        counts, repeat = _layout(index)
        mean = z.new_zeros((len(counts), z.size(1))).index_add_(0, index, z)
        mean.div_(counts[:, None])
        base = (mean / BASE_STEP).round().int()
        detail = flags = None
        if self.residual and repeat.numel():
            # Subtract exactly what the decoder will use, including dictionary quantization.
            delta = z[repeat] - base[index[repeat]].float() * BASE_STEP
            if self.boost > 1:
                priority = (torch.stack(list(seen.values())).amax(0)[1:][repeat]
                            if seen else delta.norm(dim=1))
                flags = torch.zeros_like(priority, dtype=torch.bool)
                flags[priority.topk(max(1, round(0.20 * len(repeat)))).indices] = True
                delta[flags] *= self.boost
                flags = flags.cpu()
            detail = _pack((delta / self.step).round().int())
        idx = index.to(torch.int16 if len(counts) <= 32768 else torch.int32).cpu()
        return sink, (idx, _pack(base), detail, flags, self.step, self.boost)

    @staticmethod
    def _dictionary_decode(body, ranks, dev):
        idx, base, detail, flags, step, boost = body
        index = idx.to(device=dev, dtype=torch.long)
        counts, repeat = _layout(index)
        z = _unpack(base, len(counts), sum(ranks), dev)[index] * BASE_STEP
        if detail is not None:
            delta = _unpack(detail, len(repeat), sum(ranks), dev) * step
            if flags is not None:
                delta[flags.to(dev)] /= boost
            z[repeat] += delta
        return z

    @torch.no_grad()
    def decompress(self, packet):
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        sink, body = packet
        first = _unpack_sink(sink).to(dev).unflatten(0, (-1, 2))
        if body is None:
            return [tuple(t[None, :, None] for t in layer) for layer in first]
        mats = self.pca._mats(dev)
        ranks = [mat["U"].size(1) for mat in mats]
        if self.project_only:
            z = body.to(dev)
        else:
            z = (_haar_decode if self.haar else self._dictionary_decode)(body, ranks, dev)
        cos, sin = pca.rope_cos_sin(len(z) + 1, 128, dev)
        out = [[None, None] for _ in first]
        for m, (codes, mat) in enumerate(zip(z.split(ranks, dim=1), mats, strict=True)):
            layers, kind = self.pca.blocks[m // 2], m % 2
            x = (codes @ mat["U"].T).mul_(mat["scale"]).add_(mat["off"])
            for layer, rows in zip(layers, x.view(len(z), len(layers), 8, 128).unbind(1), strict=True):
                if kind == 0:
                    rows = pca.rope(rows, cos[1:], sin[1:])
                full = torch.cat((first[layer, kind, None], rows.to(first.dtype)))
                out[layer][kind] = full.transpose(0, 1).unsqueeze(0).contiguous()
        return [tuple(pair) for pair in out]
