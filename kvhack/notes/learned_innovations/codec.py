import hashlib
import io
import os
import stat

import torch

from notes.learned_innovations import wire
from notes.wide_innovation.codec import serialize, sink
from solutions.v17_pca_allpos import rope

RATES = (1., 1.0625, 1.125, 1.1875, 1.25, 1.375, 1.5, 1.75, 2., 2.5, 3., 4.)
PIN = "76b9fde3293856d63f627fcb01ab85d1071720263a00d81a449874d5f09db7d0"
FIXED = 102605274
REF_BYTES = 149047
REF_PIN = "a480acd7ef7d9dc63e3627cf29e8f7ffe316b75a62d1463308d7a17e2d09813d"
FINE = tuple(i / 32 for i in range(32, 57)) + RATES[-4:]
WIDTHS = (512, 768) * 36


def sources(i):
    k = i - i % 2
    return [j for j in (k - 2, k - 1, k - 4, k - 3, k) if 0 <= j < i]


def schema():
    shapes = {}
    for i, width in enumerate(WIDTHS):
        layer, kind = i // 2, "kv"[i % 2]
        matrices = {"B" + kind + str(layer): (1024, width)}
        if i:
            matrices[f"A{layer}{kind}"] = (width, 224)
            matrices[f"Bm{layer}{kind}"] = (224, sum(WIDTHS[j] for j in sources(i)))
        for name, shape in matrices.items():
            shapes[name] = shape, torch.int8
            shapes[name + "_s"] = (shape[1],), torch.float16
    for kind in "kv":
        shapes["mu" + kind] = (36, 1024), torch.float16
        shapes["s" + kind] = (36,), torch.float32
    for name in ("mean", "std", "delta", "b", "be"):
        shapes[name] = (36, 1280), torch.float16 if name in ("mean", "std") else torch.float32
    return shapes


def load(path):
    for file, mode in ((path.parent, 0o700), (path, 0o400)):
        info = file.lstat()
        if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != mode or file.is_symlink():
            raise ValueError("unsafe asset permissions")
    if not path.is_file() or path.stat().st_size != FIXED:
        raise ValueError("wrong asset size")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != PIN:
        raise ValueError("wrong asset digest")
    tensors = torch.load(io.BytesIO(data), weights_only=True, map_location="cpu")
    expected = schema()
    if type(tensors) is not dict or tensors.keys() != expected.keys() or len(expected) != 437:
        raise ValueError("unexpected tensor set")
    for name, (shape, dtype) in expected.items():
        t = tensors[name]
        if (type(t) is not torch.Tensor or t.layout != torch.strided or t.device.type != "cpu"
                or tuple(t.shape) != shape or t.dtype != dtype or not t.is_contiguous() or t.storage_offset()
                or t.untyped_storage().nbytes() != t.nbytes or not torch.isfinite(t).all()):
            raise ValueError(f"invalid tensor {name}")
        if name in ("sk", "sv", "std", "delta", "b", "be") and not (t > 0).all():
            raise ValueError(f"invalid denominator {name}")
        if name.endswith("_s") and (t < 0).any():
            raise ValueError(f"invalid scale {name}")
    return {name: t.cuda().float() for name, t in tensors.items()}


def predict(history, i, a, parts):
    indices = sources(i)
    value = history[indices[0]] @ parts[0].T
    for j, part in zip(indices[1:], parts[1:], strict=True):
        value += history[j] @ part.T
    return value @ a.T


def positions(n, sample=False):
    rows = torch.arange(n, device="cuda")
    edge = rows[(rows < 4) | (rows >= n - 4)]
    middle = rows[4:n - 4] if n > 8 else rows[:0]
    if sample and len(middle) > 256:
        middle = middle[((2 * rows[:256] + 1) * len(middle)) // 512]
    return torch.cat((edge, middle)), len(edge)


def rotation(n):
    inv = (1e6 ** (-torch.arange(0, 128, 2, dtype=torch.float64) / 128)).float().cuda()
    angle = torch.arange(n, device="cuda")[:, None, None] * inv
    return angle.cos(), angle.sin()


def quantize_head(kv):
    return quantize(sink(kv))


def quantize(first):
    x = first.float()
    scale = (x.abs().amax(-1) / 127).clamp_min(1e-12).bfloat16()
    codes = (x / scale.float()[..., None]).round().clamp(-127, 127).to(torch.int8)
    return codes.numpy().tobytes() + scale.view(torch.uint8).numpy().tobytes()


def reference_head(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size != REF_BYTES:
        raise ValueError("invalid reference file")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != REF_PIN:
        raise ValueError("wrong reference digest")
    return quantize(torch.load(io.BytesIO(data), weights_only=True, map_location="cpu"))


def read_head(data):
    buf = torch.frombuffer(bytearray(data), dtype=torch.uint8)
    codes = buf[:73728].view(torch.int8).reshape(72, 8, 128)
    scale = buf[73728:].view(torch.bfloat16).reshape(72, 8, 1)
    if (codes == -128).any() or not torch.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("invalid first position")
    first = (codes.float() * scale).bfloat16()
    if not torch.isfinite(first).all():
        raise ValueError("first position overflow")
    return first.cuda()


def classes(step, b):
    return (16 * (step / b).log2()).round().clamp(-200, 200).short() + 200


class KVCompressor:
    def __init__(self, path, reference=None):
        self.reference = reference_head(reference) if reference is not None else None
        self.rates = FINE if reference is not None else RATES
        self.version = wire.REPACKED if reference is not None else wire.MAGIC
        t = load(path)
        self.units = []
        for i, width in enumerate(WIDTHS):
            layer, kind = i // 2, "kv"[i % 2]
            def matrix(name):
                return t[name] * t[name + "_s"]
            basis = matrix(f"B{kind}{layer}")
            factors = None
            if i:
                sizes = [WIDTHS[j] for j in sources(i)]
                factors = matrix(f"A{layer}{kind}"), matrix(f"Bm{layer}{kind}").split(sizes, 1)
            col = slice(0, 512) if kind == "k" else slice(512, 1280)
            self.units.append((basis, t["mu" + kind][layer], t["s" + kind][layer], factors,
                               *(t[key][layer, col] for key in ("mean", "std", "delta", "b", "be"))))

    def plan(self, rate):
        for *_, delta, b, be in self.units:
            step = rate * delta.double()
            keep = (b / step >= .02).nonzero().flatten()
            yield rate * delta, keep, classes(step * .25, be), classes(step[keep], b[keep])

    def project(self, kv, n):
        cos, sin = rotation(n)
        z = []
        for i, (basis, mu, scale, _, mean, *rest) in enumerate(self.units):
            x = kv[i // 2][i % 2][0].transpose(0, 1).float()
            if i % 2 == 0:
                x = rope(x, cos, sin, inverse=True)
            z.append((x.flatten(1) - mu) @ basis / scale - mean)
        return z

    def loop(self, n, rate_id, *, z=None, streams=None, sample=False, trace=None):
        order, edge = positions(n, sample)
        mid = len(order) - edge
        plan = list(self.plan(self.rates[rate_id]))
        edge_classes = torch.cat([p[2] for p in plan])
        active_classes = torch.cat([p[3] for p in plan])
        edge_g = edge_classes.repeat(edge - 1)
        mid_g = active_classes.repeat(mid)
        groups = torch.cat((edge_g, mid_g))
        writing = z is not None
        if writing:
            edges, middle = [], []
        else:
            q = wire.decode(*streams, groups)
            if trace is not None:
                self.q_digest = hashlib.sha256(q.cpu().numpy()).hexdigest()
            edges = q[:edge_g.numel()].view(edge - 1, sum(WIDTHS)).split(WIDTHS, 1)
            widths = [len(p[1]) for p in plan]
            middle = q[edge_g.numel():].view(mid, sum(widths)).split(widths, 1)
        history, clips, restored = {}, [], []
        if not writing:
            cos, sin = rotation(n)
        for i, ((basis, mu, scale, factors, mean, std, _, b, _), (step, keep, _, _)) in enumerate(zip(self.units, plan, strict=True)):
            pred = predict(history, i, *factors) if i else mean.new_zeros((len(order), WIDTHS[i]))
            if writing:
                error = z[i][order] - pred
                rounded = (error / step).round()
                rounded[:edge] = (error[:edge] / (step * .25)).round()
                rounded[0] = 0
                active = torch.zeros_like(step, dtype=torch.bool)
                active[keep] = True
                rounded[edge:] *= active
                clips.append((rounded.abs() > 32767).sum())
                codes = rounded.clamp(-32767, 32767).short()
                edges.append(codes[1:edge])
                middle.append(codes[edge:, keep])
            else:
                codes = torch.zeros_like(pred, dtype=torch.int16)
                codes[1:edge] = edges[i]
                codes[edge:, keep] = middle[i]
            correction = codes * step
            correction[:edge] *= .25
            decoded = pred + correction
            history[i] = decoded / std
            history.pop(i - 5, None)
            if trace is not None:
                if writing:
                    original = z[i][order]
                    omitted = ~active
                    trace.append((history[i], torch.stack((
                        original.square().sum(), (original - decoded).square().sum(), error.square().sum(),
                        error[edge:].abs().sum(), b.sum() * mid, omitted.sum() * mid,
                        ((error[edge:].abs() >= step * .5) & omitted).sum(), codes.count_nonzero(), clips[-1]))))
                else:
                    trace.append(history[i])
            if not writing:
                x = ((decoded + mean) * scale) @ basis.T + mu
                x = x.new_empty(x.shape).index_copy_(0, order, x).view(n, 8, 128)
                if i % 2 == 0:
                    x = rope(x, cos, sin)
                restored.append(x.bfloat16().transpose(0, 1).unsqueeze(0).contiguous())
        if not writing:
            return restored
        edge_q, mid_q = torch.cat(edges, 1).flatten(), torch.cat(middle, 1).flatten()
        if sample:
            cost = wire.estimate(edge_q, edge_g) + wire.estimate(mid_q, mid_g) * ((n - edge) / max(1, mid))
            return float(cost) + wire.HEAD + wire.LANES * 7 + wire.HEADER.size + 4 + 2048
        q = torch.cat((edge_q, mid_q))
        streams = wire.encode(q, groups)
        return streams, dict(active=len(active_classes), symbols=q.numel(), nonzero=int(q.count_nonzero()),
                             clipped=int(torch.stack(clips).sum()), escapes=len(streams[2]) // 2)

    def compress(self, kv, queries, info, *, trace=None, unit=False):
        n = kv[0][0].shape[2]
        if not 1 <= n <= 32768:
            raise ValueError("unsupported prefix length")
        head = quantize_head(kv)
        if self.reference is not None:
            raw = head
            head = wire.shrink(raw, self.reference)
            if wire.restore(head, self.reference) != raw:
                raise ValueError("first-row round trip failed")
        z = self.project(kv, n)
        estimates = []
        if unit:
            choices = [0]
        else:
            for j in range(len(self.rates)):
                estimates.append(self.loop(n, j, z=z, sample=True) + (len(head) - wire.HEAD))
                if estimates[-1] <= .97 * 244 * n:
                    break
            choices = [j]
            if j + 1 < len(self.rates):
                choices.append(min(j + 2, len(self.rates) - 1))
        for rate_id in choices:
            if trace is not None:
                trace.clear()
            streams, stats = self.loop(n, rate_id, z=z, trace=trace)
            packet = wire.pack(n, rate_id, head, streams, self.version)
            data = serialize(packet)
            if unit or len(data) <= 244 * n:
                self.last_stats = dict(**stats, accepted=stats["nonzero"] > 0, rate=self.rates[rate_id],
                                       estimates=estimates, retry=rate_id != choices[0], first_bytes=len(head),
                                       state_bytes=len(streams[0]), words=len(streams[1]), overhead=len(data) - len(packet),
                                       packet=hashlib.sha256(data).hexdigest())
                return packet
        raise ValueError("serialized packet exceeds cap")

    def decompress(self, packet, *, trace=None):
        n, rate_id, head, streams = wire.parse(packet, self.rates, self.version)
        if self.reference is not None:
            head = wire.restore(head, self.reference)
        first = read_head(head)
        restored = self.loop(n, rate_id, streams=streams, trace=trace)
        for i, tensor in enumerate(restored):
            tensor[0, :, 0] = first[i]
        return list(zip(restored[::2], restored[1::2], strict=True))
