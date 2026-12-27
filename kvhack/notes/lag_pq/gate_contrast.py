import torch

from notes.lag_pq import channel, response


class Gate:
    def __init__(self, decoded):
        self.mean = torch.stack([k[0, :, 1:-64].float().mean(1) for k, _ in decoded])
        if self.mean.shape != (36, 8, 128) or not torch.isfinite(self.mean).all():
            raise ValueError("invalid middle key means")
        self.free = torch.zeros_like(self.mean, requires_grad=True)
        self.flip = None

    def shift(self, point):
        if self.flip is None:
            return self.mean * self.free
        return (-2 * self.mean * point[:, 0]) * self.flip[..., None]

    def choose(self, grad, common, stats):
        # The ordinary gradient already contains one copy of the common component.
        normal = grad[:, 0]
        reverse = normal - 2 * common
        a, b = normal.abs().sum(-1), reverse.abs().sum(-1)
        if not torch.isfinite(a + b).all():
            raise ValueError("nonfinite gate gradient")
        self.flip = b > a
        stats.update(gate_proposed=int(self.flip.sum()), gate_l1=float(a.double().sum()),
                     gate_best=float(torch.maximum(a, b).double().sum()), gate_sent=0, gate_bytes=0)
        return torch.stack((torch.where(self.flip[..., None], reverse, normal), grad[:, 1]), 1)

    def effective(self, decoded, code):
        delta = channel.offsets(code.to(self.mean.device))
        shift = self.shift(delta)
        active = []
        for i, (k, _) in enumerate(decoded):
            x = k[0, :, 1:-64].float() * (1 + delta[i, 0, :, None])
            active.append(((x + shift[i, :, None]).to(k.dtype) != x.to(k.dtype)).any((1, 2)))
        return torch.stack(active)

    def validate(self, decoded, code):
        if not torch.equal(self.effective(decoded, code), self.flip):
            raise ValueError("ineffective gate flags")

    def packet(self, decoded, body, code, limit, stats):
        plain = body, code
        if not self.flip.any():
            return plain
        mask = self.effective(decoded, code).cpu()
        if not mask.any():
            return plain
        bits = (mask.long() << torch.arange(8)).sum(1).byte()
        packet = body, code, bits
        size = response._size(packet)
        assert size <= limit
        stats.update(gate_sent=int(mask.sum()), gate_bytes=size - response._size(plain))
        return packet

    def restore(self, bits):
        if (not isinstance(bits, torch.Tensor) or bits.device.type != "cpu" or bits.dtype != torch.uint8
                or bits.shape != (36,) or not bits.is_contiguous() or not bits.any()):
            raise ValueError("invalid gate flags")
        self.flip = ((bits[:, None] >> torch.arange(8)) & 1).bool().to(self.mean.device)


def verify(decoded, restored, packet, queries, stats):
    if len(packet) == 2:
        assert stats["gate_sent"] == stats["gate_bytes"] == 0
        return
    _, code, bits = packet
    gate = Gate(decoded)
    gate.restore(bits)
    delta = channel.offsets(code.to(gate.mean.device))
    shift = gate.shift(delta)
    plain = channel.apply(decoded, code, channel.PROFILES["copy_both"])
    metrics = []
    for i, ((k, v), (new, value), query) in enumerate(zip(plain, restored, queries, strict=True)):
        assert torch.equal(v, value)
        changed = (k != new).any((0, 2, 3))
        assert torch.equal(changed, gate.flip[i])
        q = query[0, :, -16:].reshape(8, -1, 128).float() * (128 ** -.5)
        predicted = (q * shift[i, :, None]).sum(-1)
        diff = new[0, :, 1:-64].float() - k[0, :, 1:-64].float()
        actual = q @ diff.transpose(1, 2)
        metrics.append(torch.stack((predicted.abs().amax(), (actual.mean(-1) - predicted).abs().amax(),
                                    (actual.amax(-1) - actual.amin(-1)).amax())))
    peaks = torch.stack(metrics).amax(0)
    assert torch.isfinite(peaks).all() and int(gate.flip.sum()) == stats["gate_sent"]
    stats.update(zip(("gate_shift", "gate_round_error", "gate_spread"), peaks.tolist(), strict=True))


@torch.enable_grad()
def check():
    x = torch.ones(1, 8, 193, 128, device="cuda", dtype=torch.bfloat16)
    x[:, :, 1:65] = 3
    cache = [(x, x)] * 36
    gate = Gate(cache)
    assert (gate.mean == 2).all()
    point = gate.mean.new_zeros(36, 2, 8, 128, requires_grad=True)
    kinds = channel.PROFILES["copy_both"]
    y = channel.transform(cache, point, kinds, gate=gate)[0][0]
    loss = y[0, 0, 1, 0] - 3 * y[0, 0, 65, 0]
    grad, common = torch.autograd.grad(loss, (point, gate.free))
    assert grad[0, 0, 0, 0] == 0 and common[0, 0, 0] == -4
    stats = {}
    chosen = gate.choose(grad, common, stats)
    assert stats["gate_proposed"] == 1 and chosen[0, 0, 0, 0] == 8
    fixed = channel.transform(cache, point, kinds, gate=gate)[0][0]
    grad, = torch.autograd.grad(fixed[0, 0, 1, 0] - 3 * fixed[0, 0, 65, 0], point)
    assert torch.equal(grad, chosen)
    delta = torch.zeros_like(point)
    delta[:, 0] = .1
    code = channel.pack(delta)
    plain = channel.apply(cache, code, kinds)
    new = channel.apply(cache, code, kinds, gate=gate)
    assert torch.equal(plain[0][1], new[0][1])
    diff = (new[0][0] - plain[0][0]).float()
    assert not diff[:, 1:].any() and not diff[:, :, :1].any() and not diff[:, :, -64:].any()
    torch.testing.assert_close(diff[:, :1, 1:-64], torch.full_like(diff[:, :1, 1:-64], -.4), atol=.018, rtol=0)
    assert len(gate.packet(cache, (), channel.pack(point), 100000, stats)) == 2
    bits = gate.packet(cache, (), code, 100000, stats)[2]
    assert bits.tolist() == [1] + [0] * 35
    gate.restore(bits)
    gate.validate(cache, code)
    gate.flip.fill_(True)
    bits = gate.packet(cache, (), code, 100000, stats)[2]
    assert bits.tolist() == [255] * 36
    gate.restore(bits)
    assert gate.flip.all()
    try:
        gate.validate(cache, channel.pack(point))
    except ValueError:
        pass
    else:
        raise AssertionError("ineffective flags accepted")
    for bad in (bits[:-1], bits.float(), bits.cuda(), bits * 0, None):
        try:
            gate.restore(bad)
        except ValueError:
            continue
        raise AssertionError("invalid gate flags accepted")
