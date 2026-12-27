import torch
from transformers import DynamicCache


class WriteCache(DynamicCache):
    writes = None

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        if self.writes is not None:
            if (2 * layer_idx != len(self.writes) or key_states.shape != (1, 8, 64, 128)
                    or value_states.shape != key_states.shape):
                raise ValueError("invalid probe write")
            # Only the pre-concatenation tensors are small and on the path to the logits.
            self.writes.extend((key_states, value_states))
        return super().update(key_states, value_states, layer_idx, *args, **kwargs)

    def finish(self, length):
        if len(self.writes) != 72 or any(layer.keys.size(2) != length or layer.values.size(2) != length
                                        for layer in self.layers):
            raise ValueError("incomplete probe writes")
        self.writes = None


def _rows(writes):
    # Row 62 predicts the final token. Row 63 cannot affect a scored prediction.
    return torch.stack(writes).view(-1, 2, 8, 64, 128)[:, :, :, :63].float()


def _energy(rows):
    k, v = rows.square().sum(-2).unbind(1)
    real, imag = k.chunk(2, -1)
    return torch.cat((real + imag, v), -1)


def _weights(grads):
    energy = _energy(_rows(grads))
    energy[..., :64] *= .5
    return energy / 63


def _penalty(error, weights):
    total = (_energy(error) * weights).sum()
    return torch.where(total == 0, 1., total).sqrt() * (total != 0)


class Match:
    def __init__(self, teacher):
        # Layer zero writes precede the first read of the compressed prefix.
        self.target = _rows(teacher[2:]).detach()
        self.weights = None
        self.history = []

    def gradient(self, loss, point, writes):
        writes = writes[2:]
        if self.weights is None:
            grad, *grads = torch.autograd.grad(loss, (point, *writes))
            self.weights = _weights(grads)
            with torch.no_grad():
                penalty = _penalty(_rows(writes) - self.target, self.weights)
        else:
            penalty = _penalty(_rows(writes) - self.target, self.weights)
            grad, = torch.autograd.grad(loss + penalty, point)
        self.history.append(torch.stack((loss.detach(), penalty.detach())))
        return grad

    def report(self, stats):
        history = torch.stack(self.history)
        if not torch.isfinite(history).all():
            raise ValueError("nonfinite probe loss")
        stats.update(write_groups=int((self.weights > 0).sum()), write_losses=history.tolist())


@torch.enable_grad()
def check():
    x = torch.ones(1, 8, 64, 128, device="cuda")
    cache = WriteCache()
    cache.update(x, x, 0)
    cache.writes = []
    t = x.new_tensor(2., requires_grad=True)
    k, v = cache.update(t * x, 3 * t * x, 0)
    dt, dk, dv = torch.autograd.grad(k.sum() + v.sum(), (t, *cache.writes))
    assert dt == 4 * x.numel() and (dk == 1).all() and (dv == 1).all()
    for action in (lambda: cache.update(x, x, 0), lambda: cache.finish(128)):
        try:
            action()
        except ValueError:
            continue
        raise AssertionError("invalid write sequence accepted")
    g = torch.zeros_like(x)
    g[:, :, :63, 0] = 2
    g[:, :, 63] = 100
    weights = _weights([g, x])
    assert (weights[..., 0] == 2).all() and not weights[..., 1:64].any() and (weights[..., 64:] == 1).all()
    error = _rows([g, x]).requires_grad_()
    expected = (8 * 63 * (2 * 4 + 128)) ** .5
    torch.testing.assert_close(_penalty(error, weights), x.new_tensor(expected))
    rotated = error.detach().clone()
    rotated[:, 0] = rotated[:, 0].roll(64, -1)
    assert _penalty(rotated, weights) == _penalty(error, weights)
    for loss in (_penalty(0 * error, weights), _penalty(error, 0 * weights)):
        assert loss == 0 and not torch.autograd.grad(loss, error)[0].any()
