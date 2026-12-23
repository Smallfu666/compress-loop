import torch

from notes.lag_pq import predictor, value


PROFILES = ("matched_now", "neighbors", "interactions")


def width(name):
    if name not in PROFILES:
        raise ValueError("unknown contextual value profile")
    return 3072 if name == "matched_now" else 6144


def lift(name, x):
    if name == "matched_now":
        return x
    out = x.new_zeros(len(x), width(name))
    out[:, :3072] = x
    rows = torch.cat([z for block in x.split(1536, 1) for z in (block[:, :512], block[:, 1024:1280])], 1)
    previous, following = out[:, 3072:].split(1536, 1)
    if name == "interactions":
        rows = (rows - rows.mean(0)) / rows.std(0, unbiased=False).clamp_min(1e-5)
        previous[1:] = following[:-1] = rows[:-1] * rows[1:]
    else:
        previous[1:], following[:-1] = rows[:-1], rows[1:]
    return out


def factory(parent, name, model):
    class Neighbors(parent):
        def decompress(self, packet):
            decoded = self._restore(packet)
            x = lift(name, predictor.features(self, decoded))
            correction = predictor._predict(model, x) * model[-1]
            return value.add(self.blocks, decoded, correction.flatten(1).split(18432, 1))

    return Neighbors


def check():
    x = torch.arange(3072, device="cuda", dtype=torch.float32)
    x = x + x.new_tensor([1, 1, 3, 3])[:, None]
    assert lift("matched_now", x) is x
    selected = torch.cat((x[:, :512], x[:, 1024:1280], x[:, 1536:2048], x[:, 2560:2816]), 1)
    for name in PROFILES[1:]:
        y = lift(name, x)
        assert y.shape == (4, 6144) and torch.equal(y[:, :3072], x)
        prev, nxt = y[:, 3072:].split(1536, 1)
        assert not prev[0].any() and not nxt[-1].any()
        assert not lift(name, x[:1])[:, 3072:].any()
        if name == "neighbors":
            assert torch.equal(prev[1:], selected[:-1]) and torch.equal(nxt[:-1], selected[1:])
        else:
            products = x.new_tensor([1, -1, 1])[:, None]
            assert (prev[1:] == products).all() and (nxt[:-1] == products).all()
            constant = lift(name, torch.ones_like(x))
            assert torch.isfinite(constant).all() and not constant[:, 3072:].any()
