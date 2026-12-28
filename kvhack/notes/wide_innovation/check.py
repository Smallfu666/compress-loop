import numpy as np
import torch

from notes.wide_innovation import codec, wire


def reject(function, *args):
    try:
        function(*args)
    except ValueError:
        return
    raise AssertionError("malformed packet accepted")


def check_wire():
    for u in range(1, 66):
        for k in range(u + 1):
            indices = np.arange(u - k, u, dtype=np.int64)
            codes = np.arange(k) % 8
            data = wire.pack(u, indices, codes)
            b, high, length = wire.size(u, k)
            if k:
                costs = [k * (w + 4) + (u - 1) // (1 << w) for w in range(u.bit_length())]
                assert length == (min(costs) + 7) // 8 == len(data)
                assert wire.capacity(u, length - 1) < k <= wire.capacity(u, length)
                bits = int.from_bytes(data, "little")
                ones = [i for i in range(high) if (bits >> (k*b + i)) & 1]
                assert len(ones) == k
                for j, one in enumerate(ones):
                    assert ((one - j) << b) + ((bits >> (j*b)) & ((1 << b) - 1)) == indices[j]
                    assert (bits >> (k*b + high + j*3)) & 7 == codes[j]
            else:
                assert not data
            decoded = wire.unpack(u, k, data)
            assert np.array_equal(decoded[0], indices) and np.array_equal(decoded[1], codes)
    assert wire.size(18, 9)[2] == 7 and wire.size(18, 10)[2] == 8
    reject(wire.unpack, 1, 1, bytes([0]))
    reject(wire.unpack, 1, 1, bytes([129]))
    reject(wire.unpack, 2, 2, bytes([3, 0]))
    reject(wire.unpack, 3, 1, bytes([5]))
    reject(wire.unpack, 3, 1, b"")
    reject(wire.unpack, 1, 2, b"")
    reject(wire.pack, 3, np.array([2, 1]), np.array([0, 1]))
    reject(wire.pack, 3, np.array([0, 1]), np.array([0, 8]))
    empty = wire.HEADER.pack(wire.MAGIC, 3, 1, *([0] * 72)) + b"x"
    assert wire.parse(empty)[0] == 3
    for bad in (empty[1:], empty[:-1], empty + b"x", b"!" + empty[1:], empty[:4] + bytes(4) + empty[8:],
                empty[:12] + bytes([255] * 4) + empty[16:]):
        reject(wire.parse, bad)


def check_feedback(units):
    history = []
    for i in range(7):
        h = codec.sources(history, i)
        if not i:
            assert h is None
        else:
            assert h.shape == (2, min(2, i // 2) * 1280 + (i % 2) * 512)
        z = codec.predict(units[i], h, 2)
        if i == 1:
            assert not torch.equal(z, codec.predict(units[i], h + 1, 2))
        index, codes = codec.select(units[i], torch.zeros_like(z), 20)
        assert not index.numel() and torch.equal(z, codec.correct(units[i], z.clone(), index, codes))
        if not i:
            levels = units[i]["levels"]
            error = torch.zeros_like(z)
            error[0, :4] = levels[:, :4].diagonal()
            error[1] = -error[0]
            index, codes = codec.select(units[i], error, 64)
            assert codes.tolist() == list(range(8))
            assert torch.equal(error, codec.correct(units[i], torch.zeros_like(z), index, codes))
        codec.feedback(history, units[i], z)
