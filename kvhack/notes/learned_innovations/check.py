import torch

from notes.learned_innovations import codec, wire
from notes.wide_innovation.check import reject


def contract():
    head = torch.zeros((1, 8, 1, 128), dtype=torch.bfloat16)
    head[..., 0], head[..., 1] = 1.5, .75
    raw = codec.quantize_head([(head, head)] * 36)
    assert raw[:2] == bytes((127, 63)) and len(raw) == wire.HEAD
    assert codec.read_head(raw)[0, 0, 1].item() == torch.tensor(63 * 194 / 16384).bfloat16().item()
    assert [codec.sources(i) for i in range(6)] == [[], [0], [0, 1], [0, 1, 2], [2, 3, 0, 1], [2, 3, 0, 1, 4]]
    history = {i: torch.tensor([[float(i + 1)]], device="cuda") for i in range(5)}
    parts = [torch.tensor([[10. ** j]], device="cuda") for j in range(5)]
    assert codec.predict(history, 5, history[1], parts).item() == 2 * 52143
    for n in (1, 3, 7, 8, 9, 13):
        order, edge = codec.positions(n)
        assert sorted(order.tolist()) == list(range(n))
        assert order[:edge].tolist() == [i for i in range(n) if i < 4 or i >= n - 4]
    tail = torch.tensor([0, -1, 1, 127, -127, 128, -128, 32767, -32767], dtype=torch.int16, device="cuda")
    for q in (tail[:0], tail[:1], torch.zeros_like(tail), tail.repeat(3001)):
        g = (torch.arange(q.numel(), device="cuda") % 401).short()
        streams = wire.encode(q, g)
        assert torch.equal(wire.decode(*streams, g), q)
    states, words, escapes = streams
    assert words and escapes
    reject(wire.decode, states, words[:-3], escapes, g)
    reject(wire.decode, states, words + bytes(3), escapes, g)
    reject(wire.decode, states, words, escapes[:-2], g)
    reject(wire.decode, bytes(len(states)), words, escapes, g)
    reject(wire.decode, states, words, bytes(len(escapes)), g)
    packet = wire.pack(9, 0, bytes(wire.HEAD), streams)
    assert wire.parse(packet, codec.RATES) == (9, 0, bytes(wire.HEAD), streams)
    reject(wire.parse, packet[:-1], codec.RATES)
    reject(wire.parse, torch.cat([packet, packet[:1]]), codec.RATES)
    packet[-5] ^= 1
    reject(wire.parse, packet, codec.RATES)
