import random
import zlib

import torch

from notes.learned_innovations import codec, wire
from notes.wide_innovation.check import reject


def head_contract(raw):
    delta = wire.shrink(raw, raw)
    assert len(delta) < wire.HEAD and wire.restore(delta, raw) == raw
    changed = codec.quantize(torch.full((72, 8, 128), -3., dtype=torch.bfloat16))
    assert changed[:73728] != raw[:73728] and changed[73728:] != raw[73728:]
    assert wire.restore(wire.shrink(changed, raw), raw) == changed
    noise = random.Random(503).randbytes(wire.HEAD)
    assert wire.shrink(noise, raw) == wire.restore(noise, raw) == noise
    for bad in (b"", delta[:-1], delta + b"x", delta + delta, raw + b"x",
                zlib.compress(bytes(wire.HEAD + 1)), zlib.compress(bytes(wire.HEAD - 1))):
        reject(wire.restore, bad, raw)
    for bad in (b"\x80" + raw[1:], raw[:-2] + b"\0\0", raw[:-2] + b"\x80\x7f",
                raw[:-2] + b"\x7f\x7f"):
        reject(codec.read_head, wire.restore(wire.shrink(bad, raw), raw))
    streams = (bytes(7 * wire.LANES), b"", b"")
    for data in (delta, noise):
        packet = wire.pack(9, 0, data, streams, wire.REPACKED)
        assert wire.parse(packet, codec.FINE, wire.REPACKED) == (9, 0, data, streams)
        reject(wire.parse, packet, codec.RATES)
        reject(wire.parse, packet[:-1], codec.FINE, wire.REPACKED)
        reject(wire.parse, torch.cat((packet, packet[:1])), codec.FINE, wire.REPACKED)
    for bad in (b"", raw + b"x"):
        reject(wire.parse, wire.pack(9, 0, bad, streams, wire.REPACKED), codec.FINE, wire.REPACKED)


def contract():
    head = torch.zeros((1, 8, 1, 128), dtype=torch.bfloat16)
    head[..., 0], head[..., 1] = 1.5, .75
    raw = codec.quantize_head([(head, head)] * 36)
    assert raw[:2] == bytes((127, 63)) and len(raw) == wire.HEAD
    head_contract(raw)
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
