import zlib

import torch


def _bits(x):
    if (not isinstance(x, torch.Tensor) or x.device.type != "cpu" or x.dtype != torch.bfloat16
            or x.shape != (72, 8, 128) or not x.is_contiguous()):
        raise ValueError("expected contiguous CPU BF16 sink of shape (72, 8, 128)")
    return x.view(torch.int16)


def pack(sink, reference):
    bits = _bits(sink)
    data = zlib.compress((bits ^ _bits(reference)).numpy().tobytes(), 6)
    wire = torch.frombuffer(bytearray(data), dtype=torch.uint8) if len(data) < sink.nbytes else sink
    if not torch.equal(unpack(wire, reference).view(torch.int16), bits):
        raise ValueError("sink round trip changed bits")
    return wire


def unpack(wire, reference):
    bits = _bits(reference)
    if not isinstance(wire, torch.Tensor) or wire.dtype != torch.uint8:
        _bits(wire)
        return wire
    if (wire.device.type != "cpu" or wire.ndim != 1 or not wire.is_contiguous()
            or not 0 < wire.numel() < reference.nbytes):
        raise ValueError("invalid compressed sink packet")
    stream = zlib.decompressobj()
    try:
        raw = stream.decompress(wire.numpy().tobytes(), max_length=reference.nbytes + 1)
    except zlib.error as exc:
        raise ValueError("corrupt sink stream") from exc
    if len(raw) != reference.nbytes or not stream.eof or stream.unused_data or stream.unconsumed_tail:
        raise ValueError("invalid sink stream length")
    delta = torch.frombuffer(bytearray(raw), dtype=torch.int16).reshape_as(bits)
    return (delta ^ bits).view(torch.bfloat16)


def check(reference):
    bits = _bits(reference)
    exact = pack(reference, reference)
    assert exact.dtype == torch.uint8
    changed = bits.clone()
    changed[-1, -1, -1] ^= 1
    assert pack(changed.view(torch.bfloat16), reference).dtype == torch.uint8
    noise = torch.randint(256, (reference.nbytes,), generator=torch.Generator().manual_seed(275),
                          dtype=torch.uint8, device="cpu")
    raw = (bits ^ noise.view(torch.int16).reshape_as(bits)).view(torch.bfloat16)
    assert pack(raw, reference).dtype == torch.bfloat16

    corrupt = exact.clone()
    corrupt[0] = 0
    oversized = torch.frombuffer(bytearray(zlib.compress(bytes(reference.nbytes + 1))), dtype=torch.uint8)
    for bad in (corrupt, exact[:-1], torch.cat((exact, exact[:1])), oversized,
                exact[None], exact.short(), reference[:-1]):
        try:
            unpack(bad, reference)
        except ValueError:
            continue
        raise AssertionError("accepted malformed sink packet")
