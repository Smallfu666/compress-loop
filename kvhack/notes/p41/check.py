"""NCHC-only checks of independent references, source positions and decoder state."""
import io
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from notes.p29.screen import harness
from refs import compress as codec


def load_wire(archive):
    buf = io.BytesIO()
    torch.save(archive, buf)
    print("torch.save", buf.tell(), flush=True)
    buf.seek(0)
    return torch.load(buf, weights_only=False)


def check_reference():
    # For each new position, copy K from the first representative and V from
    # the last. The source RoPE phases differ from the destination phases.
    device = "cuda"
    n, d = 677, 128
    core = torch.zeros(2, 3, n - 4, device=device, dtype=torch.bool)
    core[:, 0, -32:] = True
    core[:, 1, 11::2] = True
    core[:, 2, 14::5] = True
    outer = torch.zeros(2, 3, n, device=device, dtype=torch.bool)
    outer[0, 0, [5, 104, 527]] = True
    outer[0, 2, [11, 16]] = True
    outer[0, 1, [8, 10]] = True
    cos, sin = codec.rope_cos_sin(n, d, device)
    raw = torch.randn(2, 3, n, d, device=device)
    values = torch.randn_like(raw)
    k = codec.rope(raw, cos[:, 0], sin[:, 0]).bfloat16()
    v = values.bfloat16()
    pairs, decoded, wanted = [], [], []
    for l in range(2):
        keys, vals = torch.zeros_like(k[l]), torch.zeros_like(v[l])
        valid = torch.zeros_like(outer[l])
        for h in range(3):
            src = torch.where(core[l, h])[0] + 4
            count = src.numel()
            ids = torch.cat([torch.arange(4, device=device), src])
            keys[h, :4+count] = k[l, h, ids]
            vals[h, :4+count] = v[l, h, ids]
            valid[h, :4+count] = True
            dest = torch.where(outer[l, h])[0]
            # Counts here are 32, 331 and 132. First and last ordinals are included.
            k[l, h, dest] = codec.rope(raw[l, h, src[0]], cos[dest, 0], sin[dest, 0]).bfloat16()
            v[l, h, dest] = v[l, h, src[-1]].clone()
            wanted.append((l, h, 4 + count, dest))
        pairs.append((k[l:l+1], v[l:l+1]))
        decoded.append((keys[None], vals[None], valid[None]))
    refs = codec._p41_encode(pairs, decoded, core, outer)
    assert refs.dtype == torch.uint8 and refs.shape == (7, 2)
    assert (refs[:, 0] != refs[:, 1]).all()
    rec = codec._p41_expand(decoded, core, outer, load_wire(refs))
    for l, h, start, dest in wanted:
        key, value, mask = rec[l]
        end = start + len(dest)
        assert mask[0, h, :end].all() and not mask[0, h, end:].any()
        assert torch.equal(value[0, h, start:end], v[l, h, dest])
        torch.testing.assert_close(key[0, h, start:end].float(), k[l, h, dest].float(),
                                   atol=.032, rtol=.01)


def check_packed():
    n = 1025
    shape = (1, 8, n, 128)
    kv = [(torch.randn(shape, device="cuda", dtype=torch.bfloat16),
           torch.randn(shape, device="cuda", dtype=torch.bfloat16)) for _ in range(36)]
    enc = harness.load_solution("refs/compress.py", None, None)
    dec = harness.load_solution("refs/compress.py", None, None)
    baseline = harness.load_solution("core/compress.py", None, None)
    scores = torch.randn(36, 8, n, device="cuda")
    scores[:, 0] += 1
    enc.seen.update(enumerate(scores))
    wire = load_wire(enc.compress(kv, [], {"context_length": n}))
    assert not enc.seen and not dec.seen
    result = dec.decompress(wire)
    check = baseline.decompress(load_wire(wire[0]))
    assert len(result) == len(check) == 36
    for (k, v, valid), (ck, cv, mask) in zip(result, check):
        assert torch.equal(k[mask], ck[mask]) and torch.equal(v[mask], cv[mask])
        assert (valid | ~mask).all() and torch.isfinite(k).all() and torch.isfinite(v).all()
    assert sum(int(m.sum()) for _, _, m in result) == 36 * 8 * 4 + round(.20 * 36 * 8 * (n-4))
    assert sum(int(m.sum()) for _, _, m in check) == 36 * 8 * 4 + round(.04 * 36 * 8 * (n-4))


if __name__ == "__main__":
    torch.manual_seed(141)
    check_reference()
    check_packed()
    print("reference, phase, visibility and independent decoder checks passed", flush=True)
