"""Run from the repo root with PYTHONPATH=kvhack/tests python -m pytest kvhack/notes/reuse."""
import os
import subprocess
import sys

import pytest
import torch

from test_v10_ctx5 import previous
from test_v10_pred import case, D, H, L, serialize


@pytest.mark.parametrize("ctx", [False, True])
def test_dictionary_in_another_process(tmp_path, case, previous, ctx):
    _, pack, _, _ = case
    options = ["KVH_KEEP=0.55", "KVH_TAIL=16", "KVH_PACK2=1", "KVH_SIDE=1"]
    if ctx:
        options += ["KVH_PRED=ctx", "KVH_CTX_BUCKETS=16", "KVH_CTX_PASSES=3", "KVH_NORM_K=row"]
    path = tmp_path / "dictionary"
    mod = pack(path.name, previous if ctx else [], [*options, "KVH_REUSE=1.35"])
    codec = mod.KVCompressor(None, None)
    n = 4096
    g = torch.Generator().manual_seed(812)
    ids = torch.randint(0, 31, (1, n), generator=g)
    scores = {l: torch.randn(H, n, generator=g) for l in range(L)}
    scores[0][0].fill_(-100)
    trig = mod.rope_cos_sin(n, D, "cpu")
    kv = []
    for _ in range(L):
        key, val = torch.randn(2, 31, H, D, generator=g)[:, ids[0]]
        # Identical token can still have a different value and vice versa.
        val[::5] = torch.randn(val[::5].shape, generator=g)
        key[1::7] = torch.randn(key[1::7].shape, generator=g)
        kv.append(tuple(t.transpose(0, 1)[None].bfloat16() for t in (mod.rope(key, *trig), val)))

    def encode(tokens):
        codec.seen = scores.copy()
        return codec.compress(kv, None, {"input_ids": tokens} if tokens is not None else {})

    plain = encode(None)
    unique = encode(torch.arange(n)[None])
    assert serialize(plain) == serialize(unique)
    # Inspect the actual coefficients presented to inverse KLT, independently
    # of the wire encoder. These must equal the direct control at each root.
    inputs = []
    inverse = codec._raw_rows

    def tap(coeff, rec, *args):
        source = rec.get("source", torch.arange(len(coeff)))
        inputs.append((coeff.clone(), source.clone()))
        return inverse(coeff, rec, *args)

    codec._raw_rows = tap
    expected = codec.decompress(plain)
    direct = inputs.copy()
    inputs.clear()
    wire = encode(ids)
    assert len(serialize(wire)) < len(serialize(plain))
    item = mod._unpack2_blob(wire["pack2"])
    assert item["reuse"][1].numel()
    local = codec.decompress(wire)
    assert len(inputs) == len(direct) == 2 * L
    for (coeff, root), (baseline, _) in zip(inputs, direct):
        assert torch.equal(coeff, baseline[root])
    assert any((root != torch.arange(len(root))).any() for _, root in inputs)
    torch.save(wire, path / "wire.pt")
    subprocess.run([sys.executable, "-B", "-c", """
import compress, torch
decoder = compress.KVCompressor(None, None)
torch.save(decoder.decompress(torch.load('wire.pt', weights_only=True)), 'decoded.pt')
"""], cwd=path, check=True, env=dict(os.environ, PYTHONPATH="", KVH_REUSE="0"))
    actual = torch.load(path / "decoded.pt", weights_only=True)
    for base, restored, in_process in zip(expected, actual, local, strict=True):
        assert all(torch.equal(x, y) for x, y in zip(restored, in_process, strict=True))
        assert torch.equal(base[2], restored[2])
        for h, count in enumerate(restored[2][0].sum(-1).tolist()):
            for j in (0, 1):
                a, b = base[j][0, h], restored[j][0, h]
                assert torch.isfinite(b).all()
                assert torch.equal(a[:4], b[:4]) and torch.equal(a[count-16:], b[count-16:])
    if ctx:
        # Isolate the coder on exactly the same input, backend and K norm mode.
        ref = pack("direct", [], ["KVH_KEEP=0.55", "KVH_TAIL=16", "KVH_PACK2=1",
                                 "KVH_SIDE=1", "KVH_NORM_K=row", "KVH_REUSE=1.35"])
        direct_codec = ref.KVCompressor(None, None)
        direct_codec.seen = scores.copy()
        archive = direct_codec.compress(kv, None, {"input_ids": ids})
        for layer, other in zip(actual, direct_codec.decompress(archive), strict=True):
            assert all(torch.equal(a, b) for a, b in zip(layer, other, strict=True))
    print("serialized bytes", len(serialize(plain)), len(serialize(wire)))


def test_error_and_one_hop_invariants(case):
    _, pack, _, _ = case
    mod = pack("oracle", [], ["KVH_REUSE=1.4"])
    g = torch.Generator().manual_seed(153)
    n = 2048
    ids = torch.randint(0, 8, (n + 4,), generator=g)
    rows = torch.arange(n).repeat(H)
    head = torch.arange(H).repeat_interleave(n)
    body = rows < n - 128
    rec = dict(rows=rows, head=head, body=body, stepr=torch.where(body, 1.5, 0.75))
    clean = torch.randn(H, 8, D, generator=g)[head, ids[rows + 4]]
    y = clean + 0.16 * torch.randn(clean.shape, generator=g)
    q = (y / rec["stepr"][:, None]).round()
    live = torch.rand(q.shape, generator=g) > 0.12
    base = q.masked_fill(~live, 0) * rec["stepr"][:, None]
    table = mod._reuse_order(ids, 4)
    peers = mod._reuse_peers(rec, mod._reuse_classes(table))
    flags = mod._reuse_rows(rec, y, q, live, peers, 1.4)
    src = rec["source"]
    assert (flags != 0).sum() > n
    assert torch.equal(src[src], src)
    assert torch.equal(head[src], head)
    assert torch.equal(ids[rows[src] + 4], ids[rows + 4])
    assert (flags[~body] == 0).all()
    assert not live[flags != 0].any()
    assert ((y - base[src]).square().sum(1) <= 1.4 * (y - base).square().sum(1)).all()
    fresh = {"rows": rows, "head": head}
    mod._reuse_read(mod._reuse_pack([flags], table), [[fresh]], "cpu")
    assert torch.equal(fresh["source"], src)
