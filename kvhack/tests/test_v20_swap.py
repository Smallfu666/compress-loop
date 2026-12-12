"""CPU checks for P03 quantized support swaps (KVH_SWAP). No pretrained weights or data."""
import io

import pytest
import torch

from test_pack_v10 import load
from test_v10_pred import D, H, L, case, fit_pred, serialize  # noqa: F401 (case is a fixture)
from test_v20 import Forbidden, Tokenizer, observe, small  # noqa: F401 (small is a fixture)
from solutions import v20
from tools import pack_v20


def _output(logit, member, mass, prefix, vals):
    full = torch.cat((logit.masked_fill(~member, -float("inf")), mass[:, None]), 1)
    lse = full.logsumexp(1, keepdim=True)
    p = (full - lse).exp()
    return p[:, :-1] @ vals + p[:, -1:] * prefix, lse


def test_delta_matches_brute_force():
    g = torch.Generator().manual_seed(0)
    rows, cols, d = 37, 23, 16
    logit = torch.randn(rows, cols, generator=g, dtype=torch.float64) * 3
    vals = torch.randn(cols, d, generator=g, dtype=torch.float64)
    mass = torch.randn(rows, generator=g, dtype=torch.float64)
    prefix = torch.randn(rows, d, generator=g, dtype=torch.float64)
    teacher = torch.randn(rows, d, generator=g, dtype=torch.float64)
    member = torch.rand(cols, generator=g) < .5
    o, lse = _output(logit, member, mass, prefix, vals)
    e = o - teacher
    base = e.square().sum()
    for c in range(cols):
        flip = member.clone()
        flip[c] = ~flip[c]
        exact = (_output(logit, flip, mass, prefix, vals)[0] - teacher).square().sum() - base
        got = v20._delta_sse(logit[:, [c]], lse, o, e, vals[[c]], not member[c])
        assert torch.allclose(got, exact[None], rtol=1e-9, atol=1e-9)


def _synthetic(tmp_path, swap):
    """Per head: 8 decoys hold the KVzap budget, 8 useful rows sit just below it, the rest is filler."""
    n, heads, d = 124, 8, 128
    eye = torch.eye(d)
    klt, scorer = tmp_path / "basis.pt", tmp_path / "scorer.pt"
    torch.save(dict(head_all=(eye.expand(1, 2, heads, d, d), torch.ones(1, 2, heads, d))), klt)
    torch.save(dict(w=torch.ones(1, heads, 1), b=torch.zeros(1, heads)), scorer)
    out = tmp_path / f"swap{swap}"
    pack_v20.main(["--klt", str(klt), "--kvzap", str(scorer), "--unit", "head", "--fit", "all",
                   "--out-dir", str(out), "KVH_MATCH=0", f"KVH_SWAP={swap}", "KVH_KEEP=0.1", "KVH_STEP_K=1.85",
                   "KVH_STEP_V=1.8", "KVH_TAILSTEP=0.44", "KVH_TAIL=4", "KVH_PACK2=1"])
    mod = load(out / "compress.py", f"swap_v20_{swap}")
    decoy, useful = slice(4, 12), slice(12, 20)
    k = torch.zeros(1, heads, n, d, dtype=torch.bfloat16)
    v = torch.zeros_like(k)
    k[:, :, decoy] = 16 * eye[8:16]
    v[:, :, decoy] = 1
    k[:, :, useful] = 16 * eye[:8]
    v[:, :, useful] = (torch.arange(8) % 2 * 2 - 1)[:, None]
    hidden = torch.zeros(1, n, 1)
    hidden[0, decoy] = 1
    hidden[0, useful] = .5
    return mod, [(k, v)], [hidden], decoy, useful


def _refs(count=80, heads=8, d=128, gate=None, held=None):
    eye = torch.eye(d)
    per = (16 * eye[:8]).repeat(count // 8, 1)
    group = torch.arange(count) % 5
    if gate is not None:
        per[group == 3] = gate[group == 3]
    if held is not None:
        per[group == 4] = held[group == 4]
    q = per.repeat_interleave(4, 0).expand(heads, -1, -1).contiguous()
    return [(q, torch.zeros(heads, count * 4), torch.zeros_like(q))], count


def _mask(mod, enc, kv, hidden, monkeypatch, refs):
    monkeypatch.setattr(enc, "_references", lambda kv, info: refs)
    observe(enc, kv, hidden)
    S = enc._scores(kv)
    enc.seen.clear()
    base = mod._V10._select(enc, S, mod.SINK, kv[0][0].shape[2] - mod.SINK, 4)
    return base, enc._swap(S, base, kv, {})


def test_swap_trades_decoys_and_gate_and_held_out(tmp_path, monkeypatch):
    mod, kv, hidden, decoy, useful = _synthetic(tmp_path, 8)
    enc = mod.KVCompressor(None, None)
    base, out = _mask(mod, enc, kv, hidden, monkeypatch, _refs())
    b, u = slice(decoy.start - 4, decoy.stop - 4), slice(useful.start - 4, useful.stop - 4)
    assert base[0, :, b].all() and not base[0, :, u].any()
    # Every head trades its decoys for the useful rows; counts, sinks and tail are untouched.
    assert out[0, :, u].all() and not out[0, :, b].any()
    assert torch.equal(out.sum(-1), base.sum(-1)) and torch.equal(out[..., -4:], base[..., -4:])
    # Group 3 asks for the decoys: the fit still proposes the trade, the gate refuses it.
    decoys = (16 * torch.eye(128)[8:16]).repeat(10, 1)
    assert torch.equal(_mask(mod, enc, kv, hidden, monkeypatch, _refs(gate=decoys))[1], base)
    # Group 4 never chooses anything.
    noise = torch.randn(80, 128, generator=torch.Generator().manual_seed(1)) * 16
    assert torch.equal(_mask(mod, enc, kv, hidden, monkeypatch, _refs(held=noise))[1], out)
    assert torch.equal(_mask(mod, enc, kv, hidden, monkeypatch, _refs(held=decoys))[1], out)


def test_swap_wire_and_probe(tmp_path, monkeypatch):
    mod, kv, hidden, decoy, useful = _synthetic(tmp_path, 8)
    enc = mod.KVCompressor(None, None)
    monkeypatch.setattr(enc, "_references", lambda kv, info: _refs())
    observe(enc, kv, hidden)
    noop, ungated, gated, ref20, trades, accepted, proposed, heads, rows = enc.diagnose_swap(kv, {})
    assert heads == 8 and accepted == proposed == 8 and trades == 64 and rows == 8 * 12
    assert gated == ungated < .1 * noop and not enc.seen
    observe(enc, kv, hidden)
    blob = serialize(enc.compress(kv, None, {}))
    assert not enc.seen
    [(kr, vr, mask)] = mod.KVCompressor(Forbidden(), None).decompress(torch.load(io.BytesIO(blob), weights_only=True))
    # The decoder returns each head's rows packed to the front, so check what attention reads back.
    assert (mask[0].sum(-1) == 4 + 12).all()
    query = 12 * torch.eye(128)[:8]
    k, v = (x[0, 0].float() for x in kv[0])
    target = (query @ k.T / 128 ** .5).softmax(1) @ v
    for h in range(8):
        got = (query @ kr[0, h, mask[0, h]].float().T / 128 ** .5).softmax(1) @ vr[0, h, mask[0, h]].float()
        assert (got - target).square().sum() < .1 * target.square().sum()


@pytest.fixture
def swapped(case, tmp_path):
    paths, _, _, _ = case
    pred = tmp_path / "pred.pt"
    fit_pred.main([*paths, "--layers", "previous", "--ctx-temporal", "linear", "--out", str(pred)])
    qk = tmp_path / "qk.pt"
    torch.save(dict(u=torch.linspace(0.5, 1.5, D).expand(L, D)), qk)
    mods = []
    for swap in (0, 2):
        dst = tmp_path / f"packed{swap}"
        pack_v20.main([*paths, "--unit", "head", "--fit", "all", "--out-dir", str(dst),
                       "--pred", str(pred), "--pred-previous-layer", "--qk", str(qk),
                       "KVH_MATCH=0", f"KVH_SWAP={swap}", "KVH_MATCH_Q=24", "KVH_KEEP=0.32", "KVH_STEP_K=1.85",
                       "KVH_STEP_V=1.8", "KVH_TAIL=5", "KVH_TAILSTEP=0.44", "KVH_QK=0.5", "KVH_PRED=ctx",
                       "KVH_CTX_BUCKETS=16", "KVH_CTX_PASSES=3", "KVH_PACK2=1", "KVH_SIDE=0"])
        mods.append(load(dst / "compress.py", f"swap_ctx_{swap}"))
    return mods


def test_swap_through_ctx_wire_on_qwen(swapped, small):
    model, ids, kv, hidden = small
    info = dict(input_ids=ids, context_length=ids.shape[1], query_window=1)
    masks = []
    for mod in swapped:
        enc = mod.KVCompressor(model, Tokenizer())
        observe(enc, kv, hidden)
        blob = serialize(enc.compress(kv, None, info))
        layers = mod.KVCompressor(Forbidden(), Forbidden()).decompress(torch.load(io.BytesIO(blob), weights_only=True))
        masks.append(torch.stack([m[0] for _, _, m in layers]))
    plain, traded = masks
    assert torch.equal(plain.sum(-1), traded.sum(-1))
