"""CPU contract and output matching checks for v20. No pretrained weights or data."""
import io
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from transformers import DynamicCache, Qwen3Config, Qwen3ForCausalLM

from test_pack_v10 import load
from test_v10_pack2 import check_cache
from test_v10_pred import D, H, L, case, fit_pred, serialize
from solutions import v20
from tools import pack_v20


class Tokenizer:
    def convert_tokens_to_ids(self, text):
        assert text == "<|im_start|>"
        return 62

    def __call__(self, text, *, add_special_tokens):
        assert "Repeat the previous context exactly" in text and not add_special_tokens
        return SimpleNamespace(input_ids=[60, 61])


class Forbidden:
    def __getattribute__(self, name):
        raise AssertionError(f"decoder accessed {name}")

    def __call__(self, *args, **kwargs):
        raise AssertionError("decoder invoked the model")


@pytest.fixture
def packed(case, tmp_path):
    paths, _, _, _ = case
    pred = tmp_path / "pred.pt"
    fit_pred.main([*paths, "--layers", "previous", "--ctx-temporal", "linear", "--out", str(pred)])
    qk = tmp_path / "qk.pt"
    torch.save(dict(u=torch.linspace(0.5, 1.5, D).expand(L, D)), qk)
    dst = tmp_path / "packed"
    pack_v20.main([*paths, "--unit", "head", "--fit", "all", "--out-dir", str(dst),
                   "--pred", str(pred), "--pred-previous-layer", "--qk", str(qk),
                   "KVH_MATCH_Q=24", "KVH_KEEP=0.32", "KVH_STEP_K=1.85", "KVH_STEP_V=1.8",
                   "KVH_TAIL=5", "KVH_TAILSTEP=0.44", "KVH_QK=0.5", "KVH_PRED=ctx",
                   "KVH_CTX_BUCKETS=16", "KVH_CTX_PASSES=3", "KVH_PACK2=1", "KVH_SIDE=0"])
    path = dst / "compress.py"
    src = path.read_text()
    assert "os.environ" not in src and "sys.path" not in src and path.stat().st_size < 1 << 20
    assert {p.name for p in dst.iterdir()} == {"compress.py", "assets.pt"}
    return load(path, "standalone_v20"), dst


@pytest.fixture
@torch.no_grad()
def small():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        cfg = Qwen3Config(vocab_size=64, hidden_size=D, intermediate_size=32, head_dim=D,
                          num_hidden_layers=L, num_attention_heads=4 * H, num_key_value_heads=H,
                          rope_parameters={"rope_type": "default", "rope_theta": 1e6},
                          attn_implementation="eager")
        model = Qwen3ForCausalLM(cfg).eval()
        ids = torch.randint(1, 60, (1, 91))
        ids[0, :3] = torch.tensor([62, 2, 3])
        cache = DynamicCache()
        model.model(input_ids=ids, past_key_values=cache, use_cache=True)
        kv = [(layer.keys.bfloat16(), layer.values.bfloat16()) for layer in cache.layers]
        hidden = [torch.randn(1, ids.shape[1], D) for _ in range(L)]
    return model, ids, kv, hidden


def observe(codec, kv, hidden):
    for li, (k, v) in enumerate(kv):
        codec.observe_prefill(li, hidden[li], None, k, v)


def test_harness_roundtrip_and_protected_rows(packed, small, monkeypatch):
    mod, _ = packed
    model, ids, kv, hidden = small
    monkeypatch.setattr(mod, "REPLAY_CHUNK", 31)
    info = dict(input_ids=ids, context_length=ids.shape[1], query_window=1)
    enc = mod.KVCompressor(model, Tokenizer())
    dec = mod.KVCompressor(Forbidden(), Forbidden())
    assert not enc.seen and not dec.seen
    observe(enc, kv, hidden)
    probe = enc.diagnose(kv, info)
    assert len(probe) == 3 and all(0 < p < float("inf") for p in probe)
    assert not enc.seen
    observe(enc, kv, hidden)
    noop, continuous, ungated, gated, hindsight, accepted, eligible = enc.diagnose_gated(kv, info)
    assert not enc.seen and 0 < noop < float("inf") and 0 <= accepted <= eligible
    # The bound is a per-head minimum taken after the decisions, so nothing measured can beat it.
    assert hindsight <= min(noop, ungated, gated) + 1e-9
    if accepted == 0:
        assert gated == noop
    if accepted == eligible:
        assert gated == ungated
    observe(enc, kv, hidden)
    queries = [torch.empty(1, 4 * H, 1, D) for _ in kv]
    wire = serialize(enc.compress(kv, queries, info))
    assert not enc.seen
    assert all(not a._forward_hooks and not a._forward_pre_hooks for a in model.modules())
    obj = torch.load(io.BytesIO(wire), weights_only=True)
    assert list(obj) == ["pack2"]
    fields = mod._unpack2_blob(obj["pack2"])
    assert fields["ctx_spec"] == (True, 16, 1) and fields["ctx_passes"] == 3
    out = dec.decompress(obj)
    assert len(out) == L
    # Decode with the unchanged v10 implementation as well.
    base = mod._V10(None, None)
    check_cache(out, base.decompress(obj))
    observe(base, kv, hidden)
    before = base.decompress(base.compress(kv, queries, info))
    moved = kept = 0
    for (k, v, mask), (k0, v0, mask0) in zip(out, before, strict=True):
        assert k.shape == v.shape == (1, H, ids.shape[1], D)
        assert k.dtype == v.dtype == torch.bfloat16 and k.isfinite().all() and v.isfinite().all()
        assert mask.dtype == torch.bool and mask.shape == k.shape[:3]
        assert torch.equal(mask, mask0) and torch.equal(k, k0)
        kept += mask.sum().item()
        for h in range(H):
            end = int(mask[0, h].sum())
            assert mask[0, h, :end].all() and not mask[0, h, end:].any()
            assert torch.equal(v[0, h, :mod.SINK], v0[0, h, :mod.SINK])
            assert torch.equal(v[0, h, end - mod.TAIL:], v0[0, h, end - mod.TAIL:])
            moved += (v[0, h] != v0[0, h]).sum().item()
    assert kept == L * H * mod.SINK + round(.32 * L * H * (ids.shape[1] - mod.SINK))
    assert moved > 0


def test_hook_cleanup_on_error_and_short_context(packed, small, monkeypatch):
    mod, _ = packed
    model, ids, kv, hidden = small
    enc = mod.KVCompressor(model, Tokenizer())
    observe(enc, kv, hidden)

    def fail(*args, **kwargs):
        raise RuntimeError("failed replay")

    monkeypatch.setattr(model.model, "forward", fail)
    with pytest.raises(RuntimeError, match="failed replay"):
        enc.compress(kv, None, dict(input_ids=ids))
    assert not enc.seen
    assert all(not a._forward_pre_hooks for a in model.modules())
    for n in (3, 9, 12):
        short = [(k[:, :, :n], v[:, :, :n]) for k, v in kv]
        observe(enc, short, [x[:, :n] for x in hidden])
        obj = enc.compress(short, None, dict(input_ids=ids[:, :n]))
        out = mod.KVCompressor(Forbidden(), None).decompress(obj)
        assert all(k.shape[2] == n and int(m.sum()) == H * min(n, 9) for k, _, m in out)


def test_two_processes(packed, small):
    mod, dst = packed
    model, ids, kv, hidden = small
    enc = mod.KVCompressor(model, Tokenizer())
    observe(enc, kv, hidden)
    archive = enc.compress(kv, None, dict(input_ids=ids))
    torch.save(archive, dst / "wire.pt")
    # Start with decode, before any encoder work. Recreate the tiny model only for a second encode.
    torch.save((model.config.to_dict(), ids, kv, hidden), dst / "fixture.pt")
    script = """
import importlib.util, torch
from types import SimpleNamespace
spec = importlib.util.spec_from_file_location("standalone", "compress.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
class Block:
    def __getattribute__(self, name):
        raise AssertionError(name)
    def __call__(self, *args, **kwargs):
        raise AssertionError("model called")
decoder = mod.KVCompressor(Block(), Block())
wire = torch.load('wire.pt', weights_only=True)
torch.save(decoder.decompress(wire), 'restored.pt')
from transformers import Qwen3Config, Qwen3ForCausalLM
config, ids, kv, hidden = torch.load("fixture.pt", weights_only=True)
torch.manual_seed(42)
model = Qwen3ForCausalLM(Qwen3Config.from_dict(config, attn_implementation="eager")).eval()
class Tok:
    def convert_tokens_to_ids(self, token):
        return 62
    def __call__(self, *args, **kwargs):
        return SimpleNamespace(input_ids=[60, 61])
enc = mod.KVCompressor(model, Tok())
for i, (k, v) in enumerate(kv):
    enc.observe_prefill(i, hidden[i], None, k, v)
second = enc.compress(kv, None, dict(input_ids=ids))
assert torch.equal(wire['pack2'], second['pack2'])
"""
    env = dict(os.environ, KVH_ASSETS="missing", KVH_MATCH="0", KVH_PRED="0", HF_HUB_OFFLINE="1")
    subprocess.run([sys.executable, "-I", "-B", "-c", script], check=True, cwd=dst, env=env)
    restored = torch.load(dst / "restored.pt", weights_only=True)
    check_cache(mod.KVCompressor(None, None).decompress(archive), restored)


def test_prefix_competition_matches_dense_causal_attention():
    g = torch.Generator().manual_seed(22)
    q, k, v, x, y = [torch.randn(H, n, D, generator=g) for n in (6, 9, 9, 7, 7)]
    pos = torch.tensor([0, 0, 3, 3, 6, 6])
    z, u = v20._replay_prefix(q, x, y, pos)
    for h in range(H):
        p, out = v20._read(q[h], k[h], v[h], z[h], u[h])
        for r, stop in enumerate(pos + 1):
            keys = torch.cat((k[h], x[h, :stop]))
            values = torch.cat((v[h], y[h, :stop]))
            dense = ((q[h, r] @ keys.T) / D**.5).softmax(-1)
            torch.testing.assert_close(p[r], dense[:9])
            torch.testing.assert_close(out[r], dense @ values)


def test_refit_transfers_to_unseen_queries_after_rounding():
    # Each retained key has a dropped twin. The optimal retained V is their mean.
    # One column carries a unique read that is already correct. The last is uncoded.
    g = torch.Generator().manual_seed(91)
    keys = 5 * torch.eye(6)
    queries = keys.repeat(16, 1) + torch.randn(96, 6, generator=g)
    p = (queries @ keys.T / 6**.5).softmax(1)
    teacher = (queries @ keys.repeat(2, 1).T / 6**.5).softmax(1)
    kept = torch.stack((torch.zeros(6), torch.arange(6.), torch.zeros(6)), 1)
    dropped = kept.clone()
    dropped[:, 0] = torch.tensor([-2., 2., -2., 2., -2., 2.])
    dropped[:, 2] = 2
    residual = teacher @ torch.cat((kept, dropped)) - p @ kept
    codes, _ = v20._fit_grid(p[:60], residual[:60], kept, kept, torch.ones(6, 1),
                             torch.tensor([[True, True, False]]).expand_as(kept))
    before = residual[60:, :2].square().sum()
    after = (residual[60:] - p[60:] @ (codes - kept))[:, :2].square().sum()
    assert before > 1 and after < .01 * before
    assert torch.equal(codes[:, 1:], kept[:, 1:])
    assert torch.equal(codes[:, 0], dropped[:, 0] / 2)


def test_duplicate_keys_through_wire_at_judge_width(tmp_path, monkeypatch):
    # Eight addresses have a second copy outside the visible set. All other keys are distractors.
    n, heads, d, clusters = 137, 8, 128, 8
    eye = torch.eye(d)
    klt, scorer = tmp_path / "basis.pt", tmp_path / "scorer.pt"
    torch.save(dict(head_all=(eye.expand(1, 2, heads, d, d), torch.ones(1, 2, heads, d))), klt)
    torch.save(dict(w=torch.ones(1, heads, 1), b=torch.zeros(1, heads)), scorer)
    pack_v20.main(["--klt", str(klt), "--kvzap", str(scorer), "--unit", "head", "--fit", "all",
                   "--out-dir", str(tmp_path), "KVH_KEEP=0.09", "KVH_STEP_K=1.85", "KVH_STEP_V=1.8",
                   "KVH_TAILSTEP=0.44", "KVH_TAIL=4", "KVH_PACK2=1"])
    mod = load(tmp_path / "compress.py", "plain_v20")
    k = torch.zeros(1, heads, n, d, dtype=torch.bfloat16)
    v = torch.zeros_like(k)
    start, stop = mod.SINK, mod.SINK + clusters
    k[:, :, start:stop] = k[:, :, stop:stop + clusters] = 16 * eye[:clusters]
    v[:, :, stop:stop + clusters] = (torch.arange(clusters) % 2 * 2 - 1)[:, None]
    hidden = torch.zeros(1, n, 1)
    hidden[0, start:stop] = 1
    enc = mod.KVCompressor(None, None)
    count = 80
    q = (16 * eye[:clusters]).repeat(count // clusters, 1).repeat_interleave(4, 0).expand(heads, -1, -1)
    refs = q, torch.zeros(heads, count * 4), torch.zeros_like(q)
    monkeypatch.setattr(enc, "_references", lambda kv, info: ([refs], count))
    kv = [(k, v)]
    observe(enc, kv, [hidden])
    before, _, grid = enc.diagnose(kv, {})
    assert before > 0 and grid < .1 * before
    observe(enc, kv, [hidden])
    noop, _, ungated, gated, hindsight, accepted, eligible = enc.diagnose_gated(kv, {})
    # Every head sees the same duplicated addresses, so the gate keeps each useful update.
    assert eligible == heads and accepted == eligible and gated == ungated < .1 * noop
    observe(enc, kv, [hidden])
    blob = serialize(enc.compress(kv, None, {}))
    dec = mod.KVCompressor(Forbidden(), None)
    [(kr, vr, mask)] = dec.decompress(torch.load(io.BytesIO(blob), weights_only=True))
    assert kr.shape == vr.shape == (1, 8, n, 128)
    assert kr.dtype == vr.dtype == torch.bfloat16
    assert mask.dtype == torch.bool and mask.shape == (1, 8, n)
    assert mask.sum().item() == heads * (start + clusters + mod.TAIL)
    query = 12 * eye[:clusters]
    target = ((query @ k[0, 0].float().T) / d**.5).softmax(1) @ v[0, 0].float()
    for h in range(heads):
        p = ((query @ kr[0, h, mask[0, h]].float().T) / d**.5).softmax(1)
        got = p @ vr[0, h, mask[0, h]].float()
        assert (got - target).square().sum() < .1 * target.square().sum()


@torch.no_grad()
def test_replay_sampling_and_gqa_against_qwen_attention(packed, small, monkeypatch):
    mod, _ = packed
    model, ids, kv, _ = small
    enc = mod.KVCompressor(model, Tokenizer())
    monkeypatch.setattr(mod, "REPLAY_CHUNK", 33)
    refs, count = enc._references(kv, dict(input_ids=ids))
    content = ids[:, 3:]
    selected = [(2 * i + 1) * content.shape[1] // (2 * count) for i in range(count)]
    at = 0
    for off in range(0, content.shape[1], mod.REPLAY_CHUNK):
        chunk = content[:, off:off + mod.REPLAY_CHUNK]
        rows = [t - off + 1 for t in selected if off <= t < off + chunk.shape[1]]
        cache = DynamicCache()
        for li, (k, v) in enumerate(kv):
            cache.update(k, v, li)
        x = torch.cat((ids.new_tensor([[60, 61]]), chunk), 1)
        run = model.model(input_ids=x, past_key_values=cache, use_cache=True, output_attentions=True)
        for li, dense in enumerate(run.attentions):
            q, z, u = refs[li]
            for h in range(H):
                sample = slice(4 * at, 4 * (at + len(rows)))
                p, out = mod._read(q[h, sample], kv[li][0][0, h], kv[li][1][0, h], z[h, sample], u[h, sample])
                expected = dense[0, 4 * h:4 * h + 4, rows].transpose(0, 1).flatten(0, 1)
                torch.testing.assert_close(p, expected[:, :ids.shape[1]], atol=2e-6, rtol=1e-5)
                torch.testing.assert_close(out, expected @ cache.layers[li].values[0, h].float(),
                                           atol=2e-6, rtol=1e-5)
        at += len(rows)
    assert at == count


def test_zero_correction_is_v10_byte_for_byte(packed, small, monkeypatch):
    mod, _ = packed
    model, ids, kv, hidden = small
    enc = mod.KVCompressor(model, Tokenizer())
    control = mod._V10(None, None)
    monkeypatch.setattr(mod, "_fit_grid", lambda a, r, y, codes, step, live: (codes, None))
    for codec in (enc, control):
        observe(codec, kv, hidden)
    assert serialize(enc.compress(kv, None, dict(input_ids=ids))) == serialize(control.compress(kv, None, {}))
