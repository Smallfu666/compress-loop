import io
import sys
from types import SimpleNamespace

import pytest
import torch

from test_pack_v10 import load, pack
from test_v10_golden import make_kv, ref, same
from tools import sens


L, H, D, N = 3, 2, 8, 813


def packed(tmp_path, mult, unit="head", steps=(1.0, 1.5)):
    width = D if unit == "head" else H * D
    shape = (L, 2, H) if unit == "head" else (L, 2)
    basis = torch.eye(width).expand(*shape, width, width)
    var = torch.logspace(-2, 1, width).expand(*shape, width)
    klt, kvzap = tmp_path / "klt.pt", tmp_path / "kvzap.pt"
    torch.save({("head_all" if unit == "head" else "lay_all"): (basis, var)}, klt)
    w = torch.randn(L, H, D, generator=torch.Generator().manual_seed(9))
    torch.save(dict(w=w, b=torch.zeros(L, H)), kvzap)
    args = ["--klt", str(klt), "--kvzap", str(kvzap), "--unit", unit, "--fit", "all", "--out-dir", str(tmp_path)]
    if mult is not None:
        path = tmp_path / "sens.pt"
        torch.save(dict(mult=mult), path)
        args += ["--sens", str(path)]
    pack.main(args + ["KVH_KEEP=0.2", f"KVH_STEP_K={steps[0]}", f"KVH_STEP_V={steps[1]}"])
    return load(tmp_path / "compress.py", "packed_c05"), var


def compress(comp, kv):
    gen = torch.Generator().manual_seed(31)
    for l in range(L):
        comp.observe_prefill(l, torch.randn(1, N, D, generator=gen), None, None, None)
    return comp.compress(kv, None, {})


def archive(obj):
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


@pytest.mark.parametrize("mult", [None, torch.ones(L, 2)], ids=["absent", "ones"])
def test_packed_h20c_bytes_match_frozen_v10(tmp_path, monkeypatch, mult):
    mod, _ = packed(tmp_path, mult)
    for key, value in dict(KVH_ASSETS=tmp_path / "assets.pt", KVH_KEEP=0.2, KVH_STEP_K=1.0,
                           KVH_STEP_V=1.5, KVH_TAILSTEP=0.5, KVH_ROWNORM=0, KVH_LOG="").items():
        monkeypatch.setenv(key, str(value))
    old = ref.KVCompressor(None, None)
    kv = make_kv(N, l=L, h=H, d=D)
    before = compress(old, kv)
    after = archive(compress(mod.KVCompressor(None, None), kv))
    assert after == archive(before)
    same(old.decompress(before), mod.KVCompressor(None, None).decompress(torch.load(io.BytesIO(after))))


@pytest.mark.parametrize("unit", ["head", "layer"])
def test_random_steps_exact_bins_symbols_and_reconstruction(tmp_path, unit):
    mult = 0.5 + 2 * torch.rand(L, 2, generator=torch.Generator().manual_seed(5))
    # The layer case also exercises base steps that round to 1.3 and 2.0 in the v10 header.
    base = (1.3, 2.0) if unit == "head" else (1.300049, 2.000049)
    mod, var = packed(tmp_path, mult, unit, steps=base)
    kv = make_kv(N, l=L, h=H, d=D)
    payload = archive(compress(mod.KVCompressor(None, None), kv))
    obj = torch.load(io.BytesIO(payload))
    restored = mod.KVCompressor(None, None).decompress(obj)
    mask = ref.unpack_mask(obj["mask"], obj["mask"].shape[0], N - ref.SINK).view(L, -1, N - ref.SINK)
    cos, sin = ref.rope_cos_sin(N, D, "cpu")
    groups, symbols = [], []
    for l, pair in enumerate(kv):
        for j, tensor in enumerate(pair):
            x = tensor[0].transpose(0, 1).float()
            if j == 0:
                x = ref.rope(x, cos, sin, inverse=True)
            body = x[ref.SINK:]
            centered = body - body.mean(0)
            standardized = centered / centered.square().mean((0, 2)).sqrt()[None, :, None]
            for h, keep in enumerate(mask[l]):
                rows = keep.nonzero().flatten()
                pos = rows + ref.SINK
                val = standardized[rows, h] if unit == "head" else standardized[rows].flatten(1)
                spread = (var[l, j, h] if unit == "head" else var[l, j]).double().sqrt()
                step = (1.3, 2.0)[j] * float(mult[l, j])
                row_step = torch.where(pos >= N - ref.TAIL, 0.5, 1.0).double() * step
                bins = (2 * (spread / row_step[:, None]).log2()).round().long()
                coded = bins >= -4
                q = (val / row_step.float()[:, None]).round()
                groups.append((bins[coded].clamp(-4, 20) + 4 + 25 * j).byte())
                symbols.append(q[coded].short())
                decoded = (q * row_step.float()[:, None]).masked_fill(~coded, 0)
                heads = slice(h, h + 1) if unit == "head" else slice(None)
                raw = decoded.view(len(rows), -1, D) * obj["s"][l, j, heads].float()[None, :, None]
                raw += obj["mu"][l, j, heads].float()
                if j == 0:
                    raw = ref.rope(raw, cos[pos], sin[pos])
                end = ref.SINK + len(rows)
                actual = restored[l][j][0, heads]
                assert torch.equal(actual[:, ref.SINK:end], raw.transpose(0, 1).bfloat16())
                assert not actual[:, end:].any()
                assert (restored[l][2][0, heads] == (torch.arange(N) < end)).all()
    assert torch.equal(mod.rans_decode(obj["rans"], torch.cat(groups)), torch.cat(symbols))


@pytest.mark.parametrize("bad", [torch.ones(2, L), torch.full((L, 2), float("nan")), torch.zeros(L, 2)])
def test_pack_rejects_invalid_multipliers(tmp_path, bad):
    with pytest.raises(SystemExit, match="mult"):
        packed(tmp_path, bad)


def test_clamped_geometric_mean_for_each_kind():
    measured = torch.tensor([[1e-8, 0.1], [0.01, 0.2], [1.0, 0.3], [1e5, 0.4]])
    mult = sens.step_multipliers(measured, 0.5, 2.5)
    assert mult.min() == 0.5 and mult.max() == 2.5
    torch.testing.assert_close(mult.log().mean(0), torch.zeros(2, dtype=torch.double), atol=1e-12, rtol=0)
    torch.testing.assert_close((measured[:, 1] * mult[:, 1].square()).diff(), torch.zeros(3, dtype=torch.double))


def test_rotated_key_noise_uses_centered_unrotated_energy():
    n = 100
    cos, sin = ref.rope_cos_sin(n, D, "cpu")
    x = ref.rope(torch.ones(n, H, D), cos, sin).transpose(0, 1)[None]
    trig = tuple(t[sens.HEAD:].transpose(0, 1) for t in (cos, sin))
    gen = torch.Generator().manual_seed(3)
    assert sens.unit_noise(x, gen, trig).abs().max() < 1e-5
    assert sens.unit_noise(x, gen).abs().max() > 0.1


def test_probe_on_tiny_cpu_qwen(tmp_path, monkeypatch):
    from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

    config = Qwen3Config(vocab_size=64, hidden_size=16, intermediate_size=32, head_dim=8,
                         num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                         rope_parameters={"rope_type": "default", "rope_theta": 1e6})
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        model = Qwen3ForCausalLM(config).eval()

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return "0 " + messages[0]["content"]

        def __call__(self, text, **kwargs):
            return SimpleNamespace(input_ids=[int(t) for t in text.split()])

    def training_text(repo, path, col):
        assert (repo, path, col) == ("Salesforce/wikitext", "wikitext-103-raw-v1/train-00000-of-00002.parquet", "text")
        yield " ".join(str(i) for i in range(1, 33))

    monkeypatch.setattr(sens, "DEV", "cpu")
    monkeypatch.setattr(sens, "texts", training_text)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: Tokenizer())
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", lambda *a, **kw: model)
    path = tmp_path / "sens.pt"
    monkeypatch.setattr(sys, "argv", ["sens.py", "--corpus", "wikitext", "--segments", "1", "--cont", "4",
                                      "--max-len", "32", "--out", str(path)])
    clean_and_noisy = []
    score = sens.score

    def record(model, kv, cont):
        result = score(model, kv, cont)
        clean_and_noisy.append(result)
        return result

    monkeypatch.setattr(sens, "score", record)
    sens.main()
    with torch.no_grad():
        clean = model(input_ids=torch.arange(31)[None]).logits[0, -4:].log_softmax(-1)
    torch.testing.assert_close(clean_and_noisy[0], clean)
    saved = torch.load(path, weights_only=True)
    assert len(clean_and_noisy) == 1 + config.num_hidden_layers * 2 * len(saved["eps"])
    assert saved["sens"].shape == (2, 2) and (saved["sens"] > 1e-9).all()
    torch.testing.assert_close(saved["mult"].log().mean(0), torch.zeros(2))
