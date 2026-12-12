import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from solutions import v10, v11
from tools import pack_v11


@pytest.fixture(autouse=True)
def defaults(monkeypatch):
    for key in list(os.environ):
        if key.startswith("KVH_"):
            monkeypatch.delenv(key)


def make_assets(path, layers, heads, dim):
    rng = torch.Generator().manual_seed(10)
    shape = (layers, 2, heads, dim)
    order = torch.rand(shape, generator=rng).argsort(-1)
    signs = torch.randint(2, shape, generator=rng, dtype=torch.int8) * 2 - 1
    q = torch.zeros((*shape, dim), dtype=torch.int8).scatter_(-2, order.unsqueeze(-2), signs.unsqueeze(-2))
    rank = torch.arange(1, dim + 1).float()
    var = torch.stack((rank.pow(-1.2), rank.pow(-0.5)))
    var = (var / var.mean(-1, keepdim=True))[None, :, None].expand(shape)
    assets = dict(w=torch.randn(layers, heads, 16, generator=rng), b=torch.randn(layers, heads, generator=rng),
                  q=q, scale=torch.ones(shape), var=var, unit="head")
    torch.save(assets, path)
    return assets


def make_layer(assets, l, n, rng):
    heads, dim = assets["var"].shape[2:]
    cos, sin = v11.rope_cos_sin(n, dim, "cpu")
    layer = []
    for j in (0, 1):
        y = torch.randn(heads, n, dim, generator=rng) * assets["var"][l, j].sqrt()[:, None, :]
        x = torch.bmm(y, assets["q"][l, j].float().transpose(1, 2))
        x += torch.randn(heads, 1, dim, generator=rng) * 0.6
        if j == 0:
            x = v11.rope(x.transpose(0, 1), cos, sin).transpose(0, 1)
        layer.append(x.unsqueeze(0).bfloat16().contiguous())
    return tuple(layer)


def test_integer_stream():
    values = torch.cat((torch.zeros(32001), torch.arange(-32768, 32768))).short()
    for q in (values, values[1:], values[:1], values[:0]):
        encoded = v11.encode_ints(q)
        assert encoded[2].numel() == ((q < -7) | (q > 7)).sum()
        assert torch.equal(v11.decode_ints(encoded, "cpu"), q)


def test_realistic_roundtrip(tmp_path, monkeypatch):
    L, H, d, n = 36, 8, 128, 769
    path = tmp_path / "assets.pt"
    assets = make_assets(path, L, H, d)
    monkeypatch.setenv("KVH_ASSETS", str(path))
    comp = v11.KVCompressor(None, None)
    rng = torch.Generator().manual_seed(12)
    kv = []
    for l in range(L):
        hidden = torch.randn(1, n, 16, generator=rng).bfloat16()
        comp.observe_prefill(l, hidden, None, None, None)
        kv.append(make_layer(assets, l, n, rng))

    expected = v10.KVCompressor._select(comp, comp._scores(kv), 4, n - 4, 128)
    c = comp.compress(kv, None, {})
    assert not comp.seen
    fine = v11.unpack_mask(c["mask"], L * H, n - 132).view(L, H, -1)
    assert torch.equal(fine, expected[:, :, :-128]) and expected[:, :, -128:].all()
    tail, sinks = 128 * L * H, 4 * L * H
    fine_count, coarse_count = int(fine.sum()), int((~fine).sum())
    assert fine_count + tail == round(0.2 * L * H * (n - 4))
    assert sinks + fine_count + tail + coarse_count == L * H * n
    assert 0 < fine_count < coarse_count and fine.sum(-1).max() > fine.sum(-1).min()
    buf = io.BytesIO()
    torch.save(c, buf)
    saved, original = buf.tell(), 2 * 2 * L * H * n * d
    assert 0 < saved < original
    print(f"CPU synthetic n={n} original={original} saved={saved} sink={sinks} "
          f"fine_body={fine_count} tail={tail} coarse={coarse_count}")
    buf.seek(0)
    dec = v11.KVCompressor(None, None)
    restored = dec.decompress(torch.load(buf, weights_only=True))
    assert len(restored) == L and not dec.seen
    for layer in restored:
        assert len(layer) == 2
        for x in layer:
            assert x.shape == (1, H, n, d) and x.dtype == torch.bfloat16
            assert torch.isfinite(x).all()

    # A dense reference uses the known orthogonal fixture basis and a per-slot step.
    cos, sin = v11.rope_cos_sin(n, d, "cpu")
    for l in (0, L // 2, L - 1):
        for j, step in enumerate((1., 1.5)):
            raw = kv[l][j][0].float().transpose(0, 1)
            body = (v11.rope(raw, cos, sin, inverse=True) if j == 0 else raw)[4:]
            mu = body.mean(0)
            centered = body - mu
            s = centered.square().mean((0, 2)).sqrt()
            delta = torch.where(expected[l], step, step * comp.coarse)
            delta[:, -128:] = step * 0.5
            delta = delta[:, :, None]
            basis = assets["q"][l, j].float()
            y = torch.bmm((centered / s[None, :, None]).transpose(0, 1), basis)
            q = (y / delta).round()
            spread = assets["var"][l, j].double().sqrt()[:, None, :]
            q[(2 * (spread / delta).log2()).round() < -4] = 0
            x = torch.bmm(q * delta, basis.transpose(1, 2)).transpose(0, 1)
            x = x * s.half().float()[None, :, None] + mu.half().float()
            if j == 0:
                x = v11.rope(x, cos[4:], sin[4:])
            assert torch.equal(restored[l][j][0, :, 4:], x.transpose(0, 1).bfloat16())
            assert q[~expected[l]].abs().sum() > 0


@pytest.mark.parametrize("n,fine", [(3, "0.20"), (17, "0.20"), (177, "0"), (189, "1"), (829, "0.20")])
def test_preserves_v10_rows(tmp_path, monkeypatch, n, fine):
    path = tmp_path / "assets.pt"
    assets = make_assets(path, 2, 2, 16)
    for key, value in (("KVH_ASSETS", str(path)), ("KVH_FINE", fine), ("KVH_KEEP", fine),
                       ("KVH_STEP_K", "1"), ("KVH_STEP_V", "1.5")):
        monkeypatch.setenv(key, value)
    rng = torch.Generator().manual_seed(14)
    kv = [make_layer(assets, l, n, rng) for l in range(2)]
    # Exercise rounding and inversion with a dense basis as well as the permutation used by the dense oracle.
    assets["q"] = torch.randint(-100, 101, assets["q"].shape, dtype=torch.int8, generator=rng)
    torch.save(assets, path)
    comp, old = v11.KVCompressor(None, None), v10.KVCompressor(None, None)
    for l in range(2):
        hidden = torch.randn(1, n, 16, generator=rng).bfloat16()
        for codec in (comp, old):
            codec.observe_prefill(l, hidden, None, None, None)
    obj = old.compress(kv, None, {})
    want = old.decompress(obj)
    got = comp.decompress(comp.compress(kv, None, {}))
    nsink = min(4, n)
    body = v11.unpack_mask(obj["mask"], 4, n - nsink).reshape(2, 2, n - nsink)
    mask = torch.cat((torch.ones(2, 2, nsink, dtype=torch.bool), body), dim=-1)
    for l in range(2):
        for j in (0, 1):
            for h in range(2):
                assert torch.equal(want[l][j][0, h, want[l][2][0, h]], got[l][j][0, h, mask[l, h]])


def test_coarse_with_no_coded_columns(tmp_path, monkeypatch):
    path = tmp_path / "assets.pt"
    assets = make_assets(path, 1, 2, 16)
    monkeypatch.setenv("KVH_ASSETS", str(path))
    monkeypatch.setenv("KVH_FINE", "0")
    monkeypatch.setenv("KVH_COARSE", "100")
    comp = v11.KVCompressor(None, None)
    rng = torch.Generator().manual_seed(15)
    kv = [make_layer(assets, 0, 213, rng)]
    comp.observe_prefill(0, torch.randn(1, 213, 16, generator=rng), None, None, None)
    obj = comp.compress(kv, None, {})
    assert all(coarse is None for _, coarse in obj["streams"])
    k, v = comp.decompress(obj)[0]
    mid = slice(4, 213 - 128)
    cos, sin = v11.rope_cos_sin(213, 16, "cpu")
    want_k = v11.rope(obj["mu"][0, 0].float()[None], cos[mid], sin[mid])
    assert torch.equal(k[0, :, mid], want_k.transpose(0, 1).bfloat16())
    assert torch.equal(v[0, :, mid], obj["mu"][0, 1, :, None].bfloat16().expand_as(v[0, :, mid]))


def test_pack_and_decode_in_isolation(tmp_path, monkeypatch):
    assets = make_assets(tmp_path / "params.pt", 1, 2, 16)
    klt, kvzap, out = tmp_path / "klt.pt", tmp_path / "kvzap.pt", tmp_path / "packed"
    torch.save(dict(head_all=(assets["q"].float(), assets["var"])), klt)
    torch.save(dict(w=assets["w"], b=assets["b"]), kvzap)
    pack_v11.main(["--klt", str(klt), "--kvzap", str(kvzap), "--unit", "head", "--fit", "all",
                   "--out-dir", str(out), "KVH_FINE=0.15", "KVH_COARSE=4", "KVH_TAIL=7"])
    assert {p.name for p in out.iterdir()} == {"assets.pt", "compress.py"}
    assert (out / "assets.pt").stat().st_size <= 100 << 20
    assert (out / "compress.py").stat().st_size <= 1 << 20
    assert "os.environ" not in (out / "compress.py").read_text()
    monkeypatch.setenv("KVH_ASSETS", "missing")
    spec = importlib.util.spec_from_file_location("packed", out / "compress.py")
    packed = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(packed)
    enc = packed.KVCompressor(None, None)
    assert (enc.keep, enc.coarse, enc.tail) == (0.15, 4, 7)
    rng = torch.Generator().manual_seed(16)
    kv = [make_layer(assets, 0, 94, rng)]
    enc.observe_prefill(0, torch.randn(1, 94, 16, generator=rng), None, None, None)
    obj = enc.compress(kv, None, {})
    torch.save(obj, tmp_path / "obj.pt")
    subprocess.run([sys.executable, "-I", "-B", "-c", """
import runpy, torch
decoder = runpy.run_path("packed/compress.py")["KVCompressor"](None, None)
torch.save(decoder.decompress(torch.load("obj.pt", weights_only=True)), "result.pt")
"""], cwd=tmp_path, check=True)
    result = torch.load(tmp_path / "result.pt", weights_only=True)
    for x, y in zip(enc.decompress(obj)[0], result[0]):
        assert torch.equal(x, y)


def test_pool_keeps_the_span_around_a_strong_slot():
    c = v11.KVCompressor.__new__(v11.KVCompressor)
    c.keep, c.pool = 3 / 40, 3
    s = torch.zeros(1, 1, 44)
    s[0, 0, 4 + 20] = 5.0  # one strong slot in the body after 4 sinks
    fine = c._select(s, 4, 0)[0, 0]
    assert fine.nonzero().flatten().tolist() == [19, 20, 21]
    c.pool = 1
    assert 20 in c._select(s, 4, 0)[0, 0].nonzero().flatten().tolist()


def lift_fixture(path, layers, heads, length, dim):
    params = make_assets(path, layers, heads, dim)
    rng = torch.Generator().manual_seed(1100 + length)
    cache = [make_layer(params, layer, length, rng) for layer in range(layers)]
    hidden = torch.randn(layers, 1, length, 16, generator=rng).bfloat16()
    return params, cache, hidden


def prefill(codec, cache, hidden):
    for layer, (keys, values) in enumerate(cache):
        codec.observe_prefill(layer, hidden[layer], None, keys, values)


def direct_oracle(coeff, stats, bits):
    mean, spread = stats.float()
    target = (coeff - mean) / spread
    costs = (1, .36338, .11748, .03455, .00950)
    offers = [(float(scale) ** 2 * (left - right), column) for column, scale in enumerate(spread)
              for left, right in zip(costs, costs[1:])]
    order = [column for _, column in sorted(offers, key=lambda item: -item[0])[:bits]]
    result = torch.zeros_like(target)
    levels = [(), (.797885,), (.45278, 1.51042), (.2451, .7560, 1.3439, 2.1519), v11.LM4]
    for column in set(order):
        positive = torch.tensor(levels[order.count(column)])
        table = torch.cat((-positive.flip(0), positive))
        result[:, column] = table[(target[:, column, None] - table).abs().argmin(-1)]
    return result * spread + mean


@pytest.mark.parametrize("length", [3, 4, 29, 132, 247, 997])
def test_lift_support_and_original_rotation(tmp_path, monkeypatch, length):
    path = tmp_path / "assets.pt"
    params, cache, hidden = lift_fixture(path, 2, 3, length, 16)
    monkeypatch.setenv("KVH_ASSETS", str(path))
    monkeypatch.setenv("KVH_LIFT", "110")
    encoder = v11.KVCompressor(None, None)
    prefill(encoder, cache, hidden)
    sinks = min(4, length)
    tail = min(128, length - sinks)
    body = length - sinks - tail
    scores = encoder._scores(cache)
    expected = v10.KVCompressor._select(encoder, scores, sinks, length - sinks, tail)
    obj = encoder.compress(cache, None, {"context_length": length})
    with pytest.raises(RuntimeError, match="prefill"):
        encoder.compress(cache, None, {})
    actual = v11.unpack_mask(obj["mask"], 6, body).view(2, 3, body)
    assert torch.equal(actual, expected[:, :, :body])
    main_scores = scores[:, :, sinks:sinks + body][actual]
    flags = v11.unpack_mask(obj["flags"], 1, main_scores.numel()).flatten()
    assert int(flags.sum()) == round(main_scores.numel() / 4)
    if flags.any():
        assert main_scores[flags].min() >= main_scores[~flags].max()
    primary = torch.zeros_like(expected)
    primary[:, :, :body][actual] = flags
    buf = io.BytesIO()
    torch.save(obj, buf)
    buf.seek(0)
    layers = v11.KVCompressor(None, None).decompress(torch.load(buf, weights_only=True))
    assert len(layers) == 2
    cos, sin = v11.rope_cos_sin(length, 16, "cpu")
    for layer, (keys, values, mask) in enumerate(layers):
        counts = sinks + expected[layer].sum(1)
        assert mask.dtype == torch.bool and mask.shape == (1, 3, int(counts.max()))
        assert torch.equal(mask[0], torch.arange(mask.shape[2])[None] < counts[:, None])
        for tensor in (keys, values):
            assert tensor.dtype == torch.bfloat16 and tensor.shape == (*mask.shape, 16)
            assert torch.isfinite(tensor).all() and not tensor[~mask].count_nonzero()
        for head in range(3):
            positions = expected[layer, head].nonzero().flatten()
            absolute = positions + sinks
            basis = params["q"][layer, 0, head].float()
            raw = cache[layer][0][0, head, absolute].float()
            coeff = v11.rope(raw, cos[absolute, 0], sin[absolute, 0], inverse=True) @ basis
            anchor = primary[layer, head, positions]
            for members, bits in ((positions >= body, 20), (anchor, 13), ((positions < body) & ~anchor, 8)):
                if members.any():
                    chosen = absolute[members]
                    quant = direct_oracle(coeff[members], obj["stats"][layer, 0, :, head], bits)
                    want = v11.rope(quant @ basis.T, cos[chosen, 0], sin[chosen, 0]).bfloat16()
                    got = keys[0, head, sinks:counts[head]][members]
                    torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_lift_wire_rates(tmp_path, monkeypatch):
    path = tmp_path / "assets.pt"
    length = 10240
    _, cache, hidden = lift_fixture(path, 1, 8, length, 128)
    monkeypatch.setenv("KVH_ASSETS", str(path))
    original = sum(tensor.nbytes for tensor in cache[0])
    count = round(.2 * 8 * (length - 4)) - 128 * 8
    anchors = round(count / 4)
    queries = torch.randn(128, 64, generator=torch.Generator().manual_seed(55)) / 128 ** .5
    logit_errors = []
    for point, high, low in ((90, 288, 176), (110, 256, 128), (130, 232, 96)):
        monkeypatch.setenv("KVH_LIFT", str(point))
        encoder = v11.KVCompressor(None, None)
        prefill(encoder, cache, hidden)
        obj = encoder.compress(cache, None, {})
        assert 8 * obj["payload"].numel() == 128 * 8 * 384 + anchors * high + (count - anchors) * low
        buf = io.BytesIO()
        torch.save(obj, buf)
        ratio = original / buf.tell()
        print(f"lift{point} synthetic original={original} saved={buf.tell()} ratio={ratio:.3f}")
        assert ratio == pytest.approx(point, rel=.05)
        buf.seek(0)
        keys, values, mask = v11.KVCompressor(None, None).decompress(torch.load(buf, weights_only=True))[0]
        assert keys.shape == values.shape == (*mask.shape, 128)
        assert int(mask.sum()) == 8 * 132 + count
        body = v11.unpack_mask(obj["mask"], 8, length - 132)
        sketch = ~v11.unpack_mask(obj["flags"], 1, count)[0]
        compact = torch.arange(keys.shape[2] - 4)[None] < body.sum(1, keepdim=True)
        error = (keys[0, :, 4:][compact][sketch].float() - cache[0][0][0, :, 4:-128][body][sketch].float())
        logit_mse = float((error @ queries).square().mean())
        print(f"lift{point} sketch K energy/d={float(error.square().mean()):.5f} logit_mse={logit_mse:.5f}")
        assert logit_mse == pytest.approx(float(error.square().mean()), rel=.10)
        logit_errors.append(logit_mse)
    assert logit_errors[0] < logit_errors[1] < logit_errors[2]


@pytest.mark.parametrize("correlated", [True, False])
def test_lift_innovation_error(tmp_path, monkeypatch, correlated):
    length, dim = 8192, 128
    path = tmp_path / "assets.pt"
    params = make_assets(path, 1, 1, dim)
    monkeypatch.setenv("KVH_ASSETS", str(path))
    monkeypatch.setenv("KVH_LIFT", "110")
    rng = torch.Generator().manual_seed(411)
    keys = torch.randn(length, dim, generator=rng)
    keys[:, :4] *= 5
    values = torch.randn(length, dim, generator=rng)
    if correlated:
        values = keys[:, :4] @ torch.randn(4, dim, generator=rng) / 10 + .05 * values
    cos, sin = v11.rope_cos_sin(length, dim, "cpu")
    key_basis, value_basis = params["q"][0, :, 0].float()
    rotated = v11.rope(keys @ key_basis.T, cos[:, 0], sin[:, 0])
    cache = [(rotated[None, None].bfloat16(), (values @ value_basis.T)[None, None].bfloat16())]
    encoder = v11.KVCompressor(None, None)
    prefill(encoder, cache, torch.randn(1, 1, length, 16, generator=rng))
    obj = encoder.compress(cache, None, {})
    _, restored, _ = v11.KVCompressor(None, None).decompress(obj)[0]
    positions = v11.unpack_mask(obj["mask"], 1, length - 132)[0].nonzero().flatten()
    sketch = ~v11.unpack_mask(obj["flags"], 1, positions.numel())[0]
    target = cache[0][1][0, 0, positions[sketch] + 4].float()
    direct = direct_oracle(target @ value_basis, obj["stats"][0, 1, :, 0], 64) @ value_basis.T
    lifted = restored[0, 0, 4:4 + positions.numel()][sketch].float()
    plain_mse = float((direct.bfloat16().float() - target).square().mean())
    lift_mse = float((lifted - target).square().mean())
    print(f"correlated={correlated} direct_mse={plain_mse:.6f} lift_mse={lift_mse:.6f}")
    assert lift_mse <= plain_mse * (.75 if correlated else 1.0001)


def test_lift_standalone_processes(tmp_path, monkeypatch):
    params, cache, hidden = lift_fixture(tmp_path / "params.pt", 2, 2, 1537, 32)
    klt, kvzap = tmp_path / "klt.pt", tmp_path / "kvzap.pt"
    basis = torch.linalg.qr(torch.randn(params["q"].shape, generator=torch.Generator().manual_seed(62))).Q
    torch.save(dict(head_all=(basis, params["var"])), klt)
    torch.save(dict(w=params["w"], b=params["b"]), kvzap)
    out = tmp_path / "lift"
    pack_v11.main(["--klt", str(klt), "--kvzap", str(kvzap), "--unit", "head", "--fit", "all",
                   "--out-dir", str(out), "KVH_LIFT=130", "KVH_FINE=0.2"])
    monkeypatch.setenv("KVH_ASSETS", "missing")
    monkeypatch.setenv("KVH_LIFT", "0")
    torch.save((cache, hidden), tmp_path / "inputs.pt")
    setup = """
import io, runpy, torch
codec = runpy.run_path('lift/compress.py')['KVCompressor'](None, None)
"""
    encode = """
cache, hidden = torch.load('inputs.pt', weights_only=True)
for layer, (keys, values) in enumerate(cache):
    codec.observe_prefill(layer, hidden[layer], None, keys, values)
obj = codec.compress(cache, None, {})
stream = io.BytesIO()
torch.save(obj, stream)
"""
    first = encode + """
from pathlib import Path
Path('wire.pt').write_bytes(stream.getvalue())
torch.save(codec.decompress(obj), 'local.pt')
"""
    second = """
from pathlib import Path
wire = Path('wire.pt').read_bytes()
obj = torch.load(io.BytesIO(wire), weights_only=True)
assert obj['point'] == 130
decoded = codec.decompress(obj)
for actual, expected in zip(decoded, torch.load('local.pt', weights_only=True), strict=True):
    assert all(torch.equal(left, right) for left, right in zip(actual, expected, strict=True))
""" + encode + "assert stream.getvalue() == wire\n"
    for seed, script in enumerate((first, second)):
        subprocess.run([sys.executable, "-I", "-B", "-c", setup + f"torch.manual_seed({seed})\n" + script],
                       cwd=tmp_path, check=True)


def test_lift_contest_report(tmp_path):
    protocol = "agnostic:mask=normal:model=Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218"
    sizes = dict(lb=39, lbv=39, r16=26, s16=26, t16=39, r8=26, mrcr=24)
    for shard, count in sizes.items():
        for arm in ("base", "c663", "lift90", "lift110", "lift130"):
            name = f"base_{shard}" if arm == "base" else f"{shard}_{arm}"
            with (tmp_path / f"{name}.jsonl").open("w") as output:
                for index in reversed(range(count)) if arm == "base" else range(count):
                    item = f"{shard}-{index}"
                    length = 16384 if shard.endswith("16") else 8192
                    row = dict(id=item, item_hash=f"hash-{item}", protocol=protocol, n=length, orig=85 * length,
                               nbytes=length, score=1, token_f1=.3, difflib=.2, t_compress=5, t_decompress=10)
                    if shard == "lb":
                        if (index == 0 and arm != "lift90") or (index == 1 and arm == "c663"):
                            row["score"] = 0
                        if index in (2, 3) and arm == "lift90":
                            row["score"] = 0
                    if shard == "r16" and index == 0:
                        row.update(score=.25 if arm == "lift90" else .5, t_compress=12, t_decompress=3)
                    if shard == "t16" and index == 2 and arm == "lift110":
                        row["t_compress"] += .0001
                    if shard == "r8" and index in (3, 4) and arm == "lift130":
                        row["score"] = 0
                    if shard == "mrcr":
                        del row["score"]
                        row.update(answer=["Needle!"], pred="a NEEDLE!" if index == 0 else "Needle")
                        if arm == "lift130":
                            row["nbytes"] *= 2
                    output.write(json.dumps(row) + "\n")

    def report():
        return subprocess.run(["bash", str(ROOT / "tools/loop_v11.sh"), "--report", str(tmp_path)],
                              env={**os.environ, "KVH_PYTHON": sys.executable}, text=True, capture_output=True)

    result = report()
    assert result.returncode == 0, result.stderr
    lines = {tuple(line.split()[:2]): line for line in result.stdout.splitlines()}
    assert "P=99.02" in lines["lift90", "r16"]
    assert "score=1.0000/1.0000 P=100.00" in lines["lift90", "mrcr"]
    assert "vs_id=-2/+1 vs_663=-2/+2 id_solved_vs_663=-2/+1" in lines["lift90", "lb"]
    assert "n=219 ratio=85.00000x" in lines["lift90", "pooled"]
    assert "max16k_pair=15.0000s lb_net=1 ruler_net=0 gate=PASS" in lines["lift90", "pooled"]
    assert "max16k_pair=15.0001s" in lines["lift110", "pooled"] and "gate=FAIL" in lines["lift110", "pooled"]
    assert "ruler_net=2 gate=FAIL" in lines["lift130", "pooled"]
    assert f"ratio={85 * 310 / (310 + 24):.5f}x" in lines["lift130", "pooled"]
    file = tmp_path / "lbv_lift90.jsonl"
    rows = file.read_text().splitlines()
    for invalid in (rows[:-1], rows + rows[:1], [rows[0].replace("hash-", "other-")] + rows[1:]):
        file.write_text("\n".join(invalid))
        result = report()
        assert result.returncode and "gate=PASS" not in result.stdout
