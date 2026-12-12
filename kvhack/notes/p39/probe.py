"""Measure real packed asset size and three rankings in a single public prefill."""
import hashlib
import json
import sys
import time
from pathlib import Path
import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from notes.p29.screen import harness, items, REV, validate
from notes.p30.probe import Done
from notes.p39.layers import nonlinear

SOURCE = "08691ae125f73c8d55bbe904210e592452b32b2707ae53286142933e2e6179b7"
RATES = (.055, .11)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_model(path):
    assert path.stat().st_size == 302667192 and digest(path) == SOURCE
    src = load_file(str(path), device="cpu")
    fields = ("0.weight", "0.bias", "2.weight", "2.bias")
    assert set(src) == {f"layers.{i}.{k}" for i in range(36) for k in fields}
    w, b, v, c = (torch.stack([src[f"layers.{i}.{k}"] for i in range(36)]).float() for k in fields)
    assert w.shape == (36,512,4096) and b.shape == (36,512)
    assert v.shape == (36,8,512) and c.shape == (36,8)
    assert all(x.isfinite().all() for x in (w,b,v,c))
    scale = w.abs().amax(-1,keepdim=True).clamp_min(1e-10) / 127
    codes = (w / scale).round().clamp(-127,127).to(torch.int8)
    return (w, scale, b, v, c), (codes, scale, b.half(), v.half(), c.half())


def pack(control, packed, target):
    obj = torch.load(control, map_location="cpu", weights_only=True)
    assert obj["unit"] == "head" and "pred" in obj
    fixed = {k: obj[k] for k in ("q", "scale", "var", "unit", "w", "b")}
    assert obj.get("mult") is None or (obj["mult"] == 1).all()
    fixed["nonlinear"] = packed
    with target.open("xb") as f:
        torch.save(fixed, f)
    assert target.stat().st_size <= 100 << 20
    return dict(size=target.stat().st_size, sha256=digest(target))


def selection(base, scores, rate):
    n = scores.shape[-1]
    base.keep = rate
    mask = base._select(scores, 4, n-4, 128)
    assert mask[..., -128:].all()
    return mask[..., :-128]


class Probe:
    query_window = 1

    def __init__(self, base, ref, compact):
        self.base = base
        self.ref = ref
        self.compact = compact
        self.rows = []

    def observe_prefill(self, i, h, q, k, v):
        assert i == len(self.rows)
        self.base.observe_prefill(i, h, q, k, v)
        self.rows.append((nonlinear(h, self.ref, i), nonlinear(h, self.compact, i)))

    def compress(self, kv, queries, info):
        linear = self.base._scores(kv)
        self.base.seen.clear()
        ref, test = (torch.stack(col) for col in zip(*self.rows))
        self.rows.clear()
        assert linear.shape == ref.shape == test.shape
        assert all(x.isfinite().all() for x in (linear, ref, test))
        self.summary = {}
        for rate in RATES:
            logs = [selection(self.base, s, rate) for s in (ref, test, linear)]
            baseline, compact, simple = logs
            count = int(baseline.sum())
            assert count > 0 and count == int(compact.sum()) == int(simple.sum())
            self.summary[rate] = dict(free=count,
                                      overlap=int((baseline & compact).sum())/count,
                                      overlap_with_linear=int((simple & compact).sum())/count,
                                      mean_absolute_score_error=float((test-ref).abs().mean()))
        raise Done


@torch.no_grad()
def main(weights):
    assert harness.PROTOCOL == "agnostic:mask=normal"
    out = Path("../out")
    validate(Path("control"), out)
    original, small = read_model(Path(weights))
    asset = out / "assets.pt"
    metadata = pack(Path("control/assets.pt"), small, asset)
    loaded = torch.load(asset, map_location="cpu", weights_only=True)["nonlinear"]
    assert all(torch.equal(a, b) for a, b in zip(small, loaded, strict=True))
    print("asset", metadata, flush=True)
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL, revision=REV, local_files_only=True)
    model = harness.AutoModelForCausalLM.from_pretrained(
        harness.MODEL, revision=REV, dtype=torch.bfloat16, attn_implementation="kvh",
        device_map="cuda", local_files_only=True).eval()
    versions = [p._version for p in model.parameters()]
    enc = Probe(harness.load_solution("control/compress.py", model, tok), original, loaded)
    docs = {}
    for name, it in items("primary"):
        if name in docs:
            continue
        torch.cuda.reset_peak_memory_stats()
        t = time.monotonic()
        try:
            harness.run_item(model, tok, enc, None, it)
            raise AssertionError("unexpected generation")
        except Done:
            harness.check_hooks(model)
        torch.cuda.synchronize()
        assert versions == [p._version for p in model.parameters()]
        assert not enc.rows and not enc.base.seen
        docs[name] = dict(item=harness.item_identity(it), data=enc.summary, seconds=time.monotonic()-t,
                          peak=torch.cuda.max_memory_allocated()/2**30)
        print(name, docs[name], flush=True)
    assert len(docs) == 5
    lo = min(d["data"][rate]["overlap"] for d in docs.values() for rate in RATES)
    peak = max(d["peak"] for d in docs.values())
    worst = max(d["seconds"] for d in docs.values())
    result = dict(gpu=torch.cuda.get_device_name(), docs=docs, asset=metadata, source=SOURCE,
                  min_overlap=lo, peak=peak, worst=worst, passed=lo >= .9 and peak <= 29 and worst < 30)
    print("min_overlap", lo, "peak", peak, "worst", worst, "passed", result["passed"])
    (out / "probe.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main(sys.argv[1])
