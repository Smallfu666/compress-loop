"""r1c metric probe: per-layer, per-KV-head query second moment and output Gram, on public generic text.

What this measures, and nothing else
------------------------------------
For every decoder layer `l` and KV head `g` of a GQA model:

    Sigma_q[l, g] = mean over the group's query heads and all tokens of  q q^T / d^2     [d, d], float32
    M_v[l, g]     = sum over the group's query heads h of W_o_h^T W_o_h                    [d, d], float32

`q` is the post-RoPE query the layer itself used (q_proj, then q_norm, then rotate_half with the model's own
cos/sin), and the group is the model's contiguous GQA grouping: KV head g owns query heads g*k .. g*k+k-1.
`W_o` is `o_proj.weight`, whose columns are indexed by *query* head.  All k query heads of a group read the same
values, so `M_v[g]` aggregates the group's k output blocks into one `[d, d]` matrix - the diagonal `[d, d]` blocks
of the group's `[k*d, k*d]` Gram, summed.  It is one matrix per KV head, not one per query head.

`trace_mv_sigma[l, g] = Tr(Sigma_q @ M_v)` is stored as `trace_mv_sigma`.  By the cyclic property of the trace it
equals `E_{delta ~ N(0, Sigma_q)}[delta^T M_v delta] = sum_h E[|W_o_h delta|^2]`, i.e. the expected squared
output-space norm of a value error whose covariance is the group's normalised query second moment.  That identity
is the only thing the number is; it is not a measured quality or sensitivity of the model.

What this is not
----------------
No items, prompts, targets, generations, per-sample outputs or attention weights are stored, and no evaluation
split is read: the only input is one public WikiText train shard.  The output is a controller cache artifact
(`metric.pt` + `output.json`), explicitly `official_asset: false`.  A tensor here cannot establish P, a ratio or
any leaderboard claim by itself; it only says where a group's query energy sits.

Cost
----
One forward pass over `segments * tokens` public tokens on one GPU.  `plan()` prices it against the 1 SU
proposal bound (H200 = 60 SU per GPU-hour) from three stated assumptions - interpreter plus 8B bf16 load,
prefill throughput, and the Sigma accumulation - and refuses a plan that exceeds the bound instead of pricing
it.  The real cost is the job's `sacct` ElapsedRaw; the bound is a plan, not a measurement.

Usage (the controller runs this; it is not part of any submission):

    python kvhack/solutions/r1c_metric_probe.py --out <controller cache>/r1c_metric --dry-run
    python kvhack/solutions/r1c_metric_probe.py --out <controller cache>/r1c_metric

`--dry-run` prints the plan and writes nothing.
"""
import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch

MODEL = "Qwen/Qwen3-8B"
MODEL_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
DATASET = "Salesforce/wikitext"
DATASET_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
DATA_CONFIG = "wikitext-103-raw-v1"
DATA_SPLIT = "train"
DATA_FILE = "wikitext-103-raw-v1/train-00000-of-00002.parquet"
TEXT_COLUMN = "text"
ALLOWED_SPLITS = ("train",)
FORBIDDEN_IN_PATH = ("validation", "test", "answers", "ruler", "longbench", "mrcr", "lb/")

DEFAULT_SEGMENTS = 2
DEFAULT_TOKENS = 8192
CHUNK = 2048  # tokens per accumulation block: bounds the float64 block to a few hundred MB at d=128
ATTN_ATOL = 5e-2  # bf16 attention probabilities: 2-3 significant digits, so 5% is a loose but real gate

SU_PER_GPU_HOUR = 60.0  # H200, .agents/skills/nano4/SKILL.md (verified against wallet 2026-10-18)
SU_CAP = 1.0  # this probe's proposal bound; the owner's shared cap is separate and larger
STARTUP_S = 45.0  # interpreter + torch/transformers import + 8B bf16 from a warm /work cache (assumption)
TOKENS_PER_S = 20_000.0  # bf16 prefill of an 8B model on one H200 (assumption, conservative)
SIGMA_S = 0.05  # 36 layers of d=128 float64 einsum (assumption, generous)

MANIFEST_KEYS = frozenset({"artifact", "output_dir", "official_asset", "sha256", "dtypes", "shapes", "input",
                           "domain", "resources", "notes"})
REQUIRED_RESOURCES = ("gpu_type", "gpus", "wall_seconds", "su")
EXPECTED_GEOMETRY = dict(layers=36, q_heads=32, kv_heads=8, head_dim=128)
M_V_SEMANTICS = ("sum over the group's query heads h of W_o[:, h*d:(h+1)*d]^T W_o[:, h*d:(h+1)*d]: one [d, d] "
                 "matrix per KV head, not one per query head")
_T0 = time.monotonic()  # so wall_seconds covers the torch import too


# ------------------------------------------------------------------ primitives


def tensor_sha256(t):
    """SHA256 of a tensor's dtype, shape and bytes, independent of the file it is later stored in."""
    t = t.detach().to("cpu").contiguous()
    h = hashlib.sha256()
    h.update(f"{tuple(t.shape)}|{t.dtype}|".encode())
    h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_finite(name, x):
    if not torch.isfinite(x).all():
        raise ValueError(f"{name} is not finite; refusing to write a metric from it")


def post_rope(mod, hidden, proj, norm, cos, sin):
    """One attention projection of `hidden` [1, m, width], post-RoPE: [1, heads, m, head_dim].

    `position_embeddings` from the layer hook is the model's own cos/sin, with one duplicated frequency per
    coordinate (the rotate_half convention), so what this returns is the tensor the layer's attention used, not a
    re-derived approximation of it.  Same construction as v15_select.post_rope (research/kimi-r150), kept here so
    this probe does not depend on a branch that is not on the controller tree.
    """
    if hidden.dim() != 3 or hidden.shape[0] != 1:
        raise ValueError(f"hidden states must be [1, tokens, width], not {tuple(hidden.shape)}")
    if cos.dim() != 3 or cos.shape[0] != 1 or sin.shape != cos.shape:
        raise ValueError(f"cos/sin must both be [1, tokens, head_dim], not {tuple(cos.shape)} and {tuple(sin.shape)}")
    d = mod.head_dim
    if d % 2:
        raise ValueError(f"head_dim {d} is odd: rotate_half pairs coordinates, so it needs an even head_dim")
    if cos.shape[1] != hidden.shape[1] or cos.shape[2] != d:
        raise ValueError(f"cos {tuple(cos.shape)} does not match {hidden.shape[1]} tokens of head_dim {d}")
    x = getattr(mod, proj)(hidden).view(*hidden.shape[:-1], -1, d)
    layer_norm = getattr(mod, norm, None)
    if layer_norm is not None:  # Qwen3 has q_norm/k_norm; a model without them skips this
        x = layer_norm(x)
    x = x.transpose(1, 2)
    half = d // 2
    rot = torch.cat([-x[..., half:], x[..., :half]], -1)  # rotate_half, as the model applies it
    return (x * cos[:, None] + rot * sin[:, None]).detach()


def out_gram(wo, group, head_dim, heads_per_group):
    """M_v for KV head `group`: the sum over its query heads of W_o_h^T W_o_h, accumulated in float64.

    `group` selects the KV head, whose query heads are `group*k .. group*k+k-1`.  The k heads share the group's
    values, so a value error `delta` reaches the output through all of them and the group's squared output change
    is `delta^T M_v delta = sum_h |W_o_h delta|^2`.  Summing the k diagonal [d, d] blocks of the group's
    [k*d, k*d] Gram is exactly that, and it keeps one [d, d] matrix per KV head.
    """
    wo = wo.detach()
    if wo.dim() != 2:
        raise ValueError(f"o_proj weight must be [out, in], not {tuple(wo.shape)}")
    if heads_per_group < 1:
        raise ValueError(f"heads_per_group must be positive, not {heads_per_group}")
    if head_dim < 1:
        raise ValueError(f"head_dim must be positive, not {head_dim}")
    if wo.shape[1] % head_dim:
        raise ValueError(f"o_proj has {wo.shape[1]} input features, not a multiple of head_dim {head_dim}")
    heads = wo.shape[1] // head_dim
    if heads % heads_per_group:
        raise ValueError(f"{heads} o_proj heads do not group into {heads_per_group} per kv head")
    groups = heads // heads_per_group
    if not 0 <= group < groups:
        raise ValueError(f"group {group} is outside the {groups} kv-head groups o_proj carries")
    check_finite("o_proj weight", wo)
    first = group * heads_per_group * head_dim
    blk = wo[:, first:first + heads_per_group * head_dim].double()
    per = blk.view(blk.shape[0], heads_per_group, head_dim)  # [out, k, d]
    gram = torch.einsum("ohi,ohj->ij", per, per)  # sums over the output width and over the group's k heads
    if not torch.isfinite(gram).all():
        raise ValueError("o_proj block produced a non-finite Gram")
    return gram.float().detach()


class SigmaAccumulator:
    """Sum of q q^T over a contiguous GQA group's query heads and tokens, finalised as a mean of q q^T / d^2."""

    def __init__(self, kv_heads, head_dim, chunk=CHUNK):
        if kv_heads < 1 or head_dim < 1:
            raise ValueError(f"need positive kv_heads and head_dim, got {kv_heads} and {head_dim}")
        if chunk < 1:
            raise ValueError(f"chunk must be positive, not {chunk}")
        self.kv_heads, self.head_dim, self.chunk = int(kv_heads), int(head_dim), int(chunk)
        self.groups = 0
        self.tokens = 0
        self.total = None

    def add(self, q):
        """q: [q_heads, tokens, head_dim] or [1, q_heads, tokens, head_dim], post-RoPE, any float dtype/device."""
        q = q.detach()
        if q.dim() == 4:
            if q.shape[0] != 1:
                raise ValueError(f"expected one sequence, got batch {q.shape[0]}")
            q = q[0]
        if q.dim() != 3:
            raise ValueError(f"queries must be [heads, tokens, head_dim], not {tuple(q.shape)}")
        heads, tokens, d = q.shape
        if d != self.head_dim:
            raise ValueError(f"queries have head_dim {d}, the accumulator was built for {self.head_dim}")
        if tokens < 1:
            raise ValueError("no tokens to accumulate")
        if heads % self.kv_heads:
            raise ValueError(f"{heads} query heads are not a whole number of groups over {self.kv_heads} kv heads")
        groups = heads // self.kv_heads
        if self.groups not in (0, groups):
            raise ValueError(f"query-head groups changed from {self.groups} to {groups}")
        check_finite("post-RoPE queries", q)
        if self.total is None:
            self.total = torch.zeros(self.kv_heads, d, d, dtype=torch.float64, device=q.device)
        elif self.total.device != q.device:
            raise ValueError(f"queries moved from {self.total.device} to {q.device}")
        self.groups = groups
        for a in range(0, tokens, self.chunk):
            blk = q[:, a:a + self.chunk].double()
            per_head = torch.einsum("htd,hte->hde", blk, blk)  # [q_heads, d, d], summed over tokens
            self.total += per_head.view(self.kv_heads, groups, d, d).sum(1)  # contiguous groups
        self.tokens += tokens
        if not torch.isfinite(self.total).all():
            raise ValueError("accumulated query second moment overflowed")
        return self

    def value(self):
        if self.total is None or self.tokens < 1:
            raise ValueError("no queries were accumulated")
        scale = float(self.tokens * self.groups * self.head_dim * self.head_dim)
        out = (self.total / scale).float().detach()
        check_finite("Sigma_q", out)
        return out


def sigma_q(q, kv_heads, chunk=CHUNK):
    """Convenience one-shot form of SigmaAccumulator: [kv_heads, d, d] float32."""
    q = q.detach()
    head_dim = q.shape[-1]
    return SigmaAccumulator(kv_heads, head_dim, chunk).add(q).value()


# ------------------------------------------------------------------ collection


def collect(model, forward, segments, kv_heads, head_dim, chunk=CHUNK):
    """Run `forward(ids)` once per segment with a pre-hook on every attention module.

    Returns ([Sigma_q per layer], [tokens per layer]).  The hook reads `position_embeddings` from the layer's own
    kwargs and fails closed when it is absent, so a transformers version that stops passing it cannot silently
    produce pre-RoPE statistics.
    """
    layers = list(model.model.layers)
    accs = [SigmaAccumulator(kv_heads, head_dim, chunk) for _ in layers]
    seen = [0] * len(layers)

    def grab(mod, args, kwargs):
        emb = kwargs.get("position_embeddings", None)
        if emb is None:
            raise ValueError(f"layer {getattr(mod, 'layer_idx', '?')} was called without position_embeddings; "
                             "refusing to derive RoPE by hand")
        if "hidden_states" not in kwargs:
            raise ValueError(f"layer {getattr(mod, 'layer_idx', '?')} was called without hidden_states as a kwarg")
        q = post_rope(mod, kwargs["hidden_states"], "q_proj", "q_norm", *emb)
        idx = int(mod.layer_idx)
        accs[idx].add(q[0])
        seen[idx] += 1

    hooks = [layer.self_attn.register_forward_pre_hook(grab, with_kwargs=True) for layer in layers]
    try:
        for ids in segments:
            seen[:] = [0] * len(seen)
            forward(ids)
            missed = [i for i, n in enumerate(seen) if n != 1]
            if missed:
                raise RuntimeError(f"layers {missed} ran {[seen[i] for i in missed]} times in one segment, expected 1")
    finally:
        for hook in hooks:
            hook.remove()
    return [acc.value() for acc in accs], [acc.tokens for acc in accs]


def attention_probs(q, k, heads_per_group, causal=True):
    """Softmax attention of post-RoPE q [q_heads, m, d] over post-RoPE k [kv_heads, n, d] -> [q_heads, m, n]."""
    q, k = q.detach().float(), k.detach().float()
    if q.dim() != 3 or k.dim() != 3:
        raise ValueError(f"q and k must be [heads, tokens, dim], not {tuple(q.shape)} and {tuple(k.shape)}")
    kv_heads, n, d = k.shape
    if q.shape[0] != kv_heads * heads_per_group or q.shape[-1] != d:
        raise ValueError(f"{q.shape[0]} queries of dim {q.shape[-1]} do not group into {kv_heads} x "
                         f"{heads_per_group} of dim {d}")
    m = q.shape[1]
    if n < m:
        raise ValueError(f"{n} keys for {m} queries")
    keys = k[:m]  # a causal query at position i < m can only see keys before i
    logits = torch.einsum("hgtd,hnd->hgtn", q.view(kv_heads, heads_per_group, m, d), keys) / math.sqrt(d)
    if causal:
        idx = torch.arange(m, device=q.device)
        logits = logits.masked_fill(torch.arange(keys.shape[1], device=q.device)[None, :] > idx[:, None],
                                    float("-inf"))
    return logits.softmax(-1).reshape(kv_heads * heads_per_group, m, keys.shape[1])


def check_attention(ours, theirs, atol=ATTN_ATOL):
    """Fail closed unless our post-RoPE q/k reproduce the model's own attention matrix."""
    if tuple(ours.shape) != tuple(theirs.shape):
        raise ValueError(f"attention shapes differ: {tuple(ours.shape)} vs {tuple(theirs.shape)}")
    check_finite("recomputed attention", ours)
    check_finite("model attention", theirs)
    diff = float((ours - theirs.float()).abs().max())
    if diff > atol:
        raise ValueError(f"post-RoPE q/k do not reproduce the model's attention (max |dp| {diff:.3g} > {atol}); "
                         "the query norm, the rotation or the GQA grouping is wrong")
    return diff


def _set_attention(model, name):
    """Switch the attention implementation; returns the previous one (transformers >= 4.48 has the setter)."""
    prev = getattr(model.config, "_attn_implementation", None)
    if hasattr(model, "set_attn_implementation"):
        model.set_attn_implementation(name)
    else:
        model.config._attn_implementation = name
    return prev


def _restore_attention(model, prev):
    if prev is None:
        return
    if hasattr(model, "set_attn_implementation"):
        model.set_attn_implementation(prev)
    else:
        model.config._attn_implementation = prev


def load_model(name, revision, device):
    """bf16 on `device`, with the kwarg name of the installed transformers."""
    from transformers import AutoModelForCausalLM

    kw = dict(revision=revision, device_map=device, attn_implementation="sdpa")
    try:
        return AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, **kw).eval()
    except TypeError:  # transformers before 4.56 names the kwarg torch_dtype
        return AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16, **kw).eval()


def verify_attention(model, ids, heads_per_group, atol=ATTN_ATOL):
    """One short eager forward: prove the captured q/k are the ones the layers used.  Raises on mismatch."""
    prev = _set_attention(model, "eager")
    got = {}

    def grab(which):
        def fn(mod, args, kwargs):
            emb = kwargs.get("position_embeddings", None)
            if emb is None:
                raise ValueError(f"layer {getattr(mod, 'layer_idx', '?')} was called without position_embeddings")
            proj, norm = ("q_proj", "q_norm") if which == "q" else ("k_proj", "k_norm")
            got.setdefault((int(mod.layer_idx), which), []).append(
                post_rope(mod, kwargs["hidden_states"], proj, norm, *emb)[0])
        return fn

    hooks = []
    for layer in model.model.layers:
        hooks.append(layer.self_attn.register_forward_pre_hook(grab("q"), with_kwargs=True))
        hooks.append(layer.self_attn.register_forward_pre_hook(grab("k"), with_kwargs=True))
    try:
        with torch.inference_mode():
            out = model(input_ids=ids, output_attentions=True, use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
        _restore_attention(model, prev)
    worst = 0.0
    if not out.attentions:
        raise ValueError("the model returned no attention matrices; the eager switch did not take effect, so the "
                         "post-RoPE equivalence cannot be checked")
    if len(out.attentions) != len(model.model.layers):
        raise ValueError(f"{len(out.attentions)} attention matrices for {len(model.model.layers)} layers")
    for layer, attn in enumerate(out.attentions):
        ours = attention_probs(got[(layer, "q")][0], got[(layer, "k")][0], heads_per_group)
        worst = max(worst, check_attention(ours, attn[0], atol))
    return dict(layers=len(out.attentions), tokens=int(ids.shape[1]), max_abs_diff=worst, atol=atol)


# ------------------------------------------------------------------ artifact


def to_cpu_float32(x):
    """Everything this module emits: detached, CPU, float32 - whatever it was given."""
    return torch.as_tensor(x).detach().to(device="cpu", dtype=torch.float32)


def plain(value):
    """Metadata leaves as plain Python, so `torch.load(weights_only=True)` never needs a custom global.

    `torch.__version__` is a `TorchVersion`, a str subclass, and a str subclass pickles as a GLOBAL reference that
    the weights-only unpickler refuses (`GLOBAL torch.torch_version.TorchVersion` is not in its allowlist).  The
    same holds for any other custom object that reached a provenance field.  Every leaf here becomes a plain
    str/int/float/bool/None (or a list/dict of them), which is what the validated loader accepts and what
    `json.dumps` writes without help.
    """
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        return str(value)  # a str subclass, including TorchVersion, becomes exactly str
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    if torch.is_tensor(value):
        return value if value.numel() != 1 else plain(value.item())
    if isinstance(value, dict):
        return {plain(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    item = getattr(value, "item", None)  # numpy scalars and similar
    if callable(item):
        try:
            return plain(item())
        except (TypeError, ValueError):
            pass
    return str(value)  # an unknown object becomes a string, never a pickled class reference


def plain_store(store):
    """The saved dict: tensors kept by identity, every metadata leaf made plain."""
    return {key: (value if torch.is_tensor(value) else plain(value)) for key, value in store.items()}


def metric_store(sigmas, mvs, provenance, kv_heads, head_dim, q_heads, accumulate):
    """The tensors plus the coordinates they live on.  Everything else belongs in output.json."""
    if q_heads % kv_heads:
        raise ValueError(f"{q_heads} query heads over {kv_heads} kv heads is not a GQA grouping")
    groups = q_heads // kv_heads
    sigma = torch.stack([to_cpu_float32(s) for s in sigmas])
    m_v = torch.stack([to_cpu_float32(m) for m in mvs])
    want = (len(sigmas), kv_heads, head_dim, head_dim)
    if tuple(sigma.shape) != want or tuple(m_v.shape) != want:
        raise ValueError(f"Sigma_q {tuple(sigma.shape)} and M_v {tuple(m_v.shape)} must both be {want}")
    check_finite("Sigma_q", sigma)
    check_finite("M_v", m_v)
    # Tr(Sigma_q @ M_v) = E_{delta ~ N(0, Sigma_q)}[delta^T M_v delta] = sum_h E[|W_o_h delta|^2], by the cyclic
    # property of the trace. That identity is all this number is; see the module docstring.
    trace = to_cpu_float32((sigma.double() @ m_v.double()).diagonal(dim1=-2, dim2=-1).sum(-1))
    coords = [dict(layer=layer, kv_head=head, query_heads=[head * groups + j for j in range(groups)],
                   o_proj_group=head, o_proj_columns=[head * groups * head_dim, (head + 1) * groups * head_dim],
                   heads_in_block=groups)
              for layer in range(want[0]) for head in range(kv_heads)]
    dtypes = {"sigma_q": str(sigma.dtype), "m_v": str(m_v.dtype), "trace_mv_sigma": str(trace.dtype)}
    shapes = {"sigma_q": list(sigma.shape), "m_v": list(m_v.shape), "trace_mv_sigma": list(trace.shape)}
    store = dict(sigma_q=sigma, m_v=m_v, trace_mv_sigma=trace.detach(), coords=coords,
                 layers=want[0], kv_heads=kv_heads, head_dim=head_dim, q_heads=q_heads, q_per_group=groups,
                 m_v_semantics=M_V_SEMANTICS, dtypes=dtypes, shapes=shapes, accumulate=dict(accumulate),
                 official_asset=False, provenance=dict(provenance))
    store["sha256"] = {key: tensor_sha256(store[key]) for key in ("sigma_q", "m_v", "trace_mv_sigma")}
    return plain_store(store)


def _check_out_path(outdir):
    """The literal path the controller typed, refused when it cannot be what the controller reads back."""
    raw = str(outdir)
    if not raw.strip():
        raise ValueError("--out is empty: pass the controller cache directory explicitly")
    if "$" in raw or "~" in raw:
        raise ValueError(f"refusing --out {raw!r}: it still holds an unexpanded shell variable or ~, so it would "
                         "create a literal directory instead of the cache directory the controller reads back")
    for part in Path(raw).parts:
        if "assets" in part.lower():
            raise ValueError(f"refusing --out {raw!r}: part {part!r} names an assets path. This is a controller "
                             "cache probe, not an official asset")
    return Path(raw)


def _write_json(path, obj):
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True))
    os.replace(tmp, path)


def verify_artifacts(outdir):
    """Reload metric.pt from its literal path on CPU and check it against output.json; raise if the pair is off.

    This is the check the controller can run on a pulled directory before it believes any number.  A stale manifest,
    a missing metric, an empty file or a hash mismatch is an error, never a silent pass.
    """
    outdir = Path(outdir)
    metric, manifest_path = outdir / "metric.pt", outdir / "output.json"
    if not metric.is_file() or metric.stat().st_size == 0:
        raise ValueError(f"{metric} is missing or empty; there is no artifact to report")
    if not manifest_path.is_file():
        raise ValueError(f"{manifest_path} is missing, so {metric} has no manifest and cannot be reported")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("official_asset") is not False:
        raise ValueError(f"{manifest_path} does not say official_asset: false")
    store = torch.load(metric, map_location="cpu", weights_only=True)
    for key in ("sigma_q", "m_v", "trace_mv_sigma"):
        if key not in store:
            raise ValueError(f"{metric} has no {key}")
        tensor = store[key]
        if tensor.device.type != "cpu" or tensor.dtype != torch.float32:
            raise ValueError(f"{key} loaded as {tensor.dtype} on {tensor.device}, not float32 on cpu")
        digest = tensor_sha256(tensor)
        if store["sha256"].get(key) != digest or manifest["sha256"].get(key) != digest:
            raise ValueError(f"{key} in {metric} does not match the recorded sha256: the pair is stale")
        if list(tensor.shape) != manifest["shapes"].get(key):
            raise ValueError(f"{key} shape {list(tensor.shape)} does not match the manifest")
    digest = file_sha256(metric)
    if manifest["sha256"].get("metric_pt") != digest:
        raise ValueError(f"{metric} is {digest}, the manifest records {manifest['sha256'].get('metric_pt')}: "
                         "stale pair")
    return dict(metric_pt=str(metric), output_json=str(manifest_path), metric_pt_sha256=digest,
                shapes=manifest["shapes"], layers=store["layers"], official_asset=False)


def write_artifacts(store, outdir, resources):
    """Write metric.pt and output.json all-or-nothing, then prove the pair can be reloaded from the literal path.

    Any failure after the first byte lands removes both files, so a failed run cannot leave a metric without a
    manifest, a manifest describing a metric that is gone, or a fresh metric next to a stale manifest.  The metric
    is read back from its own path, on CPU, and its tensor hashes are compared against the store before the
    manifest is written.
    """
    raw = str(outdir)
    outdir = _check_out_path(outdir)
    if not isinstance(resources, dict) or set(resources) != set(REQUIRED_RESOURCES):
        raise ValueError(f"resources must carry exactly {REQUIRED_RESOURCES}, not {resources!r}")
    outdir.mkdir(parents=True, exist_ok=True)
    metric, manifest_path = outdir / "metric.pt", outdir / "output.json"
    tmp = outdir / ".metric.pt.tmp"
    try:
        store = plain_store(store)  # belt: a caller-built store is sanitised too
        torch.save(store, tmp)
        os.replace(tmp, metric)
        reloaded = torch.load(metric, map_location="cpu", weights_only=True)
        for key in ("sigma_q", "m_v", "trace_mv_sigma"):
            if tensor_sha256(reloaded[key]) != store["sha256"][key]:
                raise ValueError(f"{key} did not survive the round trip to {metric}")
        digest = file_sha256(metric)
        tokens = int(store["provenance"].get("tokens", 0)) * int(store["provenance"].get("segments", 0))
        manifest = dict(
            artifact="metric.pt",
            output_dir=raw,
            official_asset=False,
            sha256=dict(store["sha256"], metric_pt=digest),
            dtypes=dict(store["dtypes"]),
            shapes=dict(store["shapes"]),
            input=dict(store["provenance"]),
            domain=dict(kind="public_generic_text", dataset=DATASET, config=DATA_CONFIG, split=DATA_SPLIT,
                        text_column=TEXT_COLUMN, tokens_total=tokens, per_sample_content=False),
            resources=dict(resources),
            notes="Aggregate second moments only: per-layer, per-KV-head query covariance and the output-projection "
                  "Gram of one public generic-text shard. No items, prompts, targets, generations or per-sample "
                  "outputs are stored. These tensors are not a quality metric and not an official asset.")
        _write_json(manifest_path, manifest)
        return dict(metric_pt=str(metric), output_json=str(manifest_path), metric_pt_sha256=digest,
                    manifest=manifest, verified=verify_artifacts(outdir))
    except BaseException:
        for path in (metric, manifest_path, tmp, outdir / ".output.json.tmp"):
            if path.exists():
                path.unlink()
        raise


# ------------------------------------------------------------------ inputs and cost


def check_source(model, revision, dataset, dataset_revision, config, split, data_file, column):
    """Refuse anything but the pinned model and the pinned public WikiText train shard.

    A 40-hex string is not enough: a fork, a fine-tune or another provider would produce q statistics that are not
    this model's, so the name and the commit must both match exactly, and so must the shard.
    """
    problems = []
    if model != MODEL:
        problems.append(f"model must be {MODEL}, not {model!r}: another checkpoint or provider is another protocol")
    for name, value in (("model revision", revision), ("dataset revision", dataset_revision)):
        if not (isinstance(value, str) and len(value) == 40 and all(c in "0123456789abcdef" for c in value)):
            problems.append(f"{name} must be a full 40-character commit, not {value!r}")
    if revision != MODEL_REVISION:
        problems.append(f"model revision must be the pinned {MODEL_REVISION}, not {revision!r}")
    if dataset_revision != DATASET_REVISION:
        problems.append(f"dataset revision must be the pinned {DATASET_REVISION}, not {dataset_revision!r}")
    if dataset != DATASET:
        problems.append(f"dataset must be {DATASET}, not {dataset!r}: this probe reads public generic text only")
    if config != DATA_CONFIG:
        problems.append(f"config must be {DATA_CONFIG}, not {config!r}")
    if split not in ALLOWED_SPLITS:
        problems.append(f"split must be one of {ALLOWED_SPLITS}, not {split!r}: a held-out split is not a source")
    if column != TEXT_COLUMN:
        problems.append(f"column must be {TEXT_COLUMN}, not {column!r}")
    if data_file != DATA_FILE:
        problems.append(f"data file must be {DATA_FILE}, not {data_file!r}")
    for word in FORBIDDEN_IN_PATH:
        if word in data_file.lower():
            problems.append(f"data file {data_file!r} names {word!r}, which is not public generic text")
    if problems:
        raise SystemExit("refusing this source:\n  " + "\n  ".join(problems))


def check_geometry(geo):
    """The pinned model's shape, exactly: 36 layers, 32 query heads, 8 kv heads, head_dim 128."""
    wrong = {key: (geo.get(key), want) for key, want in EXPECTED_GEOMETRY.items() if geo.get(key) != want}
    if wrong:
        raise SystemExit("refusing this model: " + ", ".join(f"{key}={got} (expected {want})"
                                                            for key, (got, want) in wrong.items()) +
                         ". A different shape is a different protocol, not a variant of this probe")
    return geo


def plan(tokens=DEFAULT_TOKENS, segments=DEFAULT_SEGMENTS, gpus=1, model_revision=MODEL_REVISION, cap=SU_CAP):
    """Price the run against the 1 SU proposal bound from stated assumptions; refuse rather than ask for more."""
    if tokens < 1 or segments < 1 or gpus < 1:
        raise SystemExit(f"need positive tokens, segments and gpus, got {tokens}, {segments}, {gpus}")
    total = tokens * segments
    wall = STARTUP_S + total / TOKENS_PER_S + SIGMA_S
    su = gpus * wall / 3600.0 * SU_PER_GPU_HOUR
    minutes = math.ceil(wall / 60.0)  # Slurm --time is whole minutes and rounds up
    allocation = gpus * minutes * 60.0 / 3600.0 * SU_PER_GPU_HOUR
    out = dict(model=MODEL, model_revision=model_revision, dataset=DATASET, dataset_revision=DATASET_REVISION,
               config=DATA_CONFIG, split=DATA_SPLIT, data_file=DATA_FILE, segments=segments, tokens=tokens,
               tokens_total=total, gpus=gpus, wall_bound_s=round(wall, 2), su_bound=round(su, 4),
               time_limit_minutes=minutes, allocation_su=round(allocation, 4), su_cap=cap,
               expected_geometry=dict(EXPECTED_GEOMETRY),
               assumptions=dict(startup_s=STARTUP_S, prefill_tokens_per_s=TOKENS_PER_S, sigma_s=SIGMA_S,
                                su_per_gpu_hour=SU_PER_GPU_HOUR))
    if su > cap or allocation > cap:
        raise SystemExit(f"refusing this plan: {su:.3f} SU of work and {allocation:.3f} SU of allocation against a "
                         f"{cap} SU proposal bound. Shrink --tokens/--segments, or report insufficient budget "
                         "instead of asking for more")
    return out


def wikitext_segments(path, tok, count, tokens, seed, column=TEXT_COLUMN):
    """`count` non-overlapping segments of exactly `tokens` ids from one parquet shard, offsets from `seed`."""
    import pyarrow.parquet as pq

    rng = random.Random(seed)
    buf, segs, hashes = [], [], []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=[column]):
        for row in batch.to_pylist():
            buf.extend(tok(row[column] or "", add_special_tokens=False).input_ids)
            while len(buf) >= tokens + 512:
                del buf[:rng.randrange(512)]
                ids = torch.tensor([buf[:tokens]], dtype=torch.long)
                del buf[:tokens]
                segs.append(ids)
                hashes.append(tensor_sha256(ids.to(torch.int32)))
                if len(segs) == count:
                    return segs, hashes
    raise SystemExit(f"the shard supplied {len(segs)} complete segments of {tokens} tokens, {count} were asked for")


def geometry(model):
    """(layers, q_heads, kv_heads, head_dim, hidden) from the loaded model, with the o_proj contract checked."""
    cfg = model.config
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    q_heads, kv_heads = cfg.num_attention_heads, cfg.num_key_value_heads
    if q_heads % kv_heads:
        raise ValueError(f"{q_heads} query heads are not a multiple of {kv_heads} kv heads")
    wo = model.model.layers[0].self_attn.o_proj.weight
    if tuple(wo.shape) != (cfg.hidden_size, q_heads * head_dim):
        raise ValueError(f"o_proj is {tuple(wo.shape)}, expected {(cfg.hidden_size, q_heads * head_dim)}")
    return dict(layers=len(model.model.layers), q_heads=q_heads, kv_heads=kv_heads, head_dim=head_dim,
                hidden=cfg.hidden_size)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Per-layer, per-KV-head Sigma_q and M_v on public generic text.")
    ap.add_argument("--out", required=True, help="controller cache directory for metric.pt and output.json")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--revision", default=MODEL_REVISION)
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--dataset-revision", default=DATASET_REVISION)
    ap.add_argument("--config", default=DATA_CONFIG)
    ap.add_argument("--split", default=DATA_SPLIT)
    ap.add_argument("--data-file", default=DATA_FILE)
    ap.add_argument("--column", default=TEXT_COLUMN)
    ap.add_argument("--segments", type=int, default=DEFAULT_SEGMENTS)
    ap.add_argument("--tokens", type=int, default=DEFAULT_TOKENS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and the cost bound, write nothing")
    ap.add_argument("--verify-only", action="store_true",
                    help="reload metric.pt and output.json from --out on CPU and check the pair, then exit")
    a = ap.parse_args(argv)
    _check_out_path(a.out)  # a literal $VAR path is refused at plan time, not after a GPU run

    if a.verify_only:
        print(json.dumps(verify_artifacts(a.out)))
        return 0

    check_source(a.model, a.revision, a.dataset, a.dataset_revision, a.config, a.split, a.data_file, a.column)
    priced = plan(tokens=a.tokens, segments=a.segments, model_revision=a.revision)
    if a.dry_run:
        print(json.dumps(priced))
        return 0

    import transformers
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    path = hf_hub_download(a.dataset, a.data_file, repo_type="dataset", revision=a.dataset_revision)
    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    segments, seg_hashes = wikitext_segments(path, tok, a.segments, a.tokens, a.seed, column=a.column)
    model = load_model(a.model, a.revision, a.device)
    geo = check_geometry(geometry(model))
    dev = next(model.parameters()).device

    # Fail closed before any statistic exists: our post-RoPE q/k must reproduce the model's own attention.
    verified = verify_attention(model, segments[0][:, :64].to(dev), geo["q_heads"] // geo["kv_heads"])

    t0 = time.monotonic()
    with torch.inference_mode():
        sigmas, counts = collect(model, lambda ids: model(input_ids=ids.to(dev), use_cache=False),
                                 segments, geo["kv_heads"], geo["head_dim"])
        mvs = [torch.stack([out_gram(layer.self_attn.o_proj.weight, g, geo["head_dim"],
                                      geo["q_heads"] // geo["kv_heads"])
                            for g in range(geo["kv_heads"])]) for layer in model.model.layers]
    compute_s = time.monotonic() - t0

    index = hf_hub_download(a.model, "model.safetensors.index.json", revision=a.revision)
    snapshot = Path(index).parent
    weight_files = [dict(name=p.name, bytes=p.stat().st_size) for p in sorted(snapshot.glob("*.safetensors"))]
    provenance = dict(model=a.model, model_revision=a.revision, dataset=a.dataset,
                      dataset_revision=a.dataset_revision, config=a.config, split=a.split, data_file=a.data_file,
                      output_dir=str(a.out), m_v_semantics=M_V_SEMANTICS,
                      data_file_sha256=file_sha256(path), text_column=a.column, seed=a.seed,
                      segments=a.segments, tokens=a.tokens, segment_sha256=seg_hashes,
                      config_sha256=file_sha256(snapshot / "config.json"), weight_files=weight_files,
                      weights_hashed=False,
                      verification=verified, geometry=geo,
                      accumulate=dict(dtype="float64", chunk_tokens=CHUNK),
                      libraries=dict(torch=str(torch.__version__), transformers=str(transformers.__version__)))
    store = metric_store(sigmas, mvs, provenance=provenance, kv_heads=geo["kv_heads"], head_dim=geo["head_dim"],
                         q_heads=geo["q_heads"], accumulate=dict(dtype="float64", chunk_tokens=CHUNK))
    gpus = torch.cuda.device_count() if dev.type == "cuda" else 0
    wall = time.monotonic() - _T0
    resources = dict(gpu_type=torch.cuda.get_device_name(dev) if gpus else "cpu", gpus=gpus,
                     wall_seconds=round(wall, 2), su=round(gpus * wall / 3600.0 * SU_PER_GPU_HOUR, 4))
    out = write_artifacts(store, a.out, resources=resources)
    print(json.dumps(dict(metric_pt=out["metric_pt"], output_json=out["output_json"],
                          metric_pt_sha256=out["metric_pt_sha256"], shapes=store["shapes"],
                          tokens_per_layer=counts[0] if counts else 0, compute_s=round(compute_s, 2),
                          resources=resources, verification=verified)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
