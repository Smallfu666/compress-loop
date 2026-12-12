"""One public-prefix fidelity smoke for r3b, not a compression-quality evaluation.

The caller supplies an already captured prefix, genuine parent decode and live model. No
parent-preserving stream is replaced by a surrogate: this checks original v10 decompression,
real Arm-A tcoder bytes through disk and safe reload, and the actual kvh decode-mask path.
"""
import hashlib
import json
import time
from pathlib import Path

import torch

import r3b_arms as arms
import r3b_gate_driver as drv


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def _on_device(value, dev):
    if torch.is_tensor(value):
        return value.to(dev)
    if isinstance(value, dict):
        return {key: _on_device(val, dev) for key, val in value.items()}
    if isinstance(value, list):
        return [_on_device(val, dev) for val in value]
    if isinstance(value, tuple):
        return tuple(_on_device(val, dev) for val in value)
    return value


def assert_parent_config(comp, model):
    """Fail early on a changed baseline/predictor/packing path, before fitting measurements."""
    expected = dict(unit="head", keep=0.20, step=(1.6, 1.5), tailstep=0.5,
                    norm=("0", "0"), shrink=0.0, rownorm=False, mult=None,
                    tiers=None, pred=None, pack2=False, lossless_pred=False,
                    ctx_pred=False, int_pred=False, ctx_passes=1, score="kvzap",
                    rnd=0.5, auto_shrink=False, query_window=1)
    bad = {}
    for key, wanted in expected.items():
        got = getattr(comp, key, None)
        if got != wanted:
            bad[key] = (got, wanted)
    if model.training:
        bad["model.training"] = (model.training, False)
    if bad:
        raise ValueError(f"parent base configuration changed: {bad}")


def assert_real_kvh_registration(harness):
    """The local synthetic test's skip is not accepted as a live registration check."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    if "kvh" not in ALL_ATTENTION_FUNCTIONS.valid_keys():
        raise RuntimeError("kvh is not registered after the explicit harness import")
    if ALL_ATTENTION_FUNCTIONS.get("kvh") is not harness.kvh_attention:
        raise RuntimeError("the registered callable is not harness.kvh_attention")


def _equal(actual, expected, layer, kind):
    if tuple(actual.shape) != tuple(expected.shape):
        raise ValueError(f"{kind} shape differs at layer {layer}: {tuple(actual.shape)} != "
                         f"{tuple(expected.shape)}")
    if not torch.equal(actual, expected):
        dif = (actual.float() - expected.float()).abs()
        raise ValueError(f"{kind} differs at layer {layer}; max_abs={float(dif.max()):.9g}, "
                         f"devices={actual.device}/{expected.device}, "
                         f"dtypes={actual.dtype}/{expected.dtype}")


def _archive_contract(archive, path, byte_count):
    path = Path(path)
    payload = {key: value for key, value in archive.items() if key != "bytes"}
    # `bytes` is a report field, not archive input. Serialize exactly as the harness does via
    # BytesIO, then write that same raw payload to disk. Do not assume torch.save(path) has the
    # same size as the benchmark's buffer stream; each route must be counted explicitly.
    import io
    with io.BytesIO() as buf:
        torch.save(payload, buf)
        blob = buf.getvalue()
    if len(blob) != byte_count:
        raise ValueError(f"torch.save buffer size mismatch: {len(blob)} != {byte_count}")
    path.write_bytes(blob)
    size = path.stat().st_size
    if size != byte_count:
        raise ValueError(f"raw on-disk payload size mismatch: on-disk {size}, measured {byte_count}")
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    if loaded["arm"] != "A" or loaded["layers"] != 36 or loaded["heads"] != 8:
        raise ValueError("the on-disk K archive has unexpected arm/layer/head metadata")
    rans = loaded["rans"]
    if rans is None:
        raise ValueError("the 4K public fidelity prefix must exercise a non-empty rANS stream")
    for field in ("freq", "alpha", "used", "states", "words", "esc"):
        if field not in rans:
            raise ValueError(f"missing tcoder field {field}")
    # freq is a concatenation of the used groups' frequency values, not 25 tables.
    # alpha is the per-group logical table map. The stream itself carries the remainder fields.
    if rans["alpha"].numel() != 25 or int(rans["used"].sum()) == 0 or rans["states"].numel() == 0:
        raise ValueError("plain K must have 25 ordered group maps and nonempty rANS state")
    return loaded, dict(serialized_bytes=size, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        logical_group_count=rans["alpha"].numel(),
                        used_groups=int(rans["used"].sum()),
                        frequency_values=rans["freq"].numel(),
                        internal_state_count=rans["states"].numel())


def _mask_probe(harness):
    original = harness.kvh_attention
    seen = []

    def checked(module, query, key, value, attention_mask, **kwargs):
        if harness.ST["mode"] == "decode" and harness.ST["masks"]:
            li = module.layer_idx
            if li not in harness.ST["masks"]:
                raise ValueError(f"kvh missed a validity mask for layer {li}")
            mask = harness.ST["masks"][li]
            hq, hk = query.shape[1], key.shape[1]
            if mask.shape[0] != 1 or mask.shape[1] != hk:
                raise ValueError(f"prefix GQA mask shape {tuple(mask.shape)} versus key {key.shape}")
            if hq % hk:
                raise ValueError(f"query heads {hq} are not a multiple of KV heads {hk}")
            if mask.dtype != torch.bool:
                raise ValueError(f"prefix validity mask dtype is {mask.dtype}")
            if mask.shape[-1] + query.shape[2] != key.shape[2]:
                raise ValueError(f"prefix+current mask length {mask.shape[-1]} != key length {key.shape[2]}")
            seen.append((li, hq // hk))
        return original(module, query, key, value, attention_mask, **kwargs)

    return checked, seen


def run_checks(*, cap, kv, parent_decode, base_assets, model, harness, outdir):
    """Check one captured prefix in place; capture objects themselves are not modified."""
    t0 = time.monotonic()
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    assert_real_kvh_registration(harness)
    L = len(cap["X_sel"])
    if L != 36 or len(kv) != 36 or len(parent_decode) != 36:
        raise ValueError("the one-prefix smoke requires exactly 36 complete parent/capture layers")
    if cap["heads"] != 8 or cap["dim"] != 128 or cap["n"] != 4096:
        raise ValueError("the prefix geometry is not Qwen3-8B 8 KV heads x 128 dimensions x 4096")
    for layer, (key, value) in enumerate(kv):
        if key.shape != (1, 8, 4096, 128) or value.shape != key.shape:
            raise ValueError(f"raw cache shape at layer {layer}: {key.shape}, {value.shape}")
    dev = next(model.parameters()).device
    cap_dev = _on_device(cap, dev)
    assets = _on_device(base_assets, dev)
    # Move the exact frozen normalized coefficients and basis onto the original device. Do not
    # regenerate their eigendecomposition or normalize through archival half-precision mu/s.
    for l, (x, mu, sig) in enumerate(zip(cap_dev["X_sel"], cap_dev["mu"][:, 0],
                                        cap_dev["sigma_q"])):
        if x.dtype != torch.float32 or mu.dtype != torch.float16 or sig.dtype != torch.float32:
            raise ValueError(f"schema/device precision mismatch at layer {l}")
        if tuple(x.shape[-1]) != 128 or tuple(sig.shape) != (128, 128):
            raise ValueError(f"capture geometry mismatch at layer {l}")

    step_a = arms.arm_steps("A", cap_dev, None)
    arch = arms.encode_arm(cap_dev, step_a, kinds=("k",), assets=assets)
    loaded, archive_info = _archive_contract(arch, outdir / "arm-a-k-only.pt", arch["bytes"])
    loaded = _on_device(loaded, dev)
    decoded = arms.decode_arm(loaded, cap_dev, assets=assets, check=True)
    rebuilt_v = arms.rebuild_v(cap_dev)
    for layer, genuine in enumerate(parent_decode):
        _equal(decoded["K"][layer].to(dev), genuine[0].to(dev), layer, "Arm-A K")
        _equal(decoded["valid"][layer].to(dev), genuine[2].to(dev), layer, "prefix validity mask")
        _equal(rebuilt_v[layer].to(dev), genuine[1].to(dev), layer, "reused parent V")

    # Separate diagnostic only: compare two-kind Arm-A against the genuine v10 code. It is never
    # scored as a gate archive or included in K-only payload accounting, and adds no model calls.
    both = arms.encode_arm(cap_dev, step_a, kinds=("k", "v"), assets=assets)
    direct = arms.decode_arm(both, cap_dev, assets=assets, check=True)
    parent_view = arms.v10_decompress_equivalence(both, cap_dev, assets=assets)
    for layer, native in enumerate(parent_view):
        _equal(direct["K"][layer], native[0], layer, "diagnostic two-kind K")
        _equal(direct["V"][layer], native[1], layer, "diagnostic two-kind V")
        _equal(direct["valid"][layer], native[2], layer, "diagnostic two-kind validity")

    ids = cap["ids"].tolist()
    ref_audit, comp_audit = [], []
    ref_before = time.monotonic()
    reference = drv.reference_logps(model, harness, ids, audit=ref_audit)
    ref_seconds = time.monotonic() - ref_before
    wrapped, mask_seen = _mask_probe(harness)
    from transformers.modeling_utils import AttentionInterface
    comp_before = time.monotonic()
    AttentionInterface.register("kvh", wrapped)
    try:
        comp = drv.compressed_kl(model, harness, reference, decoded, rebuilt_v, ids,
                                 audit=comp_audit, return_per_position=True)
    finally:
        AttentionInterface.register("kvh", harness.kvh_attention)
    comp_seconds = time.monotonic() - comp_before
    per_position = comp["per_position"]
    if tuple(per_position.shape) != (128,) or not torch.isfinite(per_position).all():
        raise ValueError("continuation KL is not finite with exactly 128 positions")
    max_prob_error = float((reference.exp().sum(-1) - 1).abs().max())
    if not torch.isfinite(reference).all() or max_prob_error > 1e-4:
        raise ValueError(f"reference log-probability rows invalid, max_sum_error={max_prob_error}")
    expected_input = [ids[4095]] + ids[4096:4223]
    expected_pos = list(range(4096, 4224))
    expected_target = ids[4096:4224]
    for audit in (ref_audit, comp_audit):
        if len(audit) != 128:
            raise ValueError(f"replay audit count {len(audit)} != 128")
        if ([row["input_id"] for row in audit], [row["position_id"] for row in audit],
                [row["target_id"] for row in audit]) != (expected_input, expected_pos, expected_target):
            raise ValueError("recorded replay inputs, positions or targets violate the frozen schedule")
    if len(mask_seen) != 36 * 128:
        raise ValueError(f"kvh checked {len(mask_seen)} compressed decoding calls, expected {36 * 128}")
    if any(group != 4 for _, group in mask_seen):
        raise ValueError("the compressed path did not exercise four query heads per KV head")
    return dict(scope="one-public-prefix-fidelity-smoke", passed=True,
                layers=L, prefix_tokens=4096, continuation_tokens=128,
                parent_fields=dict(normalized_encoder_dtype="float32", archival_mu_s_dtype="float16",
                                   v_source="genuine parent decompression", pred="0", pack2=False),
                archive=archive_info,
                two_kind_v10_decode_bitwise_equal=True,
                exact_K_and_validity_equal_to_parent=True,
                exact_rebuilt_V_equal_to_parent=True,
                continuation=dict(replay_schedule="[prefix_last, cont0, ..., cont126]",
                                  positions=[4096, 4223], target_positions=[4096, 4223],
                                  replay_is_not_strict_factorized_text_NLL=True,
                                  mean_KL=comp["kl"], KL_is_finite=True,
                                  max_log_probability_sum_error=max_prob_error,
                                  gqa_validity_checks=len(mask_seen),
                                  reference_seconds=ref_seconds,
                                  compressed_seconds=comp_seconds,
                                  total_seconds=time.monotonic() - t0),
                device=str(dev), torch_version=str(torch.__version__),
                output_note="fidelity only; no P, ratio, task performance or full FIT/KILL authorization")


def write_smoke_failure(outdir, error):
    """Keep the instrument failure distinct from a proposed algorithm's quality result."""
    path = Path(outdir) / "fidelity-smoke-failure.json"
    _atomic_json(path, dict(scope="one-public-prefix-fidelity-smoke", passed=False,
                            failure_class="instrument-fidelity", error=str(error),
                            not_an_algorithm_verdict=True))
    return path
