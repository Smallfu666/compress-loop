import argparse
import hashlib
import io
import os
from pathlib import Path

import pyarrow.parquet as parquet
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

import harness
from notes.closed_loop.diagnose import fingerprint
from notes.context_ar2.run import panel, record
from notes.lag_pq import (affine, anchor, attention, channel, codec, depth_key, distant, distill, entropy, feedback, joint, lift, moments, neighbors,
                          pairing, pq, predictor, probe, projected, radial, rates, recall, reflect, repairs, reread, response, separation,
                          mass, novelty, omitted_side, route_var, row_kl, side, subspace, support, ternary, v_factor, value, value_key)
from notes.latent_residual.conditional import layout, load_frozen
from solutions import identity
from solutions.latent_residual import _rotate, _tree

CALIBRATED_VARIANTS = (*pairing.PROFILES, *response.PROFILES, *rates.VALUE_FITS, *rates.VALUE_RANS,
                       *distill.PROFILES, *rates.LEVELS, *rates.BANDS, *repairs.PROFILES, *affine.PROFILES,
                       *neighbors.PROFILES, *recall.PROFILES, *reread.PROFILES)


@torch.enable_grad()
def check_center_v():
    ids = torch.arange(192) + 10
    ids[0], ids[2], ids[128] = 7, 7, 7
    ids[1] = 65543
    assert codec.labels(ids)[0] == codec.labels(ids)[1]
    order, sizes = layout(ids, 1)
    x = torch.ones(1, 8, 193, 128, device="cuda", dtype=torch.bfloat16)
    x[:, :, 3] = 5
    x[:, :, 129] = 100
    cache = [(x, x)]
    stats = {}
    centered = channel.centered_values(cache, order, sizes, stats)
    assert stats["singletons"] == 126 and stats["repeated_groups"] == 1
    kinds = channel.PROFILES["copy_both"]
    assert channel.apply(cache, None, kinds, centered=centered) is cache
    code = channel.pack(torch.full((1, 2, 8, 128), .1))
    point = channel.offsets(code.cuda()).requires_grad_()
    k, v = channel.transform(cache, point, kinds, centered=centered)[0]
    replay = channel.centered_values(cache, order, sizes)
    a, b = channel.apply(cache, code, kinds, centered=replay)[0]
    expected = x.clone()
    expected[:, :, 1], expected[:, :, 3] = .8, 5.2
    assert torch.equal(v, expected) and torch.equal(b, v)
    assert torch.equal(a, k) and torch.equal(k, channel.apply(cache, code, kinds)[0][0])
    grad, = torch.autograd.grad(v[:, :, 1].sum(), point)
    assert (grad[:, 1] == -2).all()
    for perm, lengths in ((order * 0, sizes), (order, sizes[:-1]), (order, sizes * 0)):
        try:
            channel.centered_values(cache, perm, lengths)
        except ValueError:
            continue
        raise AssertionError("accepted a malformed token layout")


def prefill(model, ids, window=64):
    harness.ST.update(mode="prefill", W=window, queries={})
    cache = DynamicCache()
    model(input_ids=ids[None], past_key_values=cache, use_cache=True, logits_to_keep=1)
    return [(layer.keys, layer.values) for layer in cache.layers]


def flat(codes):
    return torch.cat([part for k, v, _ in codes for part in (k, v)], 1)


def windows(tok):
    source = Path(harness.DATA) / "wikitext-2-raw-v1/train-00000-of-00001.parquet"
    text = "\n".join(parquet.read_table(source, columns=["text"])["text"].to_pylist()[:4000])
    ids = tok(text, add_special_tokens=False, return_tensors="pt", truncation=True, max_length=28672).input_ids[0].cuda()
    return ids.split((8192, 8192, 8192, 4096))


def chat_reference(model, tok, first):
    messages = [{"role": "user", "content": tok.decode(first[:256].tolist())}]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids[0].cuda()
    kv = prefill(model, ids)
    sink = torch.stack([t[0, :, 0] for pair in kv for t in pair]).cpu().contiguous()
    assert sink.shape == (72, 8, 128) and sink.dtype == torch.bfloat16
    return sink


def train(frozen, model, tok, out):
    a, b, c, check = windows(tok)
    base = frozen.Base(None, None)
    embed = codec.dictionary(a[1:], flat(base.analyze(prefill(model, a))))
    reg = codec.fit(b[1:], flat(base.analyze(prefill(model, b))), embed)
    assert torch.isfinite(reg).all()
    order, sizes = layout(c[1:], 1)
    _, plan = _tree(order.tolist(), sizes.tolist(), "cuda")
    h = codec.design(codec.labels(c[1:]), embed) @ reg.cuda().float()
    books = pq.train(codec.center(base.analyze(prefill(model, c)), h, plan))
    torch.save((embed, reg, books), out / "params.pt")
    return check


def train_books(frozen, model, ids, params, sink, out):
    embedding, regression, books = torch.load(params, weights_only=True)
    base = frozen.Base(None, None)
    cache = prefill(model, ids)
    queries = [harness.ST["queries"][i] for i in range(len(cache))]
    first = torch.stack([x[0, :, 0] for pair in cache for x in pair]).cpu()
    saved = first.nbytes - anchor.pack(first, sink).nbytes
    order, sizes = layout(ids[1:], 1)
    _, plan = _tree(order.tolist(), sizes.tolist(), "cuda")
    h = codec.design(codec.labels(ids[1:]), embedding) @ regression.cuda().float()
    codes = codec.center(base.analyze(cache), h, plan)
    k = torch.stack([x for x, _, _ in codes], 1)
    ids_pq, scale, _, _ = pq._keys(k, *books[:2])
    old = pq._decode_keys(ids_pq, scale, books)
    received = rates.key_packet(codes, base.blocks, queries, "calibrated", saved=saved)[0]
    old_v = pq._innovations(codes, old)
    new_v = pq._innovations(codes, received)
    record("conditioning", mean_square_shift=float((old_v - new_v).square().mean()))
    for name, residual in (("pq_seed", old_v), ("matched", new_v)):
        torch.manual_seed(292)
        _, _, book = pq._values(residual, None)
        assert book.shape == books[2].shape and book.dtype == torch.float16 and torch.isfinite(book).all()
        path = out / name / "params.pt"
        path.parent.mkdir(parents=True)
        torch.save((embedding, regression, (*books[:2], book)), path)
        assert path.stat().st_size == params.stat().st_size
        record("book_fit", arm=name, size=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def train_neighbors(model, chunks, frozen, build, params, out):
    base = build(torch.load(params, weights_only=True))
    features, errors = [], []
    for ids in chunks:
        kv = prefill(model, ids)
        queries = [harness.ST["queries"][i] for i in range(len(kv))]
        packet = base.compress(kv, queries, {"input_ids": ids[None]})
        decoded = base._restore(packet)
        features.append(predictor.features(base, decoded))
        errors.append(value.error(frozen, base.blocks, kv, decoded))
        del kv, decoded, packet
    for name in neighbors.PROFILES:
        torch.manual_seed(307)
        asset, stats = predictor.fit([neighbors.lift(name, x) for x in features], errors)
        path = out / (name + ".pt")
        torch.save(asset, path)
        record("neighbor_fit", arm=name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
               size=path.stat().st_size, **stats)


def train_value(frozen, model, chunks, params, sink, path, learner):
    build = codec.factory(frozen, rate="anchor", reference=sink)
    enc, dec = (build(torch.load(params, weights_only=True)) for _ in range(2))
    errors, keys, stats = [], [], []
    for ids in chunks:
        kv = prefill(model, ids)
        queries = [harness.ST["queries"][i] for i in range(len(kv))]
        packet = enc.compress(kv, queries, {"input_ids": ids[None]})
        decoded = dec.decompress(packet)
        if learner is projected:
            stats.append(projected.statistics(model, kv, decoded, queries))
        else:
            errors.append(value.error(frozen, enc.blocks, kv, decoded))
            if learner is predictor:
                stats.append(predictor.features(dec, decoded))
            else:
                keys.append(ids[1:].short())
        del kv, packet, decoded
    if learner is predictor:
        asset, info = predictor.fit(stats, errors)
    elif learner is projected:
        asset, info = projected.fit(stats)
        info["rank"] = max(projected.WIDTH.values())
    else:
        asset, energy = value.fit(torch.cat(errors), torch.cat(keys))
        info = dict(energy=energy, classes=len(asset[1]), rank=value.RANK)
    torch.save(asset, path)
    record("value_fit", **info,
           size=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def check_boundary(model, ids, kv, decoded, stats):
    n = len(ids)
    pos = recall._gap_positions(n, model.config.max_position_embeddings, ids.device)
    assert pos.tolist() == [list(range(n, n + 64))] and stats["history"] == n
    assert recall._gap_positions(192, 256, ids.device) is None
    assert recall._gap_positions(193, 256, ids.device) is None
    assert recall._gap_positions(193, 257, ids.device).tolist() == [list(range(193, 257))]
    original = fingerprint(kv), fingerprint(decoded)
    views = []
    for tokens, field in zip(recall._probes(ids[None]), ("old_fit", "old_check"), strict=True):
        targets = []
        for source in (kv, decoded):
            cut, shifted, intact = [
                recall._read(distill._log_probs(model, source, tokens, **kwargs)[0], tokens)
                for kwargs in ({}, {"position_ids": pos}, {"append_positions": pos})]
            for length, expected in ((n - 64, cut), (n, intact)):
                cache = DynamicCache()
                for i, (k, v) in enumerate(source):
                    cache.update(k[:, :, :length].contiguous(), v[:, :, :length].contiguous(), i)
                logits = model(input_ids=tokens, past_key_values=cache, use_cache=True, logits_to_keep=64,
                               position_ids=torch.arange(length, length + 64, device=ids.device)[None]).logits
                assert torch.equal(expected, recall._read(logits.float().log_softmax(-1), tokens))
                assert all(layer.keys.size(2) == layer.values.size(2) == length + 64 for layer in cache.layers)
            targets.append(torch.stack((cut, shifted, intact)))
        teacher, student = targets
        losses = [float(recall._loss(a, b)) for a, b in zip(teacher, student, strict=True)]
        assert losses[-1] == stats[field]
        deltas = [(x[1:] - x[:-1]).abs().amax(dim=(1, 2)).tolist() for x in targets]
        assert all(0 < d < float("inf") for pair in deltas for d in pair)
        views.append(dict(losses=losses, teacher_delta=deltas[0], student_delta=deltas[1]))
    assert original == (fingerprint(kv), fingerprint(decoded))
    record("intact_boundary_checks", passed=True, histories=[n - 64, n - 64, n], views=views)


def diagnostic(model, ids, encoder, decoder, out, name="pq", *, measure_output=False, measure_values=None,
               compare_v_symbols=False, compare_repack=True, aligned_decoder=None, control_grids=None):
    kv = prefill(model, ids, getattr(encoder, "query_window", 64))
    order, sizes = layout(ids[1:], 1)
    roots, plan = _tree(order.tolist(), sizes.tolist(), "cuda")
    detail = torch.ones(len(order), device="cuda", dtype=torch.bool)
    detail[roots] = False
    x = flat(encoder.analyze(kv))
    a = codec.design(codec.labels(ids[1:]), encoder.embedding)
    beta = encoder.regression.cuda().float()
    token_only = a[:, :64] @ beta[:64] + beta[-1]
    raw = x.clone()
    centered = x - token_only
    lagged = x - a @ beta
    for z in (raw, centered, lagged):
        _rotate(z, plan)
    torch.testing.assert_close(raw[detail], centered[detail], rtol=1e-4, atol=1e-3)
    energy = lagged[detail].square().sum() / raw[detail].square().sum()
    buf = io.BytesIO()
    queries = [harness.ST["queries"][i] for i in range(len(kv))]
    info = {"input_ids": ids[None]}
    if name in ("causal_query", "paired_secant", "depth_path"):
        info["check_symbols"] = True
    packet = encoder.compress(kv, queries, info)
    if name in ("intact_boundary", "fractional_carry"):
        decoded = aligned_decoder.decompress((packet[0], None))
        if name == "intact_boundary":
            check_boundary(model, ids, kv, decoded, encoder.last_stats)
        else:
            recall.check_fractional()
            record("fractional_carry_checks", passed=True)
        for pair, trial in zip(decoded, aligned_decoder.decompress(packet[:2]), strict=True):
            for old, new in zip(pair, trial, strict=True):
                assert torch.equal(old[:, :, :1], new[:, :, :1]) and torch.equal(old[:, :, -64:], new[:, :, -64:])
        del decoded
    if name == "source_null":
        from notes.lag_pq import source_null
        decoded = aligned_decoder.decompress((packet[0], None))
        changes = source_null.measure(model, kv, decoded, recall._probes(ids[None])[0], control_grids,
                                      encoder.audit_grids)
        record("source_response", **changes)
        del decoded
    changed_step = ((name in ("consensus_fit", "sparse_fit") and encoder.last_stats["rescued"]) or
                    (name == "greedy_regret" and encoder.last_stats["switched"]))
    tail_preserved = name in (*distill.PROFILES, *repairs.PROFILES, *affine.PROFILES, *recall.PROFILES)
    if name in response.PROFILES or tail_preserved:
        if name in recall.PROFILES:
            parent = "step_balanced" if name in recall.DISTANT else "band_repack"
            if name in ("ternary_v", "support_k", "value_key", "depth_key", "route_var", *omitted_side.PROFILES, "row_kl", "gradient_response", "suffix_residual", "live_shift", "active_v", "temporal_dct", "key_procrustes", "layer_zero_key", "pair_detail", "cue_contrast", "shared_adapter", "crossfit_values", "continuation_mass", "probit_transport", "copy_margin", "lexical_v0", "query_basis", "zero_jacobian", "causal_query", "paired_secant", "depth_path", "joint_selection", "projected_value", "deadzone_v", "suffix_pair", "quartet_match", "copy_gradient", "joint_kl", "mass_k",
                        "prefix_split", "span_huber", "round_fit", "angle_pair", "four_detail", "lag_contrast", "root_pair", "cue_fit", "gap_fit", "block_fit", "zero_sum", "write_distill", "branch_distill", "decision_projection", "minimax_fit", "cross_step", "paired_value_gain", "source_null", "gate_contrast", "spatial_gate", "path_filter", "center_v", "nested_key", "conditional_key", "two_symbol", "key_swap",
                        "co_read", "dq_v", "v_pair", "shared_side", "predictor_flip", "joint_mask", "masked_table", "mixed_side", "trellis_side", "v_factor", "novelty_contrast", "gram_gain", "reflect_k", "conditional_grid", "subspace_exchange", "parseval_k", "key_pulses", "walsh_v", "sparse_lift"):
                parent = "aligned_pair"
            event = "recall"
        elif name in affine.PROFILES:
            parent, event = "band_repack", "affine"
        elif name in repairs.PROFILES:
            parent, event = "band_repack", "repair"
        elif name in distill.PROFILES:
            parent, event = "centroid34", "distill"
        else:
            parent, event = "calibrated", "response"
        base = io.BytesIO()
        previous = out.parent / parent / "wire.pt"
        if name in ("span_huber", "round_fit", "cue_fit", "gap_fit", "block_fit", "zero_sum", "write_distill", "branch_distill", "decision_projection", "minimax_fit", "cross_step", "paired_value_gain", "source_null", "gate_contrast", "spatial_gate", "path_filter", "center_v"):
            old_body, _ = torch.load(previous, weights_only=True)
            torch.save(old_body, base)
            assert hashlib.sha256(base.getbuffer()).hexdigest() == encoder.last_stats["body_sha256"]
        elif name in ("v_factor", "novelty_contrast"):
            (old, _), _ = torch.load(previous, weights_only=True)
            main = packet[0][0]
            extra = main[3][4]
            plain = (*main[:3], (*main[3][:4], extra[:4]))
            torch.testing.assert_close(plain, old, atol=0, rtol=0)
            assert (len(extra) == 5) == bool(encoder.last_stats["factor_rank"])
            if len(extra) == 5:
                z = rates.decode(main[3][3], extra[:4], None, len(ids) - 1)
                keys = z.view(-1, 2, 1536)[:, :, :1024].clone()
                coarse = z.view(-1, 2, 1536)[:, :, 1024:].clone()
                if name == "novelty_contrast":
                    order, sizes = main[3][1:3]
                    _, levels = _tree(order.tolist(), sizes.tolist(), "cuda")
                    novelty.apply(z, extra[4], extra[0], order, sizes, levels + pairing.aligned(levels, "aligned_pair"))
                else:
                    v_factor.apply(z, extra[4], extra[0])
                assert torch.equal(keys, z.view(-1, 2, 1536)[:, :, :1024])
                changed = (coarse != z.view(-1, 2, 1536)[:, :, 1024:]).flatten(1).any(1)
                assert int(changed.sum()) == encoder.last_stats["changed_rows"] > 0
            record(event, arm=name, identical_main=True, **encoder.last_stats)
        elif name in ("predictor_flip", "joint_mask"):
            old, _ = torch.load(previous, weights_only=True)
            torch.save(old, base)
            assert hashlib.sha256(base.getbuffer()).hexdigest() == encoder.last_stats["original_sha256"]
            main, (mask, rows, levels) = packet[0]
            torch.testing.assert_close(main, old[0], atol=0, rtol=0)
            assert torch.equal(levels, old[1][2]) and rows.shape == old[1][1].shape
            original, selected = (side._mask(t, len(ids) - 1) for t in (old[1][0], mask))
            assert torch.equal(original.sum(1), selected.sum(1))
            assert int((original != selected).any(1).sum()) == encoder.last_stats["changed_rows"]
            encoder.last_stats["identical_main"] = True
        elif name == "masked_table":
            old, _ = torch.load(previous, weights_only=True)
            torch.save(old, base)
            assert hashlib.sha256(base.getbuffer()).hexdigest() == encoder.last_stats["original_sha256"]
            main, (mask, rows, levels) = packet[0]
            torch.testing.assert_close(main, old[0], atol=0, rtol=0)
            assert torch.equal(mask, old[1][0]) and torch.equal(rows, old[1][1])
            assert int((levels != old[1][2]).sum()) == encoder.last_stats["table_cells"]
        elif name in ("trellis_side", "mixed_side"):
            old, _ = torch.load(previous, weights_only=True)
            torch.save(old, base)
            assert hashlib.sha256(base.getbuffer()).hexdigest() == encoder.last_stats["original_sha256"]
            new, wire = packet[0]
            torch.testing.assert_close(old[0], new, atol=0, rtol=0)
            if name == "mixed_side":
                assert (len(wire) == 4) == bool(encoder.last_stats["binary_groups"])
                assert torch.equal(wire[2], old[1][2])
            else:
                assert (len(wire) == 2) == encoder.last_stats["trellis"]
            record(event, arm=name, identical_main=True, **encoder.last_stats)
        elif name == "shared_side":
            old, _ = torch.load(previous, weights_only=True)
            torch.save(old, base)
            assert hashlib.sha256(base.getbuffer()).hexdigest() == encoder.last_stats["original_sha256"]
            new, wire = packet[0]
            torch.testing.assert_close(old[0], new, atol=0, rtol=0)
            assert torch.equal(old[1][0], wire[0]) and torch.equal(old[1][2], wire[2])
            assert (len(wire) == 4) == (encoder.last_stats["shared"] > 0)
            record(event, arm=name, identical_main=True, same_groups=True, **encoder.last_stats)
        elif name in ("suffix_pair", "quartet_match"):
            (main, _), _ = torch.load(previous, weights_only=True)
            new = packet[0][0]
            torch.testing.assert_close(main[:3], new[:3], atol=0, rtol=0)
            old_keys, old_order, old_sizes = main[3][:3]
            keys, order, sizes = new[3][:3]
            assert torch.equal(keys, old_keys) and torch.equal(sizes, old_sizes)
            assert order.dtype == old_order.dtype
            if name == "quartet_match":
                assert torch.equal(main[3][4][1], new[3][4][1]) and main[3][4][3] == new[3][4][3]
                assert torch.equal(order, old_order) == (encoder.last_stats["switched"] == 0)
                old_extra = pairing.aligned(plan, "aligned_pair")
                new_extra = pairing.aligned(_tree(order.tolist(), sizes.tolist(), "cuda")[1], "aligned_pair")
                torch.testing.assert_close(old_extra, new_extra, atol=0, rtol=0)
            else:
                assert not torch.equal(order, old_order)
            assert torch.equal(ids[1:][order.long()], ids[1:][old_order.long()])
        elif name in ("copy_gradient", "prefix_split", "angle_pair", "four_detail", "lag_contrast", "root_pair", "nested_key", "conditional_key", "two_symbol", "key_swap", "gram_gain", "reflect_k", "conditional_grid", "subspace_exchange", "parseval_k", "key_pulses"):
            (main, _), _ = torch.load(previous, weights_only=True)
            new = packet[0][0]
            torch.testing.assert_close(main[:3], new[:3], atol=0, rtol=0)
            keys, order, sizes = new[3][:3]
            if name == "angle_pair":
                order, angles = order
                assert angles.nbytes == encoder.last_stats["angle_bytes"]
            torch.testing.assert_close(main[3][:3], (keys, order, sizes), atol=0, rtol=0)
            old_weights, weights = main[3][4][1], new[3][4][1]
            assert weights.shape == (2048,) and weights.dtype == torch.float16
            if name in ("subspace_exchange", "parseval_k"):
                assert torch.equal(old_weights, weights)
                delta = new[3][4][3]
                if encoder.last_stats["exchange_bytes"]:
                    assert delta[1].nbytes == encoder.last_stats["exchange_bytes"]
                else:
                    torch.testing.assert_close(main, new, atol=0, rtol=0)
                record(event, arm=name, identical_layout=True, **encoder.last_stats)
            elif name == "key_pulses":
                assert torch.equal(old_weights, weights)
                old, step = main[3][4][2:]
                stream, delta = new[3][4][2:]
                torch.testing.assert_close(old, stream, atol=0, rtol=0)
                assert step == encoder.last_stats["k_step"]
                if encoder.last_stats["pulse_changes"]:
                    assert delta[0] == step
                    a = entropy.decode(old, step, len(ids) - 1)
                    b = rates.pulses.decode(stream, delta, len(ids) - 1)
                    assert torch.equal(a[a != 0], b[a != 0])
                    assert int((a != b).sum()) == encoder.last_stats["pulse_changes"]
                else:
                    torch.testing.assert_close(main, new, atol=0, rtol=0)
                record(event, arm=name, identical_layout=True, **encoder.last_stats)
            elif name == "conditional_grid":
                assert torch.equal(old_weights, weights)
                old, step = main[3][4][2:]
                stream, delta = new[3][4][2:]
                assert step == encoder.last_stats["k_step"]
                if encoder.last_stats["grid_changes"]:
                    assert delta[0] == step
                    a = entropy.decode(old, 1., len(ids) - 1)
                    b = entropy.decode(stream, 1., len(ids) - 1)
                    assert torch.equal(a[:, :1024], b[:, :1024])
                    assert ((b == a) | (b == a - a.sign())).all()
                    assert int((b != a).sum()) == encoder.last_stats["grid_changes"]
                else:
                    torch.testing.assert_close(main, new, atol=0, rtol=0)
                record(event, arm=name, identical_layout=True, **encoder.last_stats)
            elif name == "reflect_k":
                assert torch.equal(old_weights, weights)
                delta = new[3][4][3]
                active = encoder.last_stats["reflect_blocks"]
                assert isinstance(delta, tuple) == bool(active)
                if active:
                    assert delta[1].shape == (active, 65)
                    assert delta[1].nbytes == encoder.last_stats["reflect_bytes"]
                else:
                    torch.testing.assert_close(main, new, atol=0, rtol=0)
                record(event, arm=name, identical_layout=True, **encoder.last_stats)
            elif name == "nested_key":
                from notes.lag_pq import nested_key
                nested_key.verify(main[3][4], new[3][4], len(ids) - 1, encoder.last_stats)
            elif name == "conditional_key":
                assert torch.equal(old_weights, weights)
                old, step = main[3][4][2:]
                stream, delta = new[3][4][2:]
                assert step == delta and stream.keys() == old.keys()
                if "bands" in old:
                    assert torch.equal(old["bands"], stream["bands"])
                a, b = (entropy.decode(p, 1., len(ids) - 1) for p in (old, stream))
                assert torch.equal(a[:, ::2], b[:, ::2])
                assert int((a != b).sum()) == encoder.last_stats["cond_used"]
            elif name == "two_symbol":
                from notes.lag_pq import two_symbol
                assert torch.equal(old_weights, weights)
                two_symbol.verify(main[3], new[3], len(ids) - 1, encoder.last_stats)
            elif name == "gram_gain":
                torch.testing.assert_close(main[3][4][2:], new[3][4][2:], atol=0, rtol=0)
                assert int((old_weights != weights).sum()) == sum(b[3] for b in encoder.last_stats["gram_blocks"])
                assert ((old_weights.float() / weights - 1).abs() <= 1/16 + .001).all()
            elif name in ("prefix_split", "angle_pair", "four_detail", "lag_contrast", "root_pair", "key_swap"):
                assert torch.equal(old_weights, weights)
                if name == "key_swap":
                    old, step = main[3][4][2:]
                    current, new_step = new[3][4][2:]
                    assert step == new_step and entropy.size(current) <= entropy.size(old)
                    assert ("bands" in old) == ("bands" in current)
                    if "bands" in old:
                        assert torch.equal(old["bands"], current["bands"])
                    a, b = (entropy.decode(p, 1., len(ids) - 1) for p in (old, current))
                    assert torch.equal(a.view(-1, 8).sort().values, b.view(-1, 8).sort().values)
                    assert int((a != b).sum()) == 2 * encoder.last_stats["swap_used"]
                if name == "lag_contrast":
                    encoder.last_stats["matched"] = codec.lag_contrast.diagnostic(
                        lagged, order, sizes, plan, encoder.cross, main[3][4])
                if name in ("angle_pair", "four_detail", "lag_contrast", "root_pair"):
                    record(event, arm=name, identical_layout=True, **encoder.last_stats)
            else:
                assert not torch.equal(old_weights, weights) and encoder.last_stats["copy_changed"] > 0
        elif name in ("deadzone_v", "co_read", "dq_v", "v_pair", "walsh_v", "sparse_lift"):
            (main, _), _ = torch.load(previous, weights_only=True)
            new = packet[0][0]
            torch.testing.assert_close(main[:3], new[:3], atol=0, rtol=0)
            torch.testing.assert_close(main[3][:3], new[3][:3], atol=0, rtol=0)
            torch.testing.assert_close(main[3][4][1:], new[3][4][1:], atol=0, rtol=0)
            if name == "sparse_lift":
                scale = new[3][4][0]
                assert isinstance(scale, tuple) == bool(encoder.last_stats["lift_edges"])
                if isinstance(scale, tuple):
                    step, idx, slope = scale
                    assert idx.nbytes + slope.nbytes == encoder.last_stats["lift_bytes"]
                    assert int(slope.count_nonzero()) == encoder.last_stats["lift_edges"]
                    weights, keys, delta = new[3][4][1:]
                    x = entropy.decode(keys, delta, len(ids) - 1) / weights.cuda()
                    coarse = entropy.decode(new[3][3], step, len(ids) - 1, width=1024)
                    expected = coarse + lift.predict(x, idx, slope)
                    actual = rates.decode(new[3][3], new[3][4], None, len(ids) - 1, sparse_lift=True)
                    assert torch.equal(actual.view(len(x), 2, 1536)[:, :, 1024:].flatten(1), expected)
                else:
                    torch.testing.assert_close(main, new, atol=0, rtol=0)
            elif name == "walsh_v":
                torch.testing.assert_close(main[3][3], new[3][3], atol=0, rtol=0)
                step, code = new[3][4][0]
                assert main[3][4][0] == step and code.nbytes == encoder.last_stats["walsh_bytes"]
                coarse = entropy.decode(main[3][3], step, len(ids) - 1, width=1024)
                updated = entropy.decode(new[3][3], (step, code), len(ids) - 1, width=1024, walsh_v=True)
                assert torch.equal(coarse[coarse != 0], updated[coarse != 0])
                assert int((coarse != updated).view(-1, 512).any(1).sum()) == encoder.last_stats["walsh_blocks"] > 0
            elif name == "co_read":
                from notes.lag_pq import co_read
                co_read.verify(main[3], new[3], len(ids) - 1, encoder.last_stats)
            elif name == "dq_v":
                from notes.lag_pq import dq_v
                dq_v.verify(main[3], new[3], len(ids) - 1, encoder.last_stats)
            elif name == "v_pair":
                assert encoder.last_stats["v_pairs"] > 0 and isinstance(new[3][4][0], tuple)
                old_k, new_k = (entropy.decode(p[3][4][2], p[3][4][3], len(ids) - 1) for p in (main, new))
                assert torch.equal(old_k, new_k)
            else:
                assert encoder.last_stats["v_suppressed"] > 0
                assert main[3][4][0] != new[3][4][0]
            record(event, arm=name, identical_keys=True, **encoder.last_stats)
        elif name in (*recall.ROOT, *recall.INFORMATION, *recall.SURPRISE, *recall.FAR, *pairing.ALIGNED):
            main, _ = torch.load(previous, weights_only=True)
            new = packet[0][0]
            assert new[:2] == main[:2] and torch.equal(new[2], main[2])
            layout_fields = list(new[3][:3])
            if name in recall.SURPRISE:
                layout_fields[1], flags = codec._unflag(layout_fields[1])
                assert int(flags.sum()) == encoder.last_stats["protected"]
                new = (*new[:3], (*layout_fields, *new[3][3:]))
            for old, current in zip(main[3][:3], layout_fields, strict=True):
                assert torch.equal(old, current)
            if name in recall.FAR:
                old, current = main[3][4], new[3][4]
                assert encoder.last_stats["far_changed"] > 0
                if name == "key_plane":
                    assert torch.equal(old[1], current[1]) and old[3] == current[3]
                    coarse = dict(current[2])
                    plane = coarse.pop("plane")
                    assert plane.nbytes == encoder.last_stats["plane_bytes"] > 256
                    torch.testing.assert_close(old[2], coarse, atol=0, rtol=0)
                elif name == "far_v":
                    assert torch.equal(old[1], current[1][:2048])
                    torch.testing.assert_close(old[2:], current[2:], atol=0, rtol=0)
                    assert current[1].numel() == 3072
                else:
                    assert current[1].numel() == 2048 and not torch.equal(old[1], current[1])
            original = io.BytesIO()
            torch.save(main, original)
            torch.save(new, base)
            changed = original.getvalue() != base.getvalue()
            assert changed or encoder.last_stats.get("protected") == 0 or encoder.last_stats.get("aligned_rotations") == 0
            record(event, arm=name, identical_layout=True, changed_main=changed, **encoder.last_stats)
        elif name == "row_kl":
            torch.save(packet[:2], base)
            assert base.getvalue() == previous.read_bytes()
            count = encoder.last_stats["row_count"]
            assert len(packet) == (3 if count else 2)
            selected = sorted(packet[2][0].tolist()) if count else []
            assert len(selected) == count
        elif name in ("energy_key", "joint_output", "zero_innovation"):
            parent = "omitted_side"
            torch.save(packet[:3], base)
            assert base.getvalue() == (out.parent / parent / "wire.pt").read_bytes()
            field = {"joint_output": "output_layers", "energy_key": "energy_heads", "zero_innovation": "zero_blocks"}[name]
            assert (len(packet) == 4) == bool(encoder.last_stats[field])
        elif name in ("rank_transfer", "key_envelope"):
            parent = "omitted_side"
            assert hashlib.sha256((out.parent / parent / "wire.pt").read_bytes()).hexdigest() == encoder.last_stats["first_sha256"]
        elif name == "flank_side":
            parent = "omitted_side"
            torch.save(packet[:3], base)
            assert base.getvalue() == (out.parent / parent / "wire.pt").read_bytes()
            count = encoder.last_stats["flank_rows"]
            assert len(packet) == len(torch.load(out.parent / parent / "wire.pt", weights_only=True)) + bool(count)
            selected = sorted((packet[3][0] // 4 + 1).tolist()) if count else []
            assert len(selected) == count
        elif name in omitted_side.PROFILES:
            if name in ("source_credit", "intact_boundary", "fractional_carry"):
                _, code = torch.load(previous, weights_only=True)
                changed_step = ((code is None) != (packet[1] is None) or
                                (code is not None and not torch.equal(code, packet[1])))
            if changed_step:
                original, code = torch.load(previous, weights_only=True)
                if name in ("consensus_fit", "sparse_fit"):
                    assert code is None
                elif name not in ("source_credit", "intact_boundary", "fractional_carry"):
                    assert code is not None and not torch.equal(code, packet[1])
                torch.save(original, base)
                assert hashlib.sha256(base.getbuffer()).hexdigest() == encoder.last_stats["body_sha256"]
            else:
                torch.save(packet[:2], base)
                assert base.getvalue() == previous.read_bytes()
            count = encoder.last_stats["readout_rows" if name == "centered_readout" else "side_rows"]
            assert len(packet) == (3 if count else 2)
            stride = 8 if name == "paired_side" else 4
            if name == "residual_byte" and encoder.last_stats["refined"]:
                selection = side._mask(packet[2][0], len(ids) - 65)
                assert selection.sum().item() == count
                selected = (selection.any(1).nonzero().flatten() + 1).tolist()
            elif name == "disjoint_side" and encoder.last_stats["extras"]:
                selection = side._mask(packet[2][0], len(ids) - 65)
                assert selection.sum().item() == count + encoder.last_stats["extras"]
                selected = (selection.any(1).nonzero().flatten() + 1).tolist()
                count += encoder.last_stats["fresh"]
            else:
                selected = sorted((packet[2][0] // stride + 1).tolist()) if count else []
            if count and name == "paired_side":
                assert int((packet[2][0] % 2).sum()) == encoder.last_stats["side_paired"]
            assert len(selected) == count
        elif name in ("suffix_residual", "live_shift", "active_v", "temporal_dct", "key_procrustes", "layer_zero_key", "pair_detail", "cue_contrast", "shared_adapter", "crossfit_values", "continuation_mass", "probit_transport", "copy_margin", "lexical_v0", "query_basis", "zero_jacobian", "causal_query", "paired_secant", "depth_path", "joint_selection", "projected_value"):
            torch.save(packet[:2], base)
            assert base.getvalue() == previous.read_bytes()
            field = {"live_shift": "active_mask", "active_v": "active_mask", "suffix_residual": "suffix_rows", "temporal_dct": "dct_heads", "key_procrustes": "plane_heads", "layer_zero_key": "projected_heads", "pair_detail": "detail_pairs", "cue_contrast": "cue_pairs", "shared_adapter": "adapter", "crossfit_values": "adapter", "continuation_mass": "shift_heads", "probit_transport": "transport_pairs", "copy_margin": "margin_groups", "lexical_v0": "prototypes", "query_basis": "basis_heads", "zero_jacobian": "jac_heads", "causal_query": "joint_rows", "paired_secant": "paired_rows", "depth_path": "joint_rows", "joint_selection": "joint_rows", "projected_value": "projected_rows"}[name]
            assert len(packet) == (3 if encoder.last_stats[field] else 2)
            if name in ("causal_query", "paired_secant", "depth_path", "joint_selection", "projected_value"):
                selected = packet[2][0].sort().values.tolist() if len(packet) == 3 else []
        elif name in ("route_var", "gradient_response"):
            torch.save(packet[:2], base)
            assert base.getvalue() == previous.read_bytes()
            stats = encoder.last_stats
            heads = stats["response_heads" if name == "gradient_response" else "route_heads"]
            assert len(packet) == (3 if heads else 2)
            selected_heads = sorted(packet[2][0].tolist()) if heads else []
            assert len(selected_heads) == heads
            if heads and name == "route_var":
                assert min(stats["robust_gain"][:2]) > 0
        elif name == "depth_key":
            torch.save(packet[:2], base)
            assert base.getvalue() == previous.read_bytes()
            stats = encoder.last_stats
            heads = stats["depth_heads"]
            assert stats["fit_lost"] == 0
            if heads:
                assert len(packet) == 3
                selected, code, scales = packet[2]
                assert selected.shape == (heads,) and selected.dtype == torch.int16 and (selected >= 16).all()
                assert code.shape == (heads, 3, 64) and code.dtype == torch.uint8
                assert scales.shape == (heads, 3) and scales.dtype == torch.float16
                assert all(t.device.type == "cpu" for t in packet[2])
                assert stats["fit_before"] + heads <= stats["fit_after"] <= stats["fit_eligible"]
                assert stats["error_after"] < stats["error_before"]
                selected_heads = sorted(selected.tolist())
            else:
                assert len(packet) == 2
                assert stats["fit_before"] == stats["fit_after"] and stats["hits_before"] == stats["hits_after"]
                assert stats["error_before"] == stats["error_after"]
                selected_heads = []
        elif name in ("support_k", "value_key", "joint_kl", "mass_k", "ternary_v"):
            torch.save(packet[:2], base)
            assert base.getvalue() == previous.read_bytes()
            assert len(packet) == 3
            if name == "ternary_v":
                assert len(packet[2][0]) == encoder.last_stats["ternary_heads"] > 0
            elif name == "mass_k":
                assert len(packet[2][0]) == encoder.last_stats["mass_heads"] > 0
            elif name == "joint_kl":
                assert len(packet[2][0]) == encoder.last_stats["distant_rows"] > 0
            elif name == "value_key":
                assert len(packet[2][0]) == encoder.last_stats["vk_heads"] > 0
                assert encoder.last_stats["error_after"] < encoder.last_stats["error_before"]
            else:
                assert encoder.last_stats["changed"] > 0
            record(event, arm=name, identical_aligned=True, **encoder.last_stats)
        elif name in recall.DISTANT:
            torch.save(packet[:2], base)
            assert base.getvalue() == previous.read_bytes()
            assert len(packet) == 3 and len(packet[2][0]) == encoder.last_stats["distant_rows"] > 0
            record(event, arm=name, identical_step=True, **encoder.last_stats)
        elif name == "refill_step":
            main, (bits, rows, table) = torch.load(previous, weights_only=True)
            new, (mask, data, levels) = packet[0]
            original = io.BytesIO()
            torch.save(main, original)
            torch.save(new, base)
            assert original.getvalue() == base.getvalue()
            assert torch.equal(bits & mask, bits) and torch.equal(table, levels)
            old, added = ((x[:, None] >> torch.arange(8)) & 1 for x in (bits, mask))
            assert torch.equal(data[old[added.bool()].bool()], rows)
            record(event, arm=name, identical_main=True, retained_side=True, **encoder.last_stats)
        else:
            torch.save(packet[0], base)
            assert base.getvalue() == previous.read_bytes()
            record(event, arm=name, identical_base=True, **encoder.last_stats)
    if name in rates.VALUE_FITS or rates.VALUE_RANS.get(name) == 34:
        control = torch.load(out.parent / "calibrated" / "wire.pt", weights_only=True)
        old = control[0][3][4][1:]
        new = packet[0][3][4][1:]
        torch.testing.assert_close(old, new, atol=0, rtol=0)
        record("innovation", arm=name, identical_keys=True, **encoder.last_stats)
    if name == "centroid34" and compare_v_symbols:
        baseline = torch.load(out.parent / "v34" / "wire.pt", weights_only=True)
        torch.testing.assert_close(packet[0][3][3], baseline[0][3][3], atol=0, rtol=0)
        record("value_symbols", identical=True)
    if name in rates.LEVELS:
        reference = torch.load(out.parent / "v50" / "wire.pt", weights_only=True)[0][3]
        data = packet[0][3]
        torch.testing.assert_close(data[4][1:3], reference[4][1:3], atol=0, rtol=0)
        k_step = data[4][3]
        assert (k_step[0] if isinstance(k_step, tuple) else k_step) == reference[4][3]
        if name == "levels_v":
            torch.testing.assert_close(data[3], reference[3], atol=0, rtol=0)
        record("levels", arm=name, identical_k_symbols=True, **encoder.last_stats)
    torch.save(packet, buf)
    del packet
    size = buf.tell()
    (out / "wire.pt").write_bytes(buf.getvalue())
    restored = decoder.decompress(torch.load(out / "wire.pt", weights_only=True))
    if name in neighbors.PROFILES:
        assert buf.getvalue() == (out.parent / "band_repack" / "wire.pt").read_bytes()
        before = decoder._restore(torch.load(out / "wire.pt", weights_only=True))
        assert all(torch.equal(k, k2) for (k, _), (k2, _) in zip(before, restored, strict=True))
        record("neighbor_check", arm=name, identical_wire=True, identical_keys=True)
    if name in reread.PROFILES:
        assert encoder.last_stats["repeated"] == len(ids) - 1
        record("second_read", arm=name, **encoder.last_stats)
    if name in ("suffix_residual", "live_shift", "active_v", "temporal_dct", "key_procrustes", "layer_zero_key", "pair_detail", "cue_contrast", "shared_adapter", "crossfit_values", "continuation_mass", "probit_transport", "copy_margin", "lexical_v0", "query_basis", "zero_jacobian"):
        before = aligned_decoder.decompress(torch.load(previous, weights_only=True))
        repair = getattr(recall, name)
        if name in ("shared_adapter", "crossfit_values"):
            repair.check_features(encoder, decoder)
        if name == "crossfit_values":
            repair = recall.shared_adapter
        if name == "layer_zero_key":
            repair.protected(before, restored, torch.load(out / "wire.pt", weights_only=True), encoder.last_stats)
        repair.verify(kv, before, restored, encoder.last_stats)
        if name == "query_basis":
            record("basis_comparison", **repair.compare(kv, before, queries))
    elif tail_preserved:
        body = (torch.load(out / "wire.pt", weights_only=True)[0]
                if name in ("refill_step", *recall.ROOT, *recall.INFORMATION, *recall.SURPRISE, *recall.FAR,
                            *pairing.ALIGNED, "deadzone_v", "suffix_pair", "quartet_match", "copy_gradient", "prefix_split",
                            "span_huber", "round_fit", "angle_pair", "four_detail", "lag_contrast", "root_pair", "cue_fit", "gap_fit", "block_fit", "zero_sum", "write_distill", "branch_distill", "decision_projection", "minimax_fit", "cross_step", "paired_value_gain", "source_null", "gate_contrast", "spatial_gate", "path_filter", "center_v", "nested_key", "conditional_key", "two_symbol", "key_swap",
                            "co_read", "dq_v", "v_pair", "shared_side", "predictor_flip", "joint_mask", "masked_table", "mixed_side", "trellis_side", "v_factor", "novelty_contrast", "gram_gain", "reflect_k", "conditional_grid", "subspace_exchange", "parseval_k", "key_pulses", "walsh_v", "sparse_lift") else
                torch.load(out.parent / parent / "wire.pt", weights_only=True))
        patched = name in recall.DISTANT or name in ("support_k", "value_key", "joint_kl", "mass_k", "ternary_v")
        if name == "row_kl":
            before = aligned_decoder.decompress(body)
            changed = []
            for (truth, _), (old, _), (new, _) in zip(kv, before, restored, strict=True):
                delta = new.double() - old.double()
                gain = (delta * (2 * truth.double() - new.double() - old.double())).sum(-1)
                mask = (new != old).any(-1)
                assert (gain[mask] > 0).all()
                changed.append(mask[:, :, 1:-319].flatten())
            assert torch.cat(changed).nonzero().flatten().tolist() == selected
        elif name == "key_envelope":
            from notes.lag_pq import key_envelope
            assert size == encoder.last_stats["key_wire"]
            assert hashlib.sha256(buf.getbuffer()).hexdigest() == encoder.last_stats["key_sha256"]
            before = key_envelope.verify(decoder, body, torch.load(out / "wire.pt", weights_only=True),
                                         restored, kv, encoder.last_stats)
        elif name == "rank_transfer":
            from notes.lag_pq import rank_transfer
            assert size == encoder.last_stats["map_wire"]
            assert hashlib.sha256(buf.getbuffer()).hexdigest() == encoder.last_stats["map_sha256"]
            before = rank_transfer.verify(decoder, body, torch.load(out / "wire.pt", weights_only=True),
                                          restored, encoder.last_stats)
        elif name == "zero_innovation":
            before = decoder.decompress(body)
            changed = 0
            for (k, v), (new_k, new_v) in zip(before, restored, strict=True):
                assert torch.equal(v, new_v)
                changed += int((new_k != k).any(-1).sum())
            assert changed == encoder.last_stats["zero_rows"]
        elif name == "joint_output":
            before = decoder.decompress(body)
            changes = []
            for (k, v), (new_k, new_v) in zip(before, restored, strict=True):
                assert torch.equal(k, new_k)
                changes.append((new_v != v).any(-1).sum())
            counts = torch.stack(changes)
            assert int(counts.sum()) == encoder.last_stats["output_rows"]
            assert int((counts > 0).sum()) == encoder.last_stats["output_layers"]
            record("output_comparison", **recall.joint_output.compare(kv, before, queries, model))
        elif name == "energy_key":
            before = decoder.decompress(body)
            gains = []
            for (x, _), (a, v), (b, new_v) in zip(kv, before, restored, strict=True):
                assert torch.equal(v, new_v)
                delta = b.double() - a.double()
                gains.append((delta * (2 * x.double() - a.double() - b.double())).sum((0, 2, 3)))
            gain = torch.stack(gains)
            assert (gain >= 0).all() and int((gain > 0).sum()) == encoder.last_stats["energy_heads"]
            torch.testing.assert_close(float(gain.sum()), encoder.last_stats["energy_gain"], atol=1e-6, rtol=1e-8)
        elif name in omitted_side.PROFILES:
            if changed_step:
                body = torch.load(out / "wire.pt", weights_only=True)[:2]
            before = (decoder if name == "flank_side" else aligned_decoder).decompress(body)
            changed = torch.zeros(len(ids), dtype=torch.bool, device="cuda")
            gain = torch.zeros(len(ids), dtype=torch.float64, device="cuda")
            heads = []
            for truth, old, new in zip(kv, before, restored, strict=True):
                for x, a, b in zip(truth, old, new, strict=True):
                    diff = (a != b).any(-1)[0]
                    changed |= diff.any(0)
                    heads.append(diff.any(1))
                    delta = b.double() - a.double()
                    gain += (delta * (2 * x.double() - a.double() - b.double())).sum((0, 1, 3))
            assert changed.nonzero().flatten().tolist() == selected
            if name != "centered_readout":
                assert (gain[changed] > 0).all()
            if name == "centered_readout":
                expected = encoder.last_stats["physical_gain"]
            elif name == "flank_side":
                expected = encoder.last_stats["flank_gain"]
            elif name == "residual_byte":
                expected = encoder.last_stats["side_before"] - encoder.last_stats["side_after"] + encoder.last_stats["byte_gain"]
            elif name == "disjoint_side":
                assert torch.cat(heads).sum().item() >= encoder.last_stats["side_heads"]
                expected = encoder.last_stats["side_before"] - encoder.last_stats["side_after"] + encoder.last_stats["extra_gain"]
            else:
                assert torch.cat(heads).sum().item() == encoder.last_stats["side_heads"]
                expected = encoder.last_stats["side_before"] - encoder.last_stats["side_after"]
            torch.testing.assert_close(float(gain.sum()), expected, atol=1e-6, rtol=1e-8)
        elif name == "paired_secant":
            before = aligned_decoder.decompress(body)
            recall.paired_secant.verify(before, restored, selected, encoder.last_stats)
            assert hashlib.sha256(buf.getbuffer()).hexdigest() == encoder.last_stats["wire_sha256"]
        elif name in ("causal_query", "depth_path", "joint_selection", "projected_value"):
            before = aligned_decoder.decompress(body)
            changed = torch.cat([(v != w)[0, :, 1:-64].any(-1).flatten()
                                 for (_, v), (_, w) in zip(before, restored, strict=True)])
            assert changed.nonzero().flatten().tolist() == selected
            if name == "causal_query":
                assert hashlib.sha256(buf.getbuffer()).hexdigest() == encoder.last_stats["wire_sha256"]
                record("selection_comparison", **recall.causal_query.compare(
                    model, ids[None], kv, before, restored, queries, encoder.last_stats, selected,
                    torch.load(out / "wire.pt", weights_only=True)))
            elif name in ("depth_path", "joint_selection"):
                record("selection_comparison", **recall.joint_selection.compare(
                    kv, before, restored, queries, model, encoder.last_stats, selected))
        elif name in ("depth_key", "route_var", "gradient_response"):
            before = aligned_decoder.decompress(body)
            stream = 0 if name == "depth_key" else 1
            changed = torch.cat([(a[stream] != b[stream])[0].flatten(1).any(1)
                                 for a, b in zip(before, restored, strict=True)])
            assert changed.nonzero().flatten().tolist() == selected_heads
        else:
            before = decoder.decompress(body if patched else (body, None))
        if patched:
            stream = 1 if name in ("shared_v", "ternary_v") else 0
            assert any(not torch.equal(a[stream], b[stream]) for a, b in zip(before, restored, strict=True))
        for (k, v), (new_k, new_v) in zip(before, restored, strict=True):
            assert torch.equal(k[:, :, -64:], new_k[:, :, -64:]) and torch.equal(v[:, :, -64:], new_v[:, :, -64:])
            if name in distill.PROFILES or name in ("exact_v", "copy_v", "ternary_v", "route_var", "gradient_response", "causal_query", "depth_path", "joint_selection", "projected_value"):
                assert torch.equal(k, new_k)
            elif name in ("exact_k", "copy_k", "value_key", "depth_key"):
                assert torch.equal(v, new_v)
            elif name in ("distant_kl", "axis_k", "support_k", "joint_kl", "mass_k", "row_kl"):
                assert torch.equal(v, new_v)
                assert torch.equal(k[:, :, -319:], new_k[:, :, -319:])
            elif name == "shared_v":
                assert torch.equal(k, new_k)
                assert torch.equal(v[:, :, -319:], new_v[:, :, -319:])
    for src, dst in zip(kv, restored, strict=True):
        for x, y in zip(src, dst, strict=True):
            assert x.shape == y.shape and x.dtype == y.dtype and torch.isfinite(y).all()
            assert torch.equal(x[:, :, 0], y[:, :, 0])
    digest = fingerprint(restored)
    if name in ("depth_key", "route_var", *omitted_side.PROFILES, "row_kl", "gradient_response", "suffix_residual", "live_shift", "active_v", "temporal_dct", "key_procrustes", "layer_zero_key", "pair_detail", "cue_contrast", "shared_adapter", "crossfit_values", "continuation_mass", "probit_transport", "copy_margin", "lexical_v0", "query_basis", "zero_jacobian", "causal_query", "paired_secant", "depth_path", "joint_selection", "projected_value"):
        record("recall", arm=name, identical_inner=not changed_step, **encoder.last_stats)
    if name in ("predictor_flip", "joint_mask", "masked_table", "suffix_pair", "quartet_match", "copy_gradient", "prefix_split", "span_huber", "round_fit", "cue_fit", "gap_fit",
                "block_fit", "zero_sum", "write_distill", "branch_distill", "decision_projection", "minimax_fit", "cross_step", "source_null", "nested_key", "conditional_key", "two_symbol", "key_swap", "gram_gain"):
        control = aligned_decoder.decompress(torch.load(out / "wire.pt", weights_only=True))
        assert fingerprint(control) == digest
        record("recall", arm=name, same_groups=True, compatible_decoder=True, **encoder.last_stats)
    if name == "paired_value_gain":
        stats = encoder.last_stats
        received = torch.load(out / "wire.pt", weights_only=True)
        recall.paired_value_gain.verify(received, restored, aligned_decoder, stats)
        assert hashlib.sha256(buf.getbuffer()).hexdigest() == stats.get("mixed_sha256", stats["inner_sha256"])
        record("recall", arm=name, same_groups=True, verified_changes=True, **stats)
    if name == "path_filter":
        stats = encoder.last_stats
        assert stats["inner_sha256"] == hashlib.sha256(buf.getbuffer()).hexdigest()
        recall.path_filter.verify(before, restored, torch.load(out / "wire.pt", weights_only=True)[1], stats)
        record("recall", arm=name, same_groups=True, verified_changes=True, **stats)
    if name == "spatial_gate":
        stats = encoder.last_stats
        assert stats["inner_sha256"] == hashlib.sha256(previous.read_bytes()).hexdigest()
        assert stats["spatial_sha256"] == hashlib.sha256(buf.getbuffer()).hexdigest()
        if not stats["spatial_sent"]:
            assert buf.getvalue() == previous.read_bytes()
        else:
            _, code, _ = torch.load(out / "wire.pt", weights_only=True)
            assert recall.spatial_gate.changed(before, code, restored) == stats["spatial_rows"]
        record("recall", arm=name, same_groups=True, verified_changes=True, **stats)
    if name == "gate_contrast":
        recall.gate_contrast.verify(before, restored, torch.load(out / "wire.pt", weights_only=True),
                                    queries, encoder.last_stats)
        record("recall", arm=name, same_groups=True, verified_changes=True, **encoder.last_stats)
    if name == "center_v":
        changed = torch.stack([(a != b).any(dim=(0, 1, 3))
                               for (_, a), (_, b) in zip(before, restored, strict=True)]).any(0)
        assert int(changed.sum()) == encoder.last_stats["changed_v"]
        record("recall", arm=name, same_groups=True, verified_changes=True, **encoder.last_stats)
    if name == "band_repack" and compare_repack:
        assert digest == (out.parent / "v50" / "expected").read_text()
        assert size <= (out.parent / "v50" / "wire.pt").stat().st_size
        record("lossless_repack", arm=name, match=True, **encoder.last_stats)
    (out / "expected").write_text(digest)
    record("diagnostic", arm=name, n=len(ids), detail_count=int(detail.sum()), lag_energy_ratio=float(energy),
           payload=size, ratio=147456 * len(ids) / size, expected=digest)
    assert size <= packet_cap(name) * len(ids)
    if measure_output:
        record("output_error", arm=name, **attention.measure(kv, restored, queries))
    if measure_values:
        error = value.error(measure_values, decoder.blocks, kv, restored)
        record("value_error", arm=name, mse=float(error.square().mean()))
    if "detail_fraction" in getattr(encoder, "last_stats", {}):
        record("pairing", arm=name, **encoder.last_stats)


def packet_cap(name):
    if name in rates.CORRECTIONS:
        return 245
    if name in CALIBRATED_VARIANTS:
        return rates.PROFILES["calibrated"][0]
    return 240 if name == "pq" else rates.PROFILES[name][0]


def check_marginal(decode):
    code = torch.zeros(3, 96, dtype=torch.uint8)
    code[0, 72:] = 255
    table = torch.arange(1, 5, dtype=torch.float16)[:, None].repeat(1, 384)
    pair = code, table
    x = torch.zeros(3, 384, device="cuda")
    x[0, 288:] = 4
    x[1, :96] = 1
    x[2, 96:192] = 2
    wire = side.marginal(pair, side.projected_gain(x, decode(pair)), 3)
    assert wire[0].tolist() == [8, 2] and wire[1].shape == (2, 24)
    got = side.unpack(wire, 4, decode, independent=True)
    x[1].zero_()
    x[2, 96:192] = 1
    assert torch.equal(got, x)
    record("marginal_checks", passed=True)


def check_split(books):
    k = torch.randn(11, 2, 1024, device="cuda")
    v = torch.randn(11, 2, 512, device="cuda")
    cross = torch.randn(1024, 512, device="cuda") / 32
    codes = [(k[:, 0], v[:, 0], cross), (k[:, 1], v[:, 1], None)]
    joint = pq.decode(*pq.encode(codes, books), books).view(11, 2, 1536)
    for only in ("k", "v"):
        buf = io.BytesIO()
        torch.save(pq.encode_mixed(codes, books, only), buf)
        buf.seek(0)
        ids, extra = torch.load(buf, weights_only=True)
        received = pq.decode_mixed(ids, extra, books, only).view(11, 2, 1536)
        keys, innovations = received.split((1024, 512), 2)
        assert torch.equal(keys, joint[:, :, :1024] if only == "k" else k)
        target = v.clone()
        target[:, 0] -= keys[:, 0] @ cross
        if only == "k":
            torch.testing.assert_close(innovations, target)
        else:
            scale = target.square().mean((1, 2)).sqrt().half().float()
            x = (target / scale[:, None, None]).reshape(11, 32, 32)
            centers = books[2].cuda().float()
            best = (x[:, :, None] - centers[None]).square().sum(-1).amin(-1)
            got = (innovations / scale[:, None, None]).reshape_as(x)
            torch.testing.assert_close((got - x).square().sum(-1), best, rtol=1e-5, atol=1e-5)
    record("mixed_contract", rows=len(k), passed=True)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--decode", action="store_true")
    mode.add_argument("--controls", type=Path)
    mode.add_argument("--split", type=Path)
    mode.add_argument("--rates", type=Path)
    mode.add_argument("--replay-rates", type=Path)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--corrections", action="store_true")
    variant.add_argument("--marginal", action="store_true")
    variant.add_argument("--attention", action="store_true")
    variant.add_argument("--joint", action="store_true")
    variant.add_argument("--moments", action="store_true")
    variant.add_argument("--separate", action="store_true")
    variant.add_argument("--value-basis", action="store_true")
    variant.add_argument("--projected", action="store_true")
    variant.add_argument("--predict-values", action="store_true")
    variant.add_argument("--pairing", action="store_true")
    variant.add_argument("--response-maps", action="store_true")
    variant.add_argument("--innovation-fit", action="store_true")
    variant.add_argument("--value-rans", action="store_true")
    variant.add_argument("--prefix-distill", action="store_true")
    variant.add_argument("--conditional-levels", action="store_true")
    variant.add_argument("--residual-bands", action="store_true")
    variant.add_argument("--exact-repairs", action="store_true")
    variant.add_argument("--prefix-affine", action="store_true")
    variant.add_argument("--contextual-values", action="store_true")
    variant.add_argument("--copy-calibration", action="store_true")
    variant.add_argument("--prefix-reread", action="store_true")
    variant.add_argument("--recall-shrinkage", action="store_true")
    variant.add_argument("--stable-recall", action="store_true")
    variant.add_argument("--span-coverage", action="store_true")
    variant.add_argument("--recall-path", action="store_true")
    variant.add_argument("--residual-refill", action="store_true")
    variant.add_argument("--haar-precision", action="store_true")
    variant.add_argument("--radial-residual", action="store_true")
    variant.add_argument("--local-information", action="store_true")
    variant.add_argument("--second-view", action="store_true")
    variant.add_argument("--rotary-gain", action="store_true")
    variant.add_argument("--span-margin", action="store_true")
    variant.add_argument("--prefix-subspace", action="store_true")
    variant.add_argument("--surprise-allocation", action="store_true")
    variant.add_argument("--far-allocation", action="store_true")
    variant.add_argument("--key-plane", action="store_true")
    variant.add_argument("--distant-kl", action="store_true")
    variant.add_argument("--axis-k", action="store_true")
    variant.add_argument("--shared-v", action="store_true")
    variant.add_argument("--aligned-details", action="store_true")
    variant.add_argument("--support-k", action="store_true")
    variant.add_argument("--value-key", action="store_true")
    variant.add_argument("--depth-key", action="store_true")
    variant.add_argument("--row-kl", action="store_true")
    variant.add_argument("--suffix-residual", action="store_true")
    variant.add_argument("--live-shift", action="store_true")
    variant.add_argument("--active-v", action="store_true")
    variant.add_argument("--temporal-dct", action="store_true")
    variant.add_argument("--shared-adapter", action="store_true")
    variant.add_argument("--crossfit-values", action="store_true")
    variant.add_argument("--continuation-mass", action="store_true")
    variant.add_argument("--probit-transport", action="store_true")
    variant.add_argument("--copy-margin", action="store_true")
    variant.add_argument("--cue-contrast", action="store_true")
    variant.add_argument("--query-basis", action="store_true")
    variant.add_argument("--lexical-v0", action="store_true")
    variant.add_argument("--zero-jacobian", action="store_true")
    variant.add_argument("--key-procrustes", action="store_true")
    variant.add_argument("--joint-selection", action="store_true")
    variant.add_argument("--paired-secant", action="store_true")
    variant.add_argument("--causal-query", action="store_true")
    variant.add_argument("--depth-path", action="store_true")
    variant.add_argument("--layer-zero-key", action="store_true")
    variant.add_argument("--pair-detail", action="store_true")
    variant.add_argument("--projected-value", action="store_true")
    variant.add_argument("--gradient-response", action="store_true")
    variant.add_argument("--omitted-side", action="store_true")
    variant.add_argument("--intact-boundary", action="store_true")
    variant.add_argument("--fractional-carry", action="store_true")
    variant.add_argument("--key-envelope", action="store_true")
    variant.add_argument("--rank-transfer", action="store_true")
    variant.add_argument("--source-credit", action="store_true")
    variant.add_argument("--pooled-values", action="store_true")
    variant.add_argument("--disjoint-side", action="store_true")
    variant.add_argument("--residual-byte", action="store_true")
    variant.add_argument("--centered-readout", action="store_true")
    variant.add_argument("--ternary-side", action="store_true")
    variant.add_argument("--paired-side", action="store_true")
    variant.add_argument("--joint-output", action="store_true")
    variant.add_argument("--zero-innovation", action="store_true")
    variant.add_argument("--energy-key", action="store_true")
    variant.add_argument("--flank-side", action="store_true")
    variant.add_argument("--consensus-fit", action="store_true")
    variant.add_argument("--sparse-fit", action="store_true")
    variant.add_argument("--greedy-regret", action="store_true")
    variant.add_argument("--route-var", action="store_true")
    variant.add_argument("--deadzone-v", action="store_true")
    variant.add_argument("--novelty-contrast", action="store_true")
    variant.add_argument("--v-factor", action="store_true")
    variant.add_argument("--trellis-side", action="store_true")
    variant.add_argument("--mixed-side", action="store_true")
    variant.add_argument("--shared-side", action="store_true")
    variant.add_argument("--v-pair", action="store_true")
    variant.add_argument("--walsh-v", action="store_true")
    variant.add_argument("--sparse-lift", action="store_true")
    variant.add_argument("--suffix-pair", action="store_true")
    variant.add_argument("--quartet-match", action="store_true")
    variant.add_argument("--conditional-grid", action="store_true")
    variant.add_argument("--subspace-exchange", action="store_true")
    variant.add_argument("--predictor-flip", action="store_true")
    variant.add_argument("--joint-mask", action="store_true")
    variant.add_argument("--masked-table", action="store_true")
    variant.add_argument("--parseval-k", action="store_true")
    variant.add_argument("--key-pulses", action="store_true")
    variant.add_argument("--copy-gradient", action="store_true")
    variant.add_argument("--joint-kl", action="store_true")
    variant.add_argument("--mass-k", action="store_true")
    variant.add_argument("--ternary-v", action="store_true")
    variant.add_argument("--prefix-split", action="store_true")
    variant.add_argument("--span-huber", action="store_true")
    variant.add_argument("--round-fit", action="store_true")
    variant.add_argument("--angle-pair", action="store_true")
    variant.add_argument("--four-detail", action="store_true")
    variant.add_argument("--lag-contrast", action="store_true")
    variant.add_argument("--root-pair", action="store_true")
    variant.add_argument("--cue-fit", action="store_true")
    variant.add_argument("--gap-fit", action="store_true")
    variant.add_argument("--block-fit", action="store_true")
    variant.add_argument("--branch-distill", action="store_true")
    variant.add_argument("--write-distill", action="store_true")
    variant.add_argument("--decision-projection", action="store_true")
    variant.add_argument("--paired-value-gain", action="store_true")
    variant.add_argument("--cross-step", action="store_true")
    variant.add_argument("--source-null", action="store_true")
    variant.add_argument("--minimax-fit", action="store_true")
    variant.add_argument("--zero-sum", action="store_true")
    variant.add_argument("--gate-contrast", action="store_true")
    variant.add_argument("--spatial-gate", action="store_true")
    variant.add_argument("--path-filter", action="store_true")
    variant.add_argument("--center-v", action="store_true")
    variant.add_argument("--co-read", action="store_true")
    variant.add_argument("--dq-v", action="store_true")
    variant.add_argument("--nested-key", action="store_true")
    variant.add_argument("--conditional-key", action="store_true")
    variant.add_argument("--two-symbol", action="store_true")
    variant.add_argument("--key-swap", action="store_true")
    variant.add_argument("--reflect-k", action="store_true")
    variant.add_argument("--gram-gain", action="store_true")
    parser.add_argument("--diagnostic-only", action="store_true")
    parser.add_argument("--defer-reference", action="store_true")
    parser.add_argument("--replicate", action="store_true")
    args = parser.parse_args()
    side_profile = next((name for name in omitted_side.PROFILES if getattr(args, name)), None)
    stable = (args.stable_recall or args.span_coverage or args.recall_path or args.residual_refill
              or args.haar_precision or args.radial_residual or args.local_information or args.second_view
              or args.rotary_gain or args.span_margin or args.prefix_subspace or args.surprise_allocation
              or args.far_allocation or args.key_plane or args.distant_kl or args.shared_v or args.axis_k
              or args.aligned_details or args.support_k or args.value_key or args.depth_key or args.route_var or args.deadzone_v or args.suffix_pair or args.quartet_match or args.conditional_grid or args.predictor_flip or args.joint_mask or args.masked_table or args.subspace_exchange or args.parseval_k or args.key_pulses
              or args.copy_gradient or args.joint_kl or args.mass_k or args.prefix_split or args.span_huber
              or args.round_fit or args.angle_pair or args.four_detail or args.lag_contrast or args.root_pair or args.cue_fit or args.gap_fit or args.block_fit or args.nested_key or args.conditional_key or args.two_symbol or args.key_swap or args.ternary_v
              or args.co_read or args.dq_v or args.v_pair or args.shared_side or args.trellis_side or args.mixed_side or args.v_factor or args.novelty_contrast or side_profile or args.row_kl or args.suffix_residual or args.live_shift or args.active_v or args.temporal_dct or args.key_procrustes or args.cue_contrast or args.shared_adapter or args.crossfit_values or args.continuation_mass or args.probit_transport or args.copy_margin or args.query_basis or args.lexical_v0 or args.zero_jacobian or args.layer_zero_key or args.pair_detail or args.causal_query or args.paired_secant or args.depth_path or args.joint_selection or args.projected_value or args.gradient_response or args.reflect_k or args.gram_gain or args.walsh_v or args.sparse_lift or args.zero_sum or args.write_distill or args.branch_distill or args.decision_projection or args.minimax_fit or args.cross_step or args.paired_value_gain or args.source_null or args.gate_contrast or args.spatial_gate or args.path_filter or args.center_v)
    if stable:
        deterministic = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    if args.replicate and not args.value_rans:
        parser.error("--replicate requires --value-rans")
    repack = (args.exact_repairs or args.prefix_affine or args.contextual_values or args.copy_calibration
              or args.prefix_reread or args.recall_shrinkage or stable)
    frozen_predictor = (args.pairing or args.response_maps or args.innovation_fit or args.value_rans
                        or args.prefix_distill or args.conditional_levels or args.residual_bands or repack)
    learner = predictor if args.predict_values or frozen_predictor else None
    if args.projected or args.value_basis:
        learner = projected if args.projected else value
    anchored = args.joint or args.moments or args.separate or learner is not None
    measure_output = args.attention or anchored
    if (args.corrections or args.marginal or measure_output) and not (args.rates or args.replay_rates):
        parser.error("rate variants require --rates or --replay-rates")
    if args.diagnostic_only and not (args.rates and args.attention):
        parser.error("--diagnostic-only requires --rates and --attention")
    if args.defer_reference and not (args.rates and args.marginal):
        parser.error("--defer-reference requires --rates and --marginal")
    profiles = rates.CORRECTIONS if args.corrections else rates.DEFAULT_PROFILES
    if args.marginal:
        profiles = ("marginal",)
    elif args.attention:
        profiles = ("marginal", "blend", "output")
    elif args.joint:
        profiles = rates.JOINT
    elif args.moments:
        profiles = ("anchor", *moments.KINDS)
    elif args.separate:
        profiles = ("anchor",)
    elif args.value_basis:
        profiles = ("anchor", *value.STANDARD)
    elif args.projected:
        profiles = ("anchor", *projected.WIDTH)
    elif args.predict_values:
        profiles = ("anchor", *predictor.PROFILES)
    elif args.pairing:
        profiles = ("anchor", "calibrated", *pairing.PROFILES)
    elif args.response_maps:
        profiles = ("anchor", "calibrated", *response.PROFILES)
    elif args.innovation_fit:
        profiles = ("anchor", "calibrated", *rates.VALUE_FITS)
    elif args.value_rans:
        profiles = ("anchor", "calibrated", *rates.VALUE_RANS)
    elif args.prefix_distill:
        profiles = ("anchor", "calibrated", "centroid34", *distill.PROFILES)
    elif args.conditional_levels:
        profiles = ("anchor", "calibrated", "v50", *rates.LEVELS)
    elif args.residual_bands:
        profiles = ("anchor", "calibrated", "v50", *rates.BANDS)
    elif args.exact_repairs:
        profiles = ("band_repack", *repairs.PROFILES)
    elif args.prefix_affine:
        profiles = ("band_repack", *affine.PROFILES)
    elif args.contextual_values:
        profiles = ("band_repack", *neighbors.PROFILES)
    elif args.copy_calibration:
        profiles = ("band_repack", *channel.PROFILES)
    elif args.prefix_reread:
        profiles = ("band_repack", "copy_both", *reread.PROFILES)
    elif args.recall_shrinkage:
        profiles = ("band_repack", "copy_both", *recall.SHRINK)
    elif args.stable_recall:
        profiles = ("band_repack", *recall.STABLE)
    elif args.span_coverage:
        profiles = ("band_repack", "stable_full", *recall.COVERAGE)
    elif args.recall_path:
        profiles = ("band_repack", "stable_full", "step_balanced")
    elif args.residual_refill:
        profiles = ("band_repack", "step_balanced", "refill_step")
    elif args.haar_precision:
        profiles = ("band_repack", "step_balanced", *recall.ROOT)
    elif args.radial_residual:
        profiles = ("band_repack", "step_balanced", *radial.PROFILES)
    elif args.local_information:
        profiles = ("band_repack", "step_balanced", *recall.INFORMATION)
    elif args.second_view:
        profiles = ("band_repack", "step_balanced", *recall.SECOND)
    elif args.rotary_gain:
        profiles = ("band_repack", "step_balanced", *channel.ROTARY)
    elif args.span_margin:
        profiles = ("band_repack", "step_balanced", *recall.MARGIN)
    elif args.prefix_subspace:
        profiles = ("band_repack", "step_balanced", *subspace.PROFILES)
    elif args.surprise_allocation:
        profiles = ("band_repack", "step_balanced", *recall.SURPRISE)
    elif args.far_allocation:
        profiles = ("band_repack", "step_balanced", "far_k", "far_v")
    elif args.key_plane:
        profiles = ("band_repack", "step_balanced", "key_plane")
    elif args.distant_kl:
        profiles = ("band_repack", "step_balanced", "distant_kl")
    elif args.axis_k:
        profiles = ("band_repack", "step_balanced", "axis_k")
    elif args.shared_v:
        profiles = ("band_repack", "step_balanced", "shared_v")
    elif args.aligned_details:
        profiles = ("band_repack", "step_balanced", *pairing.ALIGNED)
    elif args.angle_pair:
        profiles = ("band_repack", "aligned_pair", "angle_pair")
    elif args.lag_contrast:
        profiles = ("band_repack", "aligned_pair", "lag_contrast")
    elif args.root_pair:
        profiles = ("band_repack", "aligned_pair", "root_pair")
    elif args.four_detail:
        profiles = ("band_repack", "aligned_pair", "four_detail")
    elif args.gap_fit:
        profiles = ("band_repack", "aligned_pair", "gap_fit")
    elif args.path_filter:
        profiles = ("band_repack", "aligned_pair", "path_filter")
    elif args.spatial_gate:
        profiles = ("band_repack", "aligned_pair", "spatial_gate")
    elif args.gate_contrast:
        profiles = ("band_repack", "aligned_pair", "gate_contrast")
    elif args.center_v:
        profiles = ("band_repack", "aligned_pair", "center_v")
    elif args.branch_distill:
        profiles = ("band_repack", "aligned_pair", "branch_distill")
    elif args.write_distill:
        profiles = ("band_repack", "aligned_pair", "write_distill")
    elif args.decision_projection:
        profiles = ("band_repack", "aligned_pair", "decision_projection")
    elif args.paired_value_gain:
        profiles = ("band_repack", "aligned_pair", "paired_value_gain")
    elif args.cross_step:
        profiles = ("band_repack", "aligned_pair", "cross_step")
    elif args.source_null:
        profiles = ("band_repack", "aligned_pair", "source_null")
    elif args.minimax_fit:
        profiles = ("band_repack", "aligned_pair", "minimax_fit")
    elif args.zero_sum:
        profiles = ("band_repack", "aligned_pair", "zero_sum")
    elif args.block_fit:
        profiles = ("band_repack", "aligned_pair", "block_fit")
    elif args.cue_fit:
        profiles = ("band_repack", "aligned_pair", "cue_fit")
    elif args.co_read:
        profiles = ("band_repack", "aligned_pair", "co_read")
    elif args.dq_v:
        profiles = ("band_repack", "aligned_pair", "dq_v")
    elif args.nested_key:
        profiles = ("band_repack", "aligned_pair", "nested_key")
    elif args.conditional_key:
        profiles = ("band_repack", "aligned_pair", "conditional_key")
    elif args.two_symbol:
        profiles = ("band_repack", "aligned_pair", "two_symbol")
    elif args.key_swap:
        profiles = ("band_repack", "aligned_pair", "key_swap")
    elif args.reflect_k:
        profiles = ("band_repack", "aligned_pair", "reflect_k")
    elif args.gram_gain:
        profiles = ("band_repack", "aligned_pair", "gram_gain")
    elif args.deadzone_v:
        profiles = ("band_repack", "aligned_pair", "deadzone_v")
    elif args.layer_zero_key:
        profiles = ("band_repack", "aligned_pair", "layer_zero_key")
    elif args.pair_detail:
        profiles = ("band_repack", "aligned_pair", "pair_detail")
    elif args.paired_secant:
        profiles = ("band_repack", "aligned_pair", "paired_secant")
    elif args.causal_query:
        profiles = ("band_repack", "aligned_pair", "causal_query")
    elif args.depth_path:
        profiles = ("band_repack", "aligned_pair", "depth_path")
    elif args.joint_selection:
        profiles = ("band_repack", "aligned_pair", "joint_selection")
    elif args.projected_value:
        profiles = ("band_repack", "aligned_pair", "projected_value")
    elif args.shared_adapter:
        profiles = ("band_repack", "aligned_pair", "shared_adapter")
    elif args.crossfit_values:
        profiles = ("band_repack", "aligned_pair", "crossfit_values")
    elif args.continuation_mass:
        profiles = ("band_repack", "aligned_pair", "continuation_mass")
    elif args.probit_transport:
        profiles = ("band_repack", "aligned_pair", "probit_transport")
    elif args.copy_margin:
        profiles = ("band_repack", "aligned_pair", "copy_margin")
    elif args.cue_contrast:
        profiles = ("band_repack", "aligned_pair", "cue_contrast")
    elif args.query_basis:
        profiles = ("band_repack", "aligned_pair", "query_basis")
    elif args.lexical_v0:
        profiles = ("band_repack", "aligned_pair", "lexical_v0")
    elif args.zero_jacobian:
        profiles = ("band_repack", "aligned_pair", "zero_jacobian")
    elif args.key_procrustes:
        profiles = ("band_repack", "aligned_pair", "key_procrustes")
    elif args.live_shift:
        profiles = ("band_repack", "aligned_pair", "live_shift")
    elif args.active_v:
        profiles = ("band_repack", "aligned_pair", "active_v")
    elif args.temporal_dct:
        profiles = ("band_repack", "aligned_pair", "temporal_dct")
    elif args.suffix_residual:
        profiles = ("band_repack", "aligned_pair", "suffix_residual")
    elif args.gradient_response:
        profiles = ("band_repack", "aligned_pair", "gradient_response")
    elif args.row_kl:
        profiles = ("band_repack", "aligned_pair", "row_kl")
    elif args.fractional_carry or args.intact_boundary or args.key_envelope or args.rank_transfer or args.source_credit or args.flank_side or args.consensus_fit or args.sparse_fit or args.greedy_regret or args.energy_key or args.joint_output or args.zero_innovation:
        profiles = ("band_repack", "aligned_pair", "omitted_side", side_profile)
    elif side_profile:
        profiles = ("band_repack", "aligned_pair", side_profile)
    elif args.novelty_contrast:
        profiles = ("band_repack", "aligned_pair", "novelty_contrast")
    elif args.v_factor:
        profiles = ("band_repack", "aligned_pair", "v_factor")
    elif args.mixed_side:
        profiles = ("band_repack", "aligned_pair", "mixed_side")
    elif args.trellis_side:
        profiles = ("band_repack", "aligned_pair", "trellis_side")
    elif args.shared_side:
        profiles = ("band_repack", "aligned_pair", "shared_side")
    elif args.v_pair:
        profiles = ("band_repack", "aligned_pair", "v_pair")
    elif args.sparse_lift:
        profiles = ("band_repack", "aligned_pair", "sparse_lift")
    elif args.walsh_v:
        profiles = ("band_repack", "aligned_pair", "walsh_v")
    elif args.subspace_exchange:
        profiles = ("band_repack", "aligned_pair", "subspace_exchange")
    elif args.predictor_flip:
        profiles = ("band_repack", "aligned_pair", "predictor_flip")
    elif args.joint_mask:
        profiles = ("band_repack", "aligned_pair", "joint_mask")
    elif args.masked_table:
        profiles = ("band_repack", "aligned_pair", "masked_table")
    elif args.parseval_k:
        profiles = ("band_repack", "aligned_pair", "parseval_k")
    elif args.key_pulses:
        profiles = ("band_repack", "aligned_pair", "key_pulses")
    elif args.conditional_grid:
        profiles = ("band_repack", "aligned_pair", "conditional_grid")
    elif args.quartet_match:
        profiles = ("band_repack", "aligned_pair", "quartet_match")
    elif args.suffix_pair or args.prefix_split:
        profiles = ("band_repack", "aligned_pair", "prefix_split" if args.prefix_split else "suffix_pair")
    elif args.ternary_v:
        profiles = ("band_repack", "aligned_pair", "ternary_v")
    elif args.joint_kl or args.mass_k:
        profiles = ("band_repack", "aligned_pair", "mass_k" if args.mass_k else "joint_kl")
    elif args.span_huber or args.round_fit:
        profiles = ("band_repack", "aligned_pair", "round_fit" if args.round_fit else "span_huber")
    elif args.copy_gradient:
        profiles = ("band_repack", "aligned_pair", "copy_gradient")
    elif args.support_k or args.value_key:
        profiles = ("band_repack", "aligned_pair", "value_key" if args.value_key else "support_k")
    elif args.depth_key or args.route_var:
        profiles = ("band_repack", "aligned_pair", "route_var" if args.route_var else "depth_key")
    root = Path(os.environ["AR_P82"])
    out = Path(os.environ["AR_OUT"])
    frozen = load_frozen(root)
    make = codec.factory(frozen)
    existing = args.controls or args.split or args.rates or args.replay_rates
    params = existing or out / "params.pt"
    reference_path = out / "reference.pt"
    if learner:
        value_path = out / (learner.__name__.split(".")[-1] + ".pt")
    if frozen_predictor:
        value_path = params.with_name("predictor.pt")
        digest = hashlib.sha256(value_path.read_bytes()).hexdigest()
        if digest != "f3ba95e68be22f8fd2b98a97105dcd27a19a6940d4bf25d91788ad88063e63e0":
            raise ValueError("expected the frozen #285 predictor")

    def parameters(name):
        if name in ("pq_seed", "matched", "matched_refit"):
            key = "pq_seed" if name == "pq_seed" else "matched"
            return out / "books" / key / "params.pt"
        return params

    def decoder_type(name):
        rate = "calibrated" if name in CALIBRATED_VARIANTS else name
        correction = value_model
        if name in neighbors.PROFILES:
            asset = torch.load(out / (name + ".pt"), weights_only=True, map_location="cpu")
            correction = predictor.load(asset, width=neighbors.width(name))
        build = codec.factory(frozen, rate=rate, reference=sink, value_model=correction,
                              innovation="band_repack" if repack else None)
        if name in neighbors.PROFILES:
            return neighbors.factory(build, name, correction)
        if name in recall.PROFILES:
            decoder = "omitted_side" if name in ("pooled_values", "source_credit", "intact_boundary", "fractional_carry", "sparse_fit") else name
            if name in ("cross_step", "source_null", "nested_key", "conditional_key", "two_symbol", "co_read"):
                decoder = "aligned_pair"
            return recall.factory(build, decoder, packet_cap(name))
        if name in reread.PROFILES:
            return recall.factory(build, "copy_both", packet_cap(name))
        if name in affine.PROFILES:
            return affine.factory(build, name, packet_cap(name))
        if name in repairs.PROFILES:
            return repairs.factory(build, name, packet_cap(name))
        if name in distill.PROFILES:
            return distill.factory(build, name, packet_cap(name))
        return response.factory(frozen, build, name, packet_cap(name)) if name in response.PROFILES else build

    value_model = None
    sink = None
    if args.decode or args.replay_rates:
        if anchored:
            sink = torch.load(reference_path, weights_only=True, map_location="cpu")
        if learner:
            value_model = learner.load(torch.load(value_path, weights_only=True, map_location="cpu"))
        for name in (profiles if args.replay_rates else ["pq"]):
            directory = out if args.decode else out / name
            build = make if args.decode else decoder_type(name)
            decoder = build(torch.load(parameters(name), weights_only=True))
            actual = fingerprint(decoder.decompress(torch.load(directory / "wire.pt", weights_only=True)))
            assert actual == (directory / "expected").read_text()
            record("replay", arm=name, sha256=actual, match=True)
            if name in ("active_v", "live_shift") and (out / "active").exists():
                getattr(recall, name).replay(out / "active", decoder, record)
            sample = {"causal_query": "causal", "paired_secant": "secant", "depth_path": "depth", "paired_value_gain": "mixedv", "nested_key": "nested", "layer_zero_key": "layerzero", "pair_detail": "detail", "cross_step": "cross", "sparse_fit": "rescue", "intact_boundary": "boundary", "fractional_carry": "carry"}.get(name)
            if sample and (out / sample).exists():
                wire = out / sample / "wire.pt"
                digest = fingerprint(decoder.decompress(torch.load(wire, weights_only=True)))
                assert digest == wire.with_name("expected").read_text()
                record(sample + "_replay", sample=sample, match=True, sha256=digest)
        return

    assert harness.PROTOCOL == "agnostic:mask=normal" and not os.environ.get("KVH_SDPA")
    assert os.environ["KVH_DATA"] == harness.DATA
    assert torch.cuda.device_count() == 1 and torch.ones(1, device="cuda").item() == 1
    out.mkdir(exist_ok=False)
    skip = 2 if args.replicate else 8
    if not args.diagnostic_only:
        items, hashes = panel([4096], 1, skip)
        if args.replicate:
            _, original = panel([4096], 1, 8)
            assert set(hashes).isdisjoint(original)
            record("replication", primary="v50", disjoint=True, count=len(hashes))
    torch.manual_seed(262)
    path = os.environ["AR_MODEL"]
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda",
                                                local_files_only=True, attn_implementation="kvh").eval()
    record("setup", protocol=harness.PROTOCOL, seed=262, panel_seed="kvh", skip=skip,
           gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
           transformers=transformers.__version__)
    if not existing:
        check = train(frozen, model, tok, out)
    elif args.rates:
        first, second, third, check = windows(tok)
        if anchored:
            sink = chat_reference(model, tok, first)
            torch.save(sink, reference_path)
        if learner:
            if args.projected:
                projected.check()
                record("projected_checks", passed=True)
            if args.predict_values:
                predictor.check()
                record("prediction_checks", passed=True)
            if args.pairing:
                pairing.check()
                record("pairing_checks", passed=True, size=value_path.stat().st_size, sha256=digest)
            elif args.response_maps:
                response.check(frozen)
                record("response_checks", passed=True, size=value_path.stat().st_size, sha256=digest)
            elif args.innovation_fit:
                pq.check_refit()
                train_books(frozen, model, third, params, sink, out / "books")
                record("innovation_checks", passed=True, size=value_path.stat().st_size, sha256=digest)
            elif args.prefix_distill:
                distill.check()
                record("distill_checks", passed=True, size=value_path.stat().st_size, sha256=digest)
            elif args.exact_repairs:
                repairs.check()
                record("repair_checks", passed=True, size=value_path.stat().st_size, sha256=digest)
            elif args.prefix_affine:
                affine.check()
                record("affine_checks", passed=True, size=value_path.stat().st_size, sha256=digest)
            elif args.contextual_values:
                neighbors.check()
                record("context_checks", passed=True, size=value_path.stat().st_size, sha256=digest)
            elif args.copy_calibration or args.prefix_reread or args.recall_shrinkage or stable:
                recall.check()
                if (args.aligned_details or args.support_k or args.value_key or args.depth_key or args.route_var or args.deadzone_v or args.suffix_pair or args.quartet_match or args.conditional_grid or args.predictor_flip or args.joint_mask or args.masked_table or args.subspace_exchange or args.parseval_k or args.key_pulses
                        or args.copy_gradient or args.joint_kl or args.mass_k or args.prefix_split or args.span_huber
                        or args.round_fit or args.angle_pair or args.four_detail or args.lag_contrast or args.root_pair or args.cue_fit or args.gap_fit or args.block_fit or args.nested_key or args.conditional_key or args.two_symbol or args.key_swap
                        or args.ternary_v or args.co_read or args.dq_v or args.v_pair or args.shared_side or args.trellis_side or args.mixed_side or args.v_factor or args.novelty_contrast or side_profile or args.row_kl or args.suffix_residual or args.live_shift or args.active_v or args.temporal_dct or args.key_procrustes or args.cue_contrast or args.shared_adapter or args.crossfit_values or args.continuation_mass or args.probit_transport or args.copy_margin or args.query_basis or args.lexical_v0 or args.zero_jacobian or args.layer_zero_key or args.pair_detail or args.causal_query or args.paired_secant or args.depth_path or args.joint_selection or args.projected_value or args.gradient_response or args.reflect_k or args.gram_gain or args.walsh_v or args.sparse_lift or args.zero_sum or args.write_distill or args.branch_distill or args.decision_projection or args.minimax_fit or args.cross_step or args.paired_value_gain or args.source_null or args.gate_contrast or args.spatial_gate or args.path_filter or args.center_v):
                    pairing.check_aligned()
                    record("aligned_checks", passed=True)
                if args.joint_kl:
                    joint.check()
                    record("joint_kl_checks", passed=True)
                if args.ternary_v:
                    ternary.check()
                    record("ternary_v_checks", passed=True)
                if args.mass_k:
                    mass.check()
                    record("mass_k_checks", passed=True)
                if args.copy_gradient:
                    recall.check_copy_gradient()
                    record("copy_gradient_checks", passed=True)
                if args.span_huber:
                    recall.check_span_huber()
                    record("huber_checks", passed=True)
                if args.path_filter:
                    recall.path_filter.check()
                    record("path_filter_checks", passed=True)
                if args.spatial_gate:
                    recall.spatial_gate.check()
                    record("spatial_gate_checks", passed=True)
                if args.gate_contrast:
                    recall.gate_contrast.check()
                    record("gate_contrast_checks", passed=True)
                if args.center_v:
                    check_center_v()
                    record("center_v_checks", passed=True)
                if args.branch_distill:
                    assert model.config.bos_token_id == min(tok.get_added_vocab().values())
                    sample = recall._probes(check[None, :256])[0]
                    recall.branch_distill.check(model, prefill(model, check[:256]), sample)
                    record("branch_distill_checks", passed=True)
                if args.write_distill:
                    recall.write_distill.check()
                    record("write_distill_checks", passed=True)
                if args.decision_projection:
                    recall.decision.check()
                    record("decision_projection_checks", passed=True)
                if args.minimax_fit:
                    recall.check_minimax()
                    record("minimax_fit_checks", passed=True)
                if args.zero_sum:
                    recall.check_zero_sum()
                    record("zero_sum_checks", passed=True)
                if args.round_fit:
                    recall.check_round_fit()
                    record("round_fit_checks", passed=True)
                if args.gap_fit:
                    delta = recall.check_gap_fit(model, prefill(model, check[:256]), check[None, :256])
                    record("gap_fit_checks", passed=True, max_logit_change=delta)
                if args.block_fit:
                    delta = recall.check_block_fit(model, prefill(model, check[:256]), check[None, :256])
                    record("block_fit_checks", passed=True, max_logit_change=delta)
                if args.cue_fit:
                    recall.check_cue_fit()
                    record("cue_fit_checks", passed=True)
                if args.co_read:
                    from notes.lag_pq import co_read
                    co_read.check()
                    record("co_read_checks", passed=True)
                if args.dq_v:
                    from notes.lag_pq import dq_v
                    dq_v.check()
                    record("dq_v_checks", passed=True)
                if args.nested_key:
                    from notes.lag_pq import nested_key
                    nested_key.check()
                    record("nested_key_checks", passed=True)
                if args.conditional_key:
                    from notes.lag_pq import conditional_key
                    conditional_key.check()
                    record("conditional_key_checks", passed=True)
                if args.two_symbol:
                    from notes.lag_pq import two_symbol
                    two_symbol.check()
                    record("two_symbol_checks", passed=True)
                if args.key_swap:
                    rates.check_key_swap()
                    record("key_swap_checks", passed=True)
                if args.reflect_k:
                    reflect.check()
                    record("reflect_k_checks", passed=True)
                if args.gram_gain:
                    rates.check_gram_gain()
                    record("gram_gain_checks", passed=True)
                if args.prefix_split:
                    rates.check_split()
                    record("split_checks", passed=True)
                if args.angle_pair:
                    pairing.check_angles()
                    record("angle_pair_checks", passed=True)
                if args.lag_contrast:
                    codec.lag_contrast.check()
                    record("lag_contrast_checks", passed=True)
                if args.root_pair:
                    pairing.check_root_pair()
                    record("root_pair_checks", passed=True)
                if args.four_detail:
                    pairing.check_four_details()
                    record("four_detail_checks", passed=True)
                if args.subspace_exchange:
                    rates.exchange.check()
                    record("subspace_exchange_checks", passed=True)
                if args.predictor_flip:
                    from notes.lag_pq import predictor_flip
                    predictor_flip.check()
                    record("predictor_flip_checks", passed=True)
                if args.joint_mask:
                    from notes.lag_pq import joint_mask
                    joint_mask.check(frozen)
                    record("joint_mask_checks", passed=True)
                if args.masked_table:
                    from notes.lag_pq import masked_table
                    masked_table.check(frozen)
                    record("masked_table_checks", passed=True)
                if args.parseval_k:
                    rates.exchange.check_expansion()
                    record("parseval_k_checks", passed=True)
                if args.key_pulses:
                    rates.pulses.check()
                    record("key_pulses_checks", passed=True)
                if args.conditional_grid:
                    rates.grid.check()
                    record("conditional_grid_checks", passed=True)
                if args.quartet_match:
                    rates.quartet.check()
                    record("quartet_match_checks", passed=True)
                if args.suffix_pair:
                    pairing.check_suffix()
                    record("suffix_checks", passed=True)
                if args.deadzone_v:
                    entropy.check_deadzone()
                    record("deadzone_checks", passed=True)
                if args.layer_zero_key:
                    recall.layer_zero_key.check(frozen)
                    record("layer_zero_key_checks", passed=True)
                if args.pair_detail:
                    recall.pair_detail.check(frozen)
                    record("pair_detail_checks", passed=True)
                if args.paired_secant:
                    recall.paired_secant.check()
                    record("paired_secant_checks", passed=True)
                if args.causal_query:
                    recall.causal_query.check()
                    record("causal_query_checks", passed=True)
                if args.depth_path:
                    recall.depth_path.check()
                    record("depth_path_checks", passed=True)
                if args.joint_selection:
                    recall.joint_selection.check()
                    record("joint_selection_checks", passed=True)
                if args.projected_value:
                    recall.projected_value.check()
                    record("projected_value_checks", passed=True)
                if args.shared_adapter:
                    recall.shared_adapter.check()
                    record("shared_adapter_checks", passed=True)
                if args.crossfit_values:
                    recall.crossfit_values.check()
                    record("crossfit_values_checks", passed=True)
                if args.continuation_mass:
                    recall.continuation_mass.check()
                    record("continuation_mass_checks", passed=True)
                if args.probit_transport:
                    recall.probit_transport.check()
                    record("probit_transport_checks", passed=True)
                if args.copy_margin:
                    recall.copy_margin.check()
                    record("copy_margin_checks", passed=True)
                if args.cue_contrast:
                    recall.cue_contrast.check(frozen)
                    record("cue_contrast_checks", passed=True)
                if args.query_basis:
                    recall.query_basis.check()
                    record("query_basis_checks", passed=True)
                if args.lexical_v0:
                    recall.lexical_v0.check()
                    record("lexical_v0_checks", passed=True)
                if args.zero_jacobian:
                    recall.zero_jacobian.check()
                    record("zero_jacobian_checks", passed=True)
                if args.key_procrustes:
                    recall.key_procrustes.check()
                    record("key_procrustes_checks", passed=True)
                if args.live_shift:
                    recall.live_shift.check()
                    record("live_shift_checks", passed=True)
                if args.active_v:
                    recall.active_v.check()
                    record("active_v_checks", passed=True)
                if args.temporal_dct:
                    recall.temporal_dct.check()
                    record("temporal_dct_checks", passed=True)
                if args.suffix_residual:
                    recall.suffix_residual.check()
                    record("suffix_residual_checks", passed=True)
                if args.gradient_response:
                    recall.gradient_response.check()
                    record("gradient_response_checks", passed=True)
                if args.row_kl:
                    row_kl.check()
                    record("row_kl_checks", passed=True)
                if side_profile:
                    omitted_side.check(frozen)
                    record("omitted_side_checks", passed=True)
                if args.key_envelope:
                    from notes.lag_pq import key_envelope
                    key_envelope.check()
                    record("key_envelope_checks", passed=True)
                if args.rank_transfer:
                    from notes.lag_pq import rank_transfer
                    rank_transfer.check()
                    record("rank_transfer_checks", passed=True)
                if args.paired_value_gain:
                    recall._stable(recall.paired_value_gain.check)
                    record("paired_value_gain_checks", passed=True)
                if args.cross_step:
                    recall.check_cross_step()
                    record("cross_step_checks", passed=True)
                if args.source_null:
                    from notes.lag_pq import source_null
                    source_null.check()
                    record("source_null_checks", passed=True)
                if args.source_credit or args.source_null:
                    from notes.lag_pq import source_credit
                    sample = recall._probes(check[None, :256])[0]
                    metrics = source_credit.check(model, prefill(model, check[:256]), sample)
                    record("source_credit_checks", passed=True, **metrics)
                if args.pooled_values:
                    from notes.lag_pq import pooled_values
                    pooled_values.check(frozen)
                    record("pooled_values_checks", passed=True)
                if args.centered_readout:
                    from notes.lag_pq import centered_readout
                    centered_readout.check(frozen)
                    record("centered_readout_checks", passed=True)
                if args.residual_byte:
                    from notes.lag_pq import residual_byte
                    residual_byte.check(frozen)
                    record("residual_byte_checks", passed=True)
                if args.disjoint_side:
                    omitted_side.check_disjoint(frozen)
                    record("disjoint_side_checks", passed=True)
                if args.paired_side:
                    omitted_side.check(frozen, paired=True)
                    record("paired_side_checks", passed=True)
                if args.consensus_fit:
                    recall.check_consensus()
                    record("consensus_fit_checks", passed=True)
                if args.sparse_fit:
                    recall.sparse_fit.check()
                    record("sparse_fit_checks", passed=True)
                if args.greedy_regret:
                    recall.check_greedy_regret()
                    record("greedy_regret_checks", passed=True)
                if args.joint_output:
                    recall.joint_output.check()
                    record("joint_output_checks", passed=True)
                if args.zero_innovation:
                    recall.zero_innovation.check(frozen)
                    record("zero_innovation_checks", passed=True)
                if args.energy_key:
                    recall.energy_key.check()
                    record("energy_key_checks", passed=True)
                if args.flank_side:
                    recall.flank.check(frozen)
                    record("flank_side_checks", passed=True)
                if args.ternary_side:
                    omitted_side.check(frozen, ternary=True)
                    record("ternary_side_checks", passed=True)
                if args.novelty_contrast:
                    novelty.check()
                    record("novelty_contrast_checks", passed=True)
                if args.v_factor:
                    v_factor.check()
                    record("v_factor_checks", passed=True)
                if args.mixed_side:
                    from notes.lag_pq import mixed_side
                    mixed_side.check(frozen)
                    record("mixed_side_checks", passed=True)
                if args.trellis_side:
                    recall.trellis_side.check()
                    record("trellis_side_checks", passed=True)
                if args.shared_side:
                    side.check_share(frozen.Frozen.unpack)
                    record("shared_side_checks", passed=True)
                if args.v_pair:
                    entropy.check_v_pair()
                    record("v_pair_checks", passed=True)
                if args.sparse_lift:
                    lift.check()
                    record("sparse_lift_checks", passed=True)
                if args.walsh_v:
                    entropy.check_walsh()
                    record("walsh_v_checks", passed=True)
                if args.value_key or args.depth_key or args.route_var:
                    value_key.check(frozen)
                    record("value_key_checks", passed=True)
                if args.depth_key:
                    depth_key.check(frozen)
                    record("depth_key_checks", passed=True)
                if args.route_var:
                    route_var.check()
                    record("route_var_checks", passed=True)
                if args.support_k:
                    support.check()
                    record("support_checks", passed=True)
                if args.distant_kl:
                    distant.check()
                    record("distant_checks", passed=True)
                if args.axis_k:
                    distant.check_axis()
                    record("axis_checks", passed=True)
                if args.shared_v:
                    distant.check_values()
                    record("shared_checks", passed=True)
                if args.key_plane:
                    entropy.check_plane()
                    record("plane_checks", passed=True)
                if args.far_allocation or args.key_plane or args.copy_gradient:
                    rates.check_far()
                    record("far_checks", passed=True)
                if args.surprise_allocation:
                    recall.check_surprise()
                    record("surprise_checks", passed=True)
                if args.prefix_subspace:
                    subspace.check()
                    record("subspace_checks", passed=True)
                if args.span_margin:
                    recall.check_margin()
                    record("margin_checks", passed=True)
                if args.rotary_gain:
                    channel.check_rotary()
                    record("rotary_checks", passed=True)
                if args.radial_residual:
                    radial.check()
                    record("radial_checks", passed=True)
                record("recall_checks", passed=True, size=value_path.stat().st_size, sha256=digest)
                if args.prefix_reread:
                    reread.check(frozen)
                    record("reread_checks", passed=True)
            elif args.value_rans or args.conditional_levels or args.residual_bands:
                record("frozen_predictor", size=value_path.stat().st_size, sha256=digest)
            else:
                train_value(frozen, model, (first, second, third), params, sink, value_path, learner)
            asset = torch.load(value_path, weights_only=True, map_location="cpu")
            value_model = learner.load(asset)
    fixed = params.stat().st_size + (root / "assets.pt").stat().st_size
    if anchored:
        reference_size = reference_path.stat().st_size
        fixed += reference_size
    if learner:
        fixed += value_path.stat().st_size
    assert fixed <= 100 * 2**20
    fixed_per_arm = {}
    if args.contextual_values:
        train_neighbors(model, (first, second, third), frozen, decoder_type("band_repack"), params, out)
        for name in neighbors.PROFILES:
            fixed_per_arm[name] = fixed - value_path.stat().st_size + (out / (name + ".pt")).stat().st_size
            assert fixed_per_arm[name] <= 100 * 2**20
            record("neighbor_assets", arm=name, total=fixed_per_arm[name])
    record("assets", total=fixed, trained=params.stat().st_size, sha256=hashlib.sha256(params.read_bytes()).hexdigest())
    if anchored:
        record("reference", size=reference_size, sha256=hashlib.sha256(reference_path.read_bytes()).hexdigest())
    arms = {"pq": make}
    if args.rates:
        entropy.check()
        if args.residual_bands or repack:
            entropy.check_bands()
            record("band_checks", passed=True)
        if args.value_rans or args.conditional_levels or args.residual_bands or repack:
            record("entropy_checks", passed=True)
        if args.marginal or measure_output:
            check_marginal(frozen.Frozen.unpack)
        if measure_output:
            attention.check()
            record("attention_checks", passed=True)
        if anchored:
            anchor.check(sink)
        if args.value_basis or args.projected:
            value.check(frozen)
            record("value_checks", passed=True)
        if args.moments:
            moments.check(frozen)
            record("moment_checks", passed=True)
        if args.joint:
            feedback.check()
            record("joint_checks", passed=True)
        if args.corrections:
            probe.check()
            restored = torch.tensor([[2., 1., 0.], [0., 1., 0.]], device="cuda")
            exact = torch.tensor([[1.5, 2., 1.], [1., 0., 0.]], device="cuda")
            ones = restored.new_ones(3)
            fit = rates.synthesis_weights(exact, restored, ones, "regression")
            energy = rates.synthesis_weights(exact, restored, ones, "energy")
            assert torch.equal(fit, (ones / ones.new_tensor([0.75, 1., 1.])).half())
            assert energy[1] == (ones[1] / 1.375).half() and energy[2] == 1
            record("correction_checks", passed=True)
        arms = {name: decoder_type(name) for name in profiles}
    elif args.split:
        check_split(torch.load(params, weights_only=True)[2])
        arms.update(k_only=codec.factory(frozen, only="k"),
                    v_only=codec.factory(frozen, only="v"),
                    fp32=codec.factory(frozen, fp32=True))
    elif args.controls:
        arms.update(pq4=codec.factory(frozen, full_side=True),
                    fp32=codec.factory(frozen, fp32=True),
                    fp32_4=codec.factory(frozen, fp32=True, full_side=True))
    pairs = {}
    for name, build in arms.items():
        encode = build
        if name in pairing.PROFILES:
            encode = codec.factory(frozen, rate="calibrated", reference=sink, value_model=value_model, layout_mode=name)
        elif name in affine.PROFILES:
            encode = affine.factory(arms["band_repack"], name, packet_cap(name), model)
        elif name in recall.PROFILES:
            encode = recall.factory(arms["band_repack"], name, packet_cap(name), model)
            if (args.joint_kl or args.mass_k or args.ternary_v) and name == "aligned_pair":
                encode = joint.factory(encode, packet_cap(name), control=True)
        elif name in reread.PROFILES:
            parent = reread.factory(arms["band_repack"], frozen, name, model)
            encode = recall.factory(parent, "copy_both", packet_cap(name), model)
        elif name in distill.PROFILES:
            parent = codec.factory(frozen, rate="calibrated", reference=sink, value_model=value_model,
                                   innovation="centroid34")
            encode = distill.factory(parent, name, packet_cap(name), model)
        elif (args.innovation_fit or args.value_rans or args.prefix_distill
              or args.conditional_levels or args.residual_bands) and name != "anchor":
            encode = codec.factory(frozen, rate="calibrated", reference=sink, value_model=value_model, innovation=name)
        path = parameters(name)
        pairs[name] = encode(torch.load(path, weights_only=True)), build(torch.load(path, weights_only=True))
    if args.rates:
        for name, pair in pairs.items():
            (out / name).mkdir()
            diagnostic(model, check, *pair, out / name, name, measure_output=measure_output,
                       measure_values=frozen if learner is predictor else None, compare_v_symbols=args.value_rans,
                       compare_repack=args.residual_bands,
                       control_grids=pairs["aligned_pair"][0].audit_grids if name == "source_null" else None,
                       aligned_decoder=pairs["aligned_pair"][1] if name in (
                           "predictor_flip", "joint_mask", "masked_table", "suffix_pair", "quartet_match", "copy_gradient", "prefix_split", "span_huber", "round_fit", "cue_fit", "gap_fit", "block_fit",
                           "zero_sum", "write_distill", "branch_distill", "decision_projection", "minimax_fit", "cross_step", "paired_value_gain", "source_null", "nested_key", "conditional_key", "two_symbol", "key_swap", "gram_gain", "depth_key", "route_var", *omitted_side.PROFILES, "row_kl", "gradient_response", "suffix_residual", "live_shift", "active_v", "temporal_dct", "key_procrustes", "layer_zero_key", "pair_detail", "cue_contrast", "shared_adapter", "crossfit_values", "continuation_mass", "probit_transport", "copy_margin", "lexical_v0", "query_basis", "zero_jacobian", "causal_query", "paired_secant", "depth_path", "joint_selection", "projected_value") else None)
            if name == "source_credit":
                a = channel.offsets(pairs["omitted_side"][0].first_grid)
                b = channel.offsets(pair[0].first_grid)
                record("first_step", different=int((a.sign() != b.sign()).sum()), total=a.numel())
            if name in predictor.PROFILES and name not in predictor.ADAPTIVE:
                assert (out / name / "wire.pt").read_bytes() == (out / "anchor" / "wire.pt").read_bytes()
    elif not existing:
        diagnostic(model, check, *pairs["pq"], out)
    harness.check_hooks(model)
    if args.diagnostic_only:
        return
    if (args.haar_precision or args.radial_residual or args.local_information or args.second_view
            or args.rotary_gain or args.span_margin or args.prefix_subspace or args.surprise_allocation
            or args.far_allocation or args.key_plane or args.distant_kl or args.shared_v or args.axis_k
            or args.aligned_details or args.support_k or args.value_key or args.depth_key or args.route_var or args.deadzone_v or args.suffix_pair or args.quartet_match or args.conditional_grid or args.predictor_flip or args.joint_mask or args.masked_table or args.subspace_exchange or args.parseval_k or args.key_pulses
            or args.copy_gradient or args.joint_kl or args.mass_k or args.prefix_split or args.span_huber
            or args.round_fit or args.angle_pair or args.four_detail or args.lag_contrast or args.root_pair or args.cue_fit or args.gap_fit or args.block_fit or args.nested_key or args.conditional_key or args.two_symbol or args.key_swap or args.ternary_v
            or args.co_read or args.dq_v or args.v_pair or args.shared_side or args.trellis_side or args.mixed_side or args.v_factor or args.novelty_contrast or side_profile or args.row_kl or args.suffix_residual or args.live_shift or args.active_v or args.temporal_dct or args.key_procrustes or args.cue_contrast or args.shared_adapter or args.crossfit_values or args.continuation_mass or args.probit_transport or args.copy_margin or args.query_basis or args.lexical_v0 or args.zero_jacobian or args.layer_zero_key or args.pair_detail or args.causal_query or args.paired_secant or args.depth_path or args.joint_selection or args.projected_value or args.gradient_response or args.reflect_k or args.gram_gain or args.walsh_v or args.sparse_lift or args.zero_sum or args.write_distill or args.branch_distill or args.decision_projection or args.minimax_fit or args.cross_step or args.paired_value_gain or args.source_null or args.gate_contrast or args.spatial_gate or args.path_filter or args.center_v):
        del pairs["band_repack"]
        if args.fractional_carry or args.intact_boundary or args.key_envelope or args.rank_transfer or args.source_credit or args.flank_side or args.consensus_fit or args.sparse_fit or args.greedy_regret or args.energy_key or args.joint_output or args.zero_innovation:
            del pairs["aligned_pair"]
    if args.separate:
        separation.check()
        build = codec.factory(frozen, fp32=True, full_side=True, float_side=True)
        floating = tuple(build(torch.load(params, weights_only=True)) for _ in range(2))
        for name in separation.CONTROLS:
            encoder = separation.Control(name, floating, pairs["anchor"])
            pairs[name] = encoder, identity.KVCompressor(None, None)
        record("separation_checks", passed=True)
    if args.projected:
        for name in projected.CONTROLS:
            encoder = projected.Control(name, pairs["anchor"], asset[-1])
            pairs[name] = encoder, identity.KVCompressor(None, None)
    reference = tuple(identity.KVCompressor(model, tok) for _ in range(2))
    results = {name: [] for name in pairs}
    for item, digest in zip(items, hashes, strict=True):
        base = None if args.defer_reference else harness.run_item(model, tok, *reference, item)
        for name, pair in pairs.items():
            if name in ("active_v", "live_shift") and not (out / "active").exists():
                from notes.lag_pq.confirm import Capture
                capture = Capture(pair[1])
                row = harness.run_item(model, tok, pair[0], capture, item)
                capture.save_active(out, row, pair[0], name)
                del capture
            elif args.nested_key and not (out / "nested").exists():
                from notes.lag_pq.confirm import Capture
                capture = Capture(pair[1])
                row = harness.run_item(model, tok, pair[0], capture, item)
                if name == "aligned_pair":
                    baseline = capture
                else:
                    stats = pair[0].last_stats
                    if stats["nest_used"]:
                        nested_key.verify(baseline.packet[0][0][3][4], capture.packet[0][0][3][4], row["n"] - 1, stats)
                        changed = sum(int((a != b).sum()) for (a, _), (b, _) in
                                      zip(baseline.restored, capture.restored, strict=True))
                        assert changed > 0
                        capture._write(out, row, "nested", "nested_capture", changed_k=changed)
                    del baseline
                del capture
            elif name == "paired_secant" and not (out / "secant").exists():
                from notes.lag_pq.confirm import Capture
                capture = Capture(pair[1])
                row = harness.run_item(model, tok, pair[0], capture, item)
                stats = pair[0].last_stats
                if stats["swaps"]:
                    parent_cache = pairs["aligned_pair"][1].decompress(capture.packet[:2])
                    recall.paired_secant.verify(parent_cache, capture.restored, capture.packet[2][0].tolist(), stats)
                    capture._write(out, row, "secant", "secant_capture", swaps=stats["swaps"])
                    del parent_cache
                del capture
            elif name == "causal_query" and not (out / "causal").exists():
                from notes.lag_pq.confirm import Capture
                capture = Capture(pair[1])
                row = harness.run_item(model, tok, pair[0], capture, item)
                stats = pair[0].last_stats
                if stats["joint_rows"]:
                    capture._write(out, row, "causal", "causal_capture", joint_rows=stats["joint_rows"])
                del capture
            elif name == "depth_path" and not (out / "depth").exists():
                from notes.lag_pq.confirm import Capture
                capture = Capture(pair[1])
                row = harness.run_item(model, tok, pair[0], capture, item)
                stats = pair[0].last_stats
                if stats["swaps"]:
                    recall.depth_path.verify(capture, pairs["aligned_pair"][1], stats)
                    capture._write(out, row, "depth", "depth_capture", swaps=stats["swaps"])
                del capture
            elif name == "paired_value_gain" and not (out / "mixedv").exists():
                from notes.lag_pq.confirm import Capture
                capture = Capture(pair[1])
                row = harness.run_item(model, tok, pair[0], capture, item)
                stats = pair[0].last_stats
                if stats["changed_v"]:
                    recall.paired_value_gain.verify(capture.packet, capture.restored, pairs["aligned_pair"][1], stats)
                    capture._write(out, row, "mixedv", "mixedv_capture", changed_v=stats["changed_v"])
                del capture
            elif args.layer_zero_key and not (out / "layerzero").exists():
                from notes.lag_pq.confirm import Capture
                capture = Capture(pair[1])
                row = harness.run_item(model, tok, pair[0], capture, item)
                if name == "aligned_pair":
                    baseline = capture
                else:
                    stats = pair[0].last_stats
                    recall.layer_zero_key.protected(baseline.restored, capture.restored, capture.packet, stats)
                    if stats["projected_heads"]:
                        capture._write(out, row, "layerzero", "layerzero_capture", changed_k=stats["changed_k"])
                    del baseline
                del capture
            elif name == "pair_detail" and not (out / "detail").exists():
                from notes.lag_pq.confirm import Capture
                capture = Capture(pair[1])
                row = harness.run_item(model, tok, pair[0], capture, item)
                if pair[0].last_stats["detail_pairs"]:
                    capture._write(out, row, "detail", "detail_capture")
                del capture
            elif ((name == "intact_boundary" and not (out / "boundary").exists()) or
                  (name == "fractional_carry" and not (out / "carry").exists())):
                from notes.lag_pq.confirm import Capture
                capture = Capture(pair[1])
                row = harness.run_item(model, tok, pair[0], capture, item)
                grid = pair[0].last_stats.get("sent_sha256")
                if grid != pairs["omitted_side"][0].last_stats.get("sent_sha256"):
                    sample = "carry" if name == "fractional_carry" else "boundary"
                    capture._write(out, row, sample, sample + "_capture", grid=grid)
                del capture
            elif ((name == "cross_step" and not (out / "cross").exists()) or
                  (name == "sparse_fit" and not (out / "rescue").exists())):
                from notes.lag_pq.confirm import Capture
                capture = Capture(pair[1])
                row = harness.run_item(model, tok, pair[0], capture, item)
                if name == "cross_step":
                    capture.save_cross(out, row, pair[0])
                else:
                    capture.save_rescue(out, row, pair[0])
                del capture
            else:
                row = harness.run_item(model, tok, *pair, item)
            if name in ("shared_adapter", "crossfit_values"):
                getattr(recall, name).check_features(*pair)
            harness.check_hooks(model)
            if stable:
                assert torch.are_deterministic_algorithms_enabled() == deterministic
                assert torch.is_deterministic_algorithms_warn_only_enabled() == warn_only
            assert row["kept_frac"] == 1 and not harness.ST["masks"] and harness.ST["observe"] is None
            assert row["id"] == item["id"] and row["orig"] == row["n"] * 147456 and row["nbytes"] > 0
            if base is not None:
                assert all(row[k] == base[k] for k in ("id", "n", "orig"))
            if name == "pq" and row["n"] >= 2106:
                assert row["nbytes"] <= row["n"] * 240
            if (args.separate and name in separation.CONTROLS) or (args.projected and name in projected.CONTROLS):
                assert row["orig"] <= row["nbytes"] < row["orig"] + 2**20
            elif args.rates:
                assert row["nbytes"] <= row["n"] * packet_cap(name)
            row["reference"] = None if base is None else base["score"]
            results[name].append(row)
            extra = {"details": pair[0].last_stats} if anchored and name in arms else {}
            record("item", arm=name, item_hash=digest, **extra, **{k: row[k] for k in
                   ("id", "n", "score", "reference", "orig", "nbytes", "t_compress", "t_decompress", "t_total")})
    if args.defer_reference:
        record("unpaired", count=len(results["marginal"]))
        return
    for name, rows in results.items():
        report(name, rows, fixed_per_arm.get(name, fixed))


def report(name, rows, fixed):
    assert len(rows) == 13
    for scope, subset in [("full", rows), ("actual_prefix", [r for r in rows if 4096 <= r["n"] <= 16384])]:
        full = sum(r["reference"] for r in subset)
        score = sum(r["score"] for r in subset)
        payload = sum(r["nbytes"] for r in subset)
        orig = sum(r["orig"] for r in subset)
        record("result", arm=name, scope=scope, count=len(subset), score=score, full=full, orig=orig,
               payload=payload, P=100 * score / full if full else None, ratio=orig / payload if payload else None,
               including_asset=orig / (payload + fixed), worst=max((r["t_total"] for r in subset), default=None))


if __name__ == "__main__":
    main()
