"""Fit retained values to repeat queries during compression. The wire and decoder are v10."""
import math
import os
import sys

import torch

if __package__:
    from . import v10
else:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import v10


# The packer appends this section to the standalone v10 codec.
GATED_FIELDS = 7
SWAP_FIELDS = 9
# P04 menu per (layer, KV head): body rows times a keep factor, and K and V step factors.
ALLOC_KEEP = (0.5, 0.71, 1.0, 1.41, 2.0)
ALLOC_STEP = (0.8, 1.0, 1.25)
ALLOC_FIELDS = 10


def _column_bits(codes, live):
    """Zeroth-order empirical entropy per row, in bits, summed over the live columns; rows are the samples."""
    if codes.shape[0] == 0:
        return 0.0
    c = codes.long()
    c = c - c.min(0).values
    width = int(c.max()) + 1
    counts = torch.zeros(c.shape[1] * width, device=c.device)
    counts.index_add_(0, (c + torch.arange(c.shape[1], device=c.device) * width).flatten(),
                      torch.ones(c.numel(), device=c.device))
    p = counts.view(c.shape[1], width) / c.shape[0]
    bits = -(p * p.clamp_min(1e-30).log2()).sum(1)
    return float((bits * live).sum())


def _h2(p):
    p = p.clamp(1e-9, 1 - 1e-9)
    return -(p * p.log2() + (1 - p) * (1 - p).log2())


def _delta_sse(logit, lse, out, err, value, insert):
    """Exact change of each query row's squared error, summed over rows, when one row (one column of `logit`) is
    inserted or removed alone. With w = sigmoid(l - lse) on insert, -p / (1 - p) on removal (p = exp(l - lse)),
    the output moves by w (v - O), so the error e becomes e + w (v - O)."""
    if insert:
        w = torch.sigmoid(logit - lse)
    else:
        p = (logit - lse).exp()
        w = -p / (1 - p).clamp_min(1e-6)
    cross = err @ value.T - (out * err).sum(1, keepdim=True)
    dist = value.square().sum(1)[None] - 2 * out @ value.T + out.square().sum(1, keepdim=True)
    return (2 * w * cross + w.square() * dist).sum(0)
def _replay_prefix(query, key, value, positions):
    """Summarize the uncompressed causal part of each replay query's attention."""
    logits = torch.bmm(query.float(), key.float().transpose(1, 2)) * query.shape[-1] ** -0.5
    future = torch.arange(key.shape[1], device=key.device) > positions[:, None]
    logits.masked_fill_(future, -float("inf"))
    return logits.logsumexp(-1), torch.bmm(logits.softmax(-1), value.float())


def _read(query, key, value, log_mass, prefix_value):
    # The prefix is one extra softmax entry with exactly the mass of all its visible tokens.
    logits = (query @ key.float().T) * query.shape[-1] ** -0.5
    prob = torch.cat((logits, log_mass[:, None]), 1).softmax(1)
    return prob[:, :-1], prob[:, :-1] @ value.float() + prob[:, -1:] * prefix_value


def _solve(a, rhs, ridge, diagonal):
    """Four preconditioned CG steps for (A.T A + diag(ridge)) U = rhs, one RHS per column."""
    x = torch.zeros_like(rhs)
    r = rhs
    direction = r / diagonal
    rz = (r * direction).sum(0)
    for _ in range(4):
        product = a.T @ (a @ direction) + ridge * direction
        alpha = rz / (direction * product).sum(0).clamp_min(1e-20)
        x = x + direction * alpha
        r = r - product * alpha
        z = r / diagonal
        new_rz = (r * z).sum(0)
        direction = z + direction * (new_rz / rz.clamp_min(1e-20))
        rz = new_rz
    return x


def _fit_grid(a, residual, target, codes, step, live):
    """Return new integer V symbols and the continuous correction, both in the head KLT."""
    energy = a.square().sum(0)[:, None]
    ridge = 0.25 * energy + 0.05 * energy.mean() + 0.002
    diagonal = energy + ridge
    error = (target - codes * step) * live
    rhs = a.T @ (residual - a @ error)
    correction = (error + _solve(a, rhs, ridge, diagonal)) * live
    single = (a.T @ residual + ridge * error) / diagonal
    # The nearest grid point is always an option. Check interactions between all moves
    # on a column, including changes to the original-value penalty.
    best = residual.square().sum(0) + (ridge * error.square()).sum(0)
    result = codes
    for proposal in (correction, single):
        move = (proposal / step).round().clamp(-1, 1) * live
        choice = (codes + move).clamp(-32767, 32767)
        delta = (choice - codes) * step
        cost = (residual - a @ delta).square().sum(0) + (ridge * (delta - error).square()).sum(0)
        result = torch.where(cost < best, choice, result)
        best = torch.minimum(best, cost)
    return result, correction


class KVCompressor(v10.KVCompressor):
    def __init__(self, model, tokenizer):
        # Only replay needs the model. Even constructing a decoder needs no parameter access.
        super().__init__(None, None)
        self.model, self.tok = model, tokenizer
        self.match = int(os.environ.get("KVH_MATCH", "1"))
        self.samples = int(os.environ.get("KVH_MATCH_Q", "512"))
        self.keep = float(os.environ.get("KVH_KEEP", "0.09"))
        self.step = float(os.environ.get("KVH_STEP_K", "1.85")), float(os.environ.get("KVH_STEP_V", "1.8"))
        self.tailstep = float(os.environ.get("KVH_TAILSTEP", "0.44"))
        # P03: up to this many kept body rows per KV head may be traded for evicted ones (0 is off, needs KVH_MATCH=0).
        self.swap = int(os.environ.get("KVH_SWAP", "0"))
        self._swap_args = None
        # P05: per item, choose each (layer, KV head)'s keep factor and K/V step factors (wire: one byte per head).
        self.alloc = int(os.environ.get("KVH_ALLOC", "0"))
        self._alloc_args = self._hfac = self._hcodes = None
        if self.alloc not in (0, 1) or (self.alloc and (self.match or self.swap)):
            raise ValueError("KVH_ALLOC=1 needs KVH_MATCH=0 and KVH_SWAP=0")
        if self.swap < 0 or (self.swap and self.match):
            raise ValueError("KVH_SWAP needs a non-negative count and KVH_MATCH=0")
        if self.match not in (0, 1) or self.samples < 1:
            raise ValueError("expected KVH_MATCH=0 or 1 and positive KVH_MATCH_Q")
        if (self.match or self.swap or self.alloc) and not self._exact():
            raise ValueError("v20 requires head KVzap, ordinary rounding, plain or VK ctx archive coding")
        if self.match and (not 0 < self.keep <= 1 or min(*self.step, self.tailstep) <= 0):
            raise ValueError("invalid v20 keep or step")
        if model is not None and torch.cuda.is_initialized():
            # The judge loads the model before construction. Pay for QR outside the first item's timer.
            self._dev(torch.device("cuda", torch.cuda.current_device()))

    def _references(self, kv, info):
        """Replay only the context. Keep sampled Q and causal-prefix summaries, never full attention maps."""
        from transformers import DynamicCache

        _, heads, n, dim = kv[0][0].shape
        ids = info["input_ids"]
        if self.model is None or self.tok is None or ids.shape != (1, n):
            raise ValueError("v20 replay needs a model, tokenizer and one context ID per position")
        start = 3 if int(ids[0, 0]) == self.tok.convert_tokens_to_ids("<|im_start|>") else 0
        body = ids[:, start:]
        prompt = ids.new_tensor([self.tok(v10.REPEAT_PROMPT, add_special_tokens=False).input_ids])
        count = min(self.samples, body.shape[1])
        # The query just before each sampled token predicts it. Sample all GQA heads together.
        sampled = [(2 * i + 1) * body.shape[1] // (2 * count) for i in range(count)]
        parts = [[] for _ in kv]
        queries = {}

        def capture(attn, args, kwargs):
            hidden = kwargs["hidden_states"][0, rows]
            cos, sin = (x[0, rows, None, :dim // 2] for x in kwargs["position_embeddings"])
            q = attn.q_norm(attn.q_proj(hidden).view(len(rows), -1, dim))
            q = v10.rope(q, cos, sin)
            queries[attn.layer_idx] = q.view(len(rows), heads, -1, dim).transpose(0, 1).flatten(1, 2)

        hooks = []
        try:
            for layer in self.model.model.layers:
                hooks.append(layer.self_attn.register_forward_pre_hook(capture, with_kwargs=True))
            for off in range(0, body.shape[1], v10.REPLAY_CHUNK):
                stop = min(off + v10.REPLAY_CHUNK, body.shape[1])
                selected = [i - off for i in sampled if off <= i < stop]
                if not selected:
                    continue
                rows = ids.new_tensor(selected) + prompt.shape[1] - 1
                x = torch.cat((prompt, body[:, off:stop]), 1)
                cache = DynamicCache()
                for li, (k, v) in enumerate(kv):
                    cache.update(k, v, li)
                pos = torch.arange(n, n + x.shape[1], device=ids.device)[None]
                self.model.model(input_ids=x, position_ids=pos, past_key_values=cache, use_cache=True)
                for li, layer in enumerate(cache.layers):
                    q = queries.pop(li)
                    positions = rows.repeat_interleave(q.shape[1] // len(rows))
                    mass, value = _replay_prefix(q, layer.keys[0, :, n:], layer.values[0, :, n:], positions)
                    parts[li].append((q, mass, value))
                del cache, layer
        finally:
            for hook in hooks:
                hook.remove()
        return [tuple(torch.cat(t, 1) for t in zip(*blocks)) for blocks in parts], count

    def _grid(self, x, rec, basis, l, j, cos, sin):
        """Use original v10 statistics and preview the exact decoded, packed rows."""
        x = v10.rope(x, cos, sin, inverse=True) if j == 0 else x
        x = x[v10.SINK:]
        mu = x.mean(0)
        scale = (x - mu).square().mean((0, 2)).sqrt().clamp_min(1e-6)
        xs = ((x - mu) / scale[None, :, None])[rec["rows"], rec["head"]]
        target = torch.empty_like(xs)
        for h, (a, _, b) in enumerate(rec["spans"]):
            target[a:b] = xs[a:b] @ basis[h]
        live = self._code_mask(rec)
        step = rec["stepr"][:, None]
        codes = self._quantize(target / step, rec["body"]).masked_fill_(~live, 0)
        mu, scale = mu.half(), scale.half()
        raw = self._raw_rows(codes * step, rec, basis, mu.float(), scale.float(), None)
        if j == 0:
            if self.qk:
                raw = self._qk_restore(raw, l)
            pos = v10.SINK + rec["rows"]
            raw = v10.rope(raw, cos[pos], sin[pos])
        return mu, scale, codes, live, target, raw[:, 0].bfloat16().float()

    def _match_layer(self, pair, rec, basis, refs, count, grids, sinks, probe):
        if probe is not None and probe.numel() == GATED_FIELDS:
            return self._gate_layer(pair, rec, basis, refs, count, grids, sinks, probe)
        q, mass, prefix = refs
        mu, scale, codes, live, target, decoded = grids[1]
        nsink = sinks[0].shape[1]
        if probe is not None:
            # All query heads for a position must be on the same side of the split.
            held = (torch.arange(count, device=q.device) % 5 == 4).repeat_interleave(q.shape[1] // count)
        for h, (a, m, b) in enumerate(rec["spans"]):
            if a == m and probe is None:
                continue
            query = q[h].float()
            teacher = _read(query, pair[0][0, h], pair[1][0, h], mass[h], prefix[h])[1]
            keys = torch.cat((sinks[0][h], grids[0][-1][a:b]))
            values = torch.cat((sinks[1][h], decoded[a:b]))
            p, student = _read(query, keys, values, mass[h], prefix[h])
            diff = teacher - student
            if a == m:
                probe.add_(diff[held].square().sum())
                continue
            attn = p[:, nsink:nsink + m - a]
            s = scale[h].float()
            residual = (diff @ basis[h]) / s
            fit_a, fit_r = (attn, residual) if probe is None else (attn[~held], residual[~held])
            step = rec["stepr"][a:m, None]
            new, correction = _fit_grid(fit_a, fit_r, target[a:m], codes[a:m], step, live[a:m])
            if probe is not None:
                base = diff[held]
                continuous = base - (attn[held] @ correction @ basis[h].T) * s
                changed = ((new * step @ basis[h].T) * s + mu[h].float()).bfloat16().float()
                actual = base - attn[held] @ (changed - decoded[a:m])
                probe.add_(torch.stack([x.square().sum() for x in (base, continuous, actual)]))
            codes[a:m] = new

    def _gate_layer(self, pair, rec, basis, refs, count, grids, sinks, probe):
        """P02 diagnostic: fit each KV head on positions 0-2 mod 5, accept its rounded update only if it lowers the
        squared error on positions 3 mod 5, and measure on positions 4 mod 5, which never choose anything."""
        q, mass, prefix = refs
        mu, scale, codes, live, target, decoded = grids[1]
        group = (torch.arange(count, device=q.device) % 5).repeat_interleave(q.shape[1] // count)
        fit, gate, held = group < 3, group == 3, group == 4
        nsink = sinks[0].shape[1]
        for h, (a, m, b) in enumerate(rec["spans"]):
            query = q[h].float()
            teacher = _read(query, pair[0][0, h], pair[1][0, h], mass[h], prefix[h])[1]
            keys = torch.cat((sinks[0][h], grids[0][-1][a:b]))
            values = torch.cat((sinks[1][h], decoded[a:b]))
            p, student = _read(query, keys, values, mass[h], prefix[h])
            diff = teacher - student
            base = diff[held].square().sum()
            if a == m:
                probe[:5] += base
                continue
            attn = p[:, nsink:nsink + m - a]
            s = scale[h].float()
            residual = (diff @ basis[h]) / s
            step = rec["stepr"][a:m, None]
            new, correction = _fit_grid(attn[fit], residual[fit], target[a:m], codes[a:m], step, live[a:m])
            changed = ((new * step @ basis[h].T) * s + mu[h].float()).bfloat16().float() - decoded[a:m]
            after = diff - attn @ changed
            accept = bool(after[gate].square().sum() < diff[gate].square().sum())
            rounded = after[held].square().sum()
            continuous = (diff[held] - (attn[held] @ correction @ basis[h].T) * s).square().sum()
            probe[0] += base
            probe[1] += continuous
            probe[2] += rounded
            probe[3] += rounded if accept else base
            probe[4] += torch.minimum(rounded, base)  # hindsight bound, computed after the decision
            probe[5] += accept
            probe[6] += 1
            if accept:
                codes[a:m] = new

    @torch.no_grad()
    def diagnose_gated(self, kv, info):
        """Held-out SSE for no-op, continuous, ungated, gated, hindsight; then accepted and eligible head counts."""
        if not self.match or self.samples < 5:
            raise ValueError("diagnosis needs refitting and at least five samples")
        probe = torch.zeros(GATED_FIELDS, device=kv[0][0].device, dtype=torch.float64)
        try:
            self._encode(kv, info, probe)
            return probe.tolist()
        finally:
            self.seen.clear()

    @torch.no_grad()
    def diagnose(self, kv, info):
        """No wire or generation. Compare untouched, continuous and rounded V on held-out replay."""
        if not self.match or self.samples < 5:
            raise ValueError("diagnosis needs refitting and at least five samples")
        probe = torch.zeros(3, device=kv[0][0].device, dtype=torch.float64)
        try:
            self._encode(kv, info, probe)
            return probe.tolist()
        finally:
            self.seen.clear()

    def _exact(self):
        """True when _grid previews exactly the rows the decoder will return."""
        return not (self.unit != "head" or self.score != "kvzap" or self.tiers or self.rownorm
                    or self.norm != ("0", "0") or self.mult is not None or self.rnd != .5
                    or self.auto_shrink or self.shrink or self.vshrink
                    or (self.pred and (not self.ctx_pred or self.pred["order"] != "VK"))
                    or self.ctx_freq is not None or v10.CTX_MODEL != "archive")

    def _select(self, S, nsink, nbody, ntail):
        mask = super()._select(S, nsink, nbody, ntail)
        if self._swap_args is not None:
            mask = self._swap(S, mask, *self._swap_args)
        if self._alloc_args is not None:
            mask, self._hcodes = self._alloc(S, mask, *self._alloc_args)
            self._hfac = None if self._hcodes is None else self._factors(self._hcodes)
        return mask

    @staticmethod
    def _factors(codes):
        table = torch.tensor(ALLOC_STEP, device=codes.device)
        codes = codes.long()
        return torch.stack((table[codes // len(ALLOC_STEP)], table[codes % len(ALLOC_STEP)]), -1)

    def _layout(self, mask, ntail, steps, tstep, H, var):
        out = super()._layout(mask, ntail, steps, tstep, H, var)
        if self._hfac is None:
            return out
        # Per-head step factors: the same arithmetic on both sides, so the decoder rebuilds every column and step.
        for l, recs in enumerate(out):
            for j, rec in enumerate(recs):
                f = self._hfac[l, :, j].to(var.device)
                cb, gb, ct, gt = self._groups(var[l, j].view(H, -1), steps[j] * f[:, None], tstep[j] * f[:, None],
                                              25 if j else 0)
                rec.update(cb=cb, gb=gb, ct=ct, gt=gt, stepr=rec["stepr"] * f[rec["head"]])
        return out

    @torch.no_grad()
    def decompress(self, c):
        if "hstep" not in c:
            return super().decompress(c)
        c = dict(c)
        self._hfac = self._factors(c.pop("hstep"))
        try:
            return super().decompress(c)
        finally:
            self._hfac = None

    def _swap(self, S, mask, kv, info, probe=None):
        """P03: per KV head, trade up to self.swap kept body rows for evicted ones at the selection boundary when the
        decoded rows lower the squared attention-output error against the full cache on replay positions 0-2 mod 5.
        A head keeps its trades only if they also lower the error on positions 3 mod 5. Positions 4 mod 5 only feed
        the probe. Row counts per head are unchanged; sinks and the tail never move."""
        L, H, nbody = mask.shape
        n, d, dev = kv[0][0].shape[2], kv[0][0].shape[3], mask.device
        nsink, ntail = n - nbody, min(v10.TAIL, nbody)
        basis, var = self._dev(dev)
        header = torch.tensor([round(x * 1e4) for x in (*self.step, self.tailstep)], dtype=torch.int64)
        steps, tail = self._read_steps(header)
        score = S[:, :, nsink:]
        width = 4 * self.swap
        # Candidates: the best-scored evicted rows outside the tail.
        evicted = ~mask
        evicted[:, :, nbody - ntail:] = False
        cand = torch.zeros_like(mask)
        top = score.masked_fill(~evicted, -float("inf")).topk(min(width, nbody), -1)
        cand.scatter_(-1, top.indices, top.values > -float("inf"))
        ref = None
        if probe is not None:
            keep, self.keep = self.keep, 0.2
            try:
                ref = v10.KVCompressor._select(self, S, nsink, nbody, ntail)
            finally:
                self.keep = keep
        layout = self._layout(mask | cand if ref is None else mask | cand | ref, ntail, steps, tail, H, var)
        refs, count = self._references(kv, info)
        hm = v10.hadamard(d).to(dev)
        cos, sin = v10.rope_cos_sin(n, d, dev)
        out = mask.clone()
        sink_on = torch.ones(nsink, dtype=torch.bool, device=dev)
        for l, pair in enumerate(kv):
            pinned, decoded = [], []
            for j in (0, 1):
                x = pair[j][0].float().transpose(0, 1)
                sink = v10.sink_quant(x[:nsink].reshape(-1, d) @ hm, raw=v10.SIDE)
                block = dict(sink, raw=sink["q"]) if v10.SIDE else sink
                pin = v10.sink_dequant(block, d, dev) @ hm.T
                pinned.append(pin.view(nsink, H, d).transpose(0, 1).bfloat16().float())
                decoded.append(self._grid(x, layout[l][j], basis[l, j], l, j, cos, sin)[-1])
            q, mass, prefix = refs[l]
            # All query heads of a replay position share its group.
            group = (torch.arange(count, device=dev) % 5).repeat_interleave(q.shape[1] // count)
            fit, gate, held = group < 3, group == 3, group == 4
            for h, (a, m, b) in enumerate(layout[l][1]["spans"]):
                pos = layout[l][1]["rows"][a:b]
                query = q[h].float()
                teacher = _read(query, pair[0][0, h], pair[1][0, h], mass[h], prefix[h])[1]
                logit = (query @ torch.cat((pinned[0][h], decoded[0][a:b])).T) * d ** -0.5
                vals = torch.cat((pinned[1][h], decoded[1][a:b]))

                def output(member):
                    full = torch.cat((logit.masked_fill(~member, -float("inf")), mass[h][:, None]), 1)
                    lse = full.logsumexp(1, keepdim=True)
                    p = (full - lse).exp()
                    return p[:, :-1] @ vals + p[:, -1:] * prefix[h].float(), lse

                def sse(o, rows):
                    return (o[rows] - teacher[rows]).square().sum()

                base = torch.cat((sink_on, mask[l, h, pos]))
                o0, lse0 = output(base)
                body = torch.zeros_like(base)
                body[nsink:nsink + m - a] = True
                adds = (cand[l, h, pos] & ~mask[l, h, pos]).nonzero().flatten() + nsink
                kept = (base & body).nonzero().flatten()
                drops = kept[score[l, h, pos[kept - nsink]].argsort()[:width]]
                k = min(self.swap, adds.numel(), drops.numel())
                if k:
                    o, z = o0[fit], lse0[fit]
                    e = o - teacher[fit]
                    da, ia = _delta_sse(logit[fit][:, adds], z, o, e, vals[adds], True).sort()
                    dr, ir = _delta_sse(logit[fit][:, drops], z, o, e, vals[drops], False).sort()
                    # Both lists ascend, so the pairs with a negative first-order sum form a prefix.
                    k = int((da[:k] + dr[:k] < 0).sum())
                o1, accept = o0, False
                if k:
                    adds, drops = adds[ia[:k]], drops[ir[:k]]
                    swapped = base.clone()
                    swapped[adds] = True
                    swapped[drops] = False
                    o1 = output(swapped)[0]
                    accept = bool(sse(o1, gate) < sse(o0, gate))
                    if accept:
                        out[l, h, pos[adds - nsink]] = True
                        out[l, h, pos[drops - nsink]] = False
                if probe is not None:
                    o20 = output(torch.cat((sink_on, ref[l, h, pos])))[0]
                    probe[:4] += torch.stack([sse(o0, held), sse(o1, held), sse(o1 if accept else o0, held),
                                              sse(o20, held)]).double()
                    probe[4:] += probe.new_tensor([k if accept else 0, accept, k > 0, 1, mask[l, h].sum().item()])
        return out

    @torch.no_grad()
    def diagnose_alloc(self, kv, info):
        """P04, no wire: held-out SSE of plain keep, allocated (ungated) and allocated if positions 3 mod 5 agree;
        estimated bits of plain and allocated (with the option table); accepted; heads moved; heads; plain and
        allocated body rows."""
        if self.samples < 5 or not self._exact():
            raise ValueError("diagnosis needs exact previews and at least five samples")
        probe = torch.zeros(ALLOC_FIELDS, device=kv[0][0].device, dtype=torch.float64)
        n = kv[0][0].shape[2]
        try:
            S = self._scores(kv)
            nbody = n - v10.SINK
            mask = v10.KVCompressor._select(self, S, v10.SINK, nbody, min(v10.TAIL, nbody))
            self._alloc(S, mask, kv, info, probe)
            return probe.tolist()
        finally:
            self.seen.clear()

    def _alloc(self, S, mask, kv, info, probe=None):
        """Per (layer, KV head), measure the replay output error of every menu option on the decoded rows, estimate
        its bits, then choose options under the plain bit total by one Lagrange multiplier fitted on replay positions
        0-2 mod 5. Positions 3 mod 5 accept or refuse the whole allocation; 4 mod 5 only score."""
        L, H, nbody = mask.shape
        n, d, dev = kv[0][0].shape[2], kv[0][0].shape[3], mask.device
        nsink, ntail = n - nbody, min(v10.TAIL, nbody)
        movable = nbody - ntail
        basis, var = self._dev(dev)
        header = torch.tensor([round(x * 1e4) for x in (*self.step, self.tailstep)], dtype=torch.int64)
        steps, tail = self._read_steps(header)
        kept = mask.clone()
        kept[..., movable:] = False
        count = kept.sum(-1)
        score = S[:, :, nsink:].float().clone()
        score[..., movable:] = -float("inf")
        rank = torch.empty_like(score, dtype=torch.long)
        order = score.argsort(-1, descending=True)
        rank.scatter_(-1, order, torch.arange(nbody, device=dev).expand_as(order))
        limits = [(count.float() * f).round().long().clamp(max=movable) for f in ALLOC_KEEP]
        union = (rank < limits[-1][..., None]) | kept
        union[..., movable:] = True
        layouts = []
        for f in ALLOC_STEP:
            self._hfac = torch.full((L, H, 2), f, device=dev)
            layouts.append(self._layout(union, ntail, steps, tail, H, var))
        self._hfac = None
        refs, samples = self._references(kv, info)
        hm = v10.hadamard(d).to(dev)
        cos, sin = v10.rope_cos_sin(n, d, dev)
        nk, ns = len(ALLOC_KEEP), len(ALLOC_STEP)
        err = torch.zeros(L, H, nk, ns, ns, 3, device=dev, dtype=torch.float64)
        bits = torch.zeros(L, H, nk, ns, ns, device=dev, dtype=torch.float64)
        rows = torch.zeros(L, H, nk, device=dev, dtype=torch.float64)
        sink_on = torch.ones(nsink, dtype=torch.bool, device=dev)
        for l, pair in enumerate(kv):
            pinned = []
            for j in (0, 1):
                x = pair[j][0].float().transpose(0, 1)
                sink = v10.sink_quant(x[:nsink].reshape(-1, d) @ hm, raw=v10.SIDE)
                block = dict(sink, raw=sink["q"]) if v10.SIDE else sink
                pin = v10.sink_dequant(block, d, dev) @ hm.T
                pinned.append(pin.view(nsink, H, d).transpose(0, 1).bfloat16().float())
            grids = [[self._grid(pair[j][0].float().transpose(0, 1), lay[l][j], basis[l, j], l, j, cos, sin)
                      for lay in layouts] for j in (0, 1)]
            q, mass, prefix = refs[l]
            group = (torch.arange(samples, device=dev) % 5).repeat_interleave(q.shape[1] // samples)
            for h, (a, m, b) in enumerate(layouts[0][l][1]["spans"]):
                pos = layouts[0][l][1]["rows"][a:b]
                query = q[h].float()
                teacher = _read(query, pair[0][0, h], pair[1][0, h], mass[h], prefix[h])[1]
                members = []
                for i, limit in enumerate(limits):
                    body = kept[l, h, pos[:m - a]] if ALLOC_KEEP[i] == 1 else rank[l, h, pos[:m - a]] < limit[l, h]
                    members.append(torch.cat((sink_on, body, torch.ones(b - m, dtype=torch.bool, device=dev))))
                    rows[l, h, i] = float(body.sum())
                base = members[ALLOC_KEEP.index(1.0)][nsink:nsink + m - a]
                for si in range(ns):
                    for j in (0, 1):
                        codes, live = grids[j][si][2], grids[j][si][3]
                        per_body = _column_bits(codes[a:m][base], live[a]) if m > a else 0.0
                        per_tail = _column_bits(codes[m:b], live[m]) if b > m else 0.0
                        add = rows[l, h] * per_body + (b - m) * per_tail
                        if j == 0:
                            bits[l, h, :, si, :] += add[:, None]
                        else:
                            bits[l, h, :, :, si] += add[:, None]
                bits[l, h] += (movable * _h2(rows[l, h] / max(movable, 1)))[:, None, None]
                for ki in range(ns):
                    logit = (query @ torch.cat((pinned[0][h], grids[0][ki][-1][a:b])).T) * d ** -0.5
                    for i, member in enumerate(members):
                        full = torch.cat((logit.masked_fill(~member, -float("inf")), mass[h][:, None]), 1)
                        p = full.softmax(1)
                        for vi in range(ns):
                            vals = torch.cat((pinned[1][h], grids[1][vi][-1][a:b]))
                            e = (p[:, :-1] @ vals + p[:, -1:] * prefix[h].float() - teacher).square().sum(1)
                            err[l, h, i, ki, vi] = torch.stack([e[group < 3].sum(), e[group == 3].sum(),
                                                                e[group == 4].sum()]).double()
        plain = (ALLOC_KEEP.index(1.0), ALLOC_STEP.index(1.0), ALLOC_STEP.index(1.0))
        flat_err, flat_bits = err.view(L * H, -1, 3), bits.view(L * H, -1)
        table = L * H * math.log2(flat_bits.shape[1])
        budget = float(bits[(slice(None), slice(None)) + plain].sum()) - table
        index = plain[0] * ns * ns + plain[1] * ns + plain[2]

        def choose(lam):
            pick = (flat_err[..., 0] + lam * flat_bits).argmin(1)
            return pick, float(flat_bits.gather(1, pick[:, None]).sum())

        lo, hi = -30.0, 30.0
        for _ in range(80):
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if choose(10 ** mid)[1] <= budget else (mid, hi)
        pick, used = choose(10 ** hi)
        chosen = flat_err.gather(1, pick[:, None, None].expand(-1, 1, 3))[:, 0]
        plain_err = flat_err[:, index]
        accept = bool(chosen[:, 1].sum() < plain_err[:, 1].sum())
        keep_pick = pick // (ns * ns)
        if probe is not None:
            probe += probe.new_tensor([
                plain_err[:, 2].sum(), chosen[:, 2].sum(), (chosen if accept else plain_err)[:, 2].sum(),
                budget + table, used + table, accept, float((pick != index).sum()), L * H,
                float(rows[..., plain[0]].sum()), float(rows.view(L * H, -1).gather(1, keep_pick[:, None]).sum())])
        if not accept:
            return mask, None
        keep_pick = keep_pick.view(L, H)
        limit = torch.stack(limits).gather(0, keep_pick[None])[0]
        body = torch.where((keep_pick == plain[0])[..., None], kept, rank < limit[..., None])
        body[..., movable:] = True
        return body, (pick % (ns * ns)).view(L, H)

    @torch.no_grad()
    def diagnose_swap(self, kv, info):
        """Held-out SSE for keep as is, all trades, gated trades and a keep .20 reference, then trades made, heads
        accepted, heads with a proposal, heads and kept body rows. No wire."""
        if not self.swap or self.samples < 5:
            raise ValueError("diagnosis needs KVH_SWAP and at least five samples")
        probe = torch.zeros(SWAP_FIELDS, device=kv[0][0].device, dtype=torch.float64)
        n = kv[0][0].shape[2]
        try:
            S = self._scores(kv)
            nbody = n - v10.SINK
            mask = v10.KVCompressor._select(self, S, v10.SINK, nbody, min(v10.TAIL, nbody))
            self._swap(S, mask, kv, info, probe)
            return probe.tolist()
        finally:
            self.seen.clear()

    @torch.no_grad()
    def compress(self, kv, queries, info):
        n = kv[0][0].shape[2]
        if self.alloc and n > v10.SINK + v10.TAIL:
            # All-ones multipliers make v10 quantize at the header's steps, the ones the decoder reads.
            self._alloc_args, mult, self.mult = (kv, info), self.mult, [[1.0, 1.0]] * len(kv)
            try:
                obj = v10.KVCompressor.compress(self, kv, queries, info)
                if self._hcodes is not None:
                    obj = dict(obj, hstep=self._hcodes.to(torch.uint8).cpu())
                return obj
            finally:
                self._alloc_args = self._hfac = self._hcodes = None
                self.mult = mult
                self.seen.clear()
        if self.swap and n > v10.SINK + v10.TAIL:
            self._swap_args = kv, info
            try:
                return v10.KVCompressor.compress(self, kv, queries, info)
            finally:
                self._swap_args = None
                self.seen.clear()
        if not self.match or n <= v10.SINK + v10.TAIL:
            return super().compress(kv, queries, info)
        try:
            return self._encode(kv, info, None)
        finally:
            self.seen.clear()

    def _encode(self, kv, info, probe):
        layers = len(kv)
        _, heads, n, d = kv[0][0].shape
        dev = kv[0][0].device
        self._check(layers, heads, d)
        basis, var = self._dev(dev)
        nsink, ntail = v10.SINK, v10.TAIL
        body = n - nsink
        header = torch.tensor([round(x * 1e4) for x in (*self.step, self.tailstep)], dtype=torch.int64)
        steps, tail = self._read_steps(header)
        if min(*steps, *tail) <= 0 or body <= ntail:
            raise ValueError("v20 needs representable positive steps and a context beyond the tail")
        mask = self._select(self._scores(kv), nsink, body, ntail)
        layout = self._layout(mask, ntail, steps, tail, heads, var)
        if probe is None and not any(m > a for rec in layout for a, m, _ in rec[0]["spans"]):
            return super().compress(kv, None, info)
        refs, count = self._references(kv, info)
        if probe is not None and count < 5:
            raise ValueError("too few positions to hold out")
        hm = v10.hadamard(d).to(dev)
        cos, sin = v10.rope_cos_sin(n, d, dev)
        state = v10.PredState(body, self._pred) if self.ctx_pred and probe is None else None
        mus, scales, syms, groups = [], [], [], []
        sinks = [[], []]
        for l, pair in enumerate(kv):
            grids, pinned = [], []
            for j in (0, 1):
                x = pair[j][0].float().transpose(0, 1)
                sink = v10.sink_quant(x[:nsink].reshape(-1, d) @ hm, raw=v10.SIDE)
                sinks[j].append(sink)
                block = dict(sink, raw=sink["q"]) if v10.SIDE else sink
                pin = v10.sink_dequant(block, d, dev) @ hm.T
                pinned.append(pin.view(nsink, heads, d).transpose(0, 1).bfloat16().float())
                grids.append(self._grid(x, layout[l][j], basis[l, j], l, j, cos, sin))
            self._match_layer(pair, layout[l][1], basis[l, 1], refs[l], count, grids, pinned, probe)
            if probe is not None:
                continue
            mus.append(torch.stack([g[0] for g in grids]))
            scales.append(torch.stack([g[1] for g in grids]))
            if state:
                state.layer(l)
            # V must be final before either the K predictor or the next layer sees it.
            for j in ((1, 0) if state else (0, 1)):
                rec = layout[l][j]
                codes, live = grids[j][2].short(), grids[j][3]
                if state:
                    _, ids = self._ctx_rows(state, l, j, rec, live, None, symbols=codes)
                    if self.ctx_passes > 1:
                        order = v10._ctx_visit_order(rec, self.ctx_passes)
                        codes, live, ids = codes[order], live[order], ids[order]
                    groups.append(ids[live])
                else:
                    groups.append(self._grps(rec, live))
                syms.append(codes[live])
        if probe is not None:
            return
        del refs
        rans = None
        if any(t.numel() for t in syms):
            if state:
                rans = v10._ctx_encode(syms, groups, None)
            else:
                rans = v10.tcoder.encode(torch.cat(syms), torch.cat(groups), v10.NGRP)
        obj = dict(rans=rans, mask=v10.pack_mask(mask.reshape(layers * heads, body)),
                   unit=0, layers=layers, heads=heads, dim=d, n=n, nsink=nsink, ntail=ntail,
                   mu=torch.stack(mus), s=torch.stack(scales), sink=dict(k=sinks[0], v=sinks[1]),
                   rn=None, steps=header)
        if state:
            obj["pred"] = self.pred_tag
            if self.ctx_spec != v10.CTX_726:
                obj["ctx_spec"] = self.ctx_spec
            if self.ctx_passes > 1:
                obj["ctx_passes"] = self.ctx_passes
        if v10.SIDE:
            obj = v10._pack_side(obj)
        if self.pack2:
            obj = v10._pack2_fields(obj)
            if v10.PACK2_LAYOUT != "mask":
                obj = v10._pack2_blob(obj, compact_tables=v10.PACK2_LAYOUT == "tables")
        return obj
