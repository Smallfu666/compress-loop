import hashlib
import math

import torch

from notes.lag_pq import channel, distill, response


SHRINK = ("copy_min", "copy_kl")
STABLE = {"stable_full": "copy_both", "stable_min": "copy_min", "stable_kl": "copy_kl"}
PROFILES = (*channel.PROFILES, *SHRINK, *STABLE)


def _retains(old, full, candidate):
    return all(before - now >= .5 * (before - after)
               for before, after, now in zip(old, full, candidate, strict=True))


def _select(name, code, decoded, losses, old, full, model, kv, ids):
    tail = ids[:, -64:]
    teacher = distill._log_probs(model, kv, tail)[0] if name == "copy_kl" else None
    choices = []
    for scale in (.25, .5, 1.):
        proposal = channel.pack(channel.offsets(code) * scale) if scale < 1 else code
        cache = channel.apply(decoded, proposal, channel.PROFILES["copy_both"])
        result = losses(cache) if scale < 1 else full
        if not all(map(math.isfinite, result)):
            raise ValueError("nonfinite scaled recall loss")
        if not _retains(old, full, result):
            continue
        if teacher is None:
            return proposal, scale, result
        kl = float(distill._kl(teacher, distill._log_probs(model, cache, tail)[0]))
        if not math.isfinite(kl):
            raise ValueError("nonfinite tail divergence")
        choices.append((kl, scale, proposal, result))
    _, scale, proposal, result = min(choices, key=lambda x: x[:2])
    return proposal, scale, result


def _probes(ids):
    bins = torch.arange(16, device=ids.device)
    starts = 1 + bins * (ids.size(1) - 65) // 16
    spans = ids[0, starts[:, None] + bins[:8]]
    return spans[::2].reshape(1, 64), spans[1::2].reshape(1, 64)


def _read(log_probs, ids):
    # The fourth token in each span predicts the fifth, through the seventh predicting the eighth.
    rows = log_probs.reshape(8, 8, -1)[:, 3:7]
    return rows.gather(2, ids.reshape(8, 8)[:, 4:, None]).squeeze(-1)


def _loss(teacher, student):
    return (teacher - student).clamp_min(0).square().mean()


def _fit(model, decoded, ids, teacher, kinds):
    offsets = torch.zeros(len(decoded), len(kinds), 8, 128, device=ids.device, requires_grad=True)
    for step in (.04, .03, .025, .02, .015, .01):
        with torch.enable_grad():
            trial = channel.transform(decoded, offsets, kinds)
            logits, _ = distill._log_probs(model, trial, ids, track_cache=True)
            loss = _loss(teacher, _read(logits, ids))
            grad, = torch.autograd.grad(loss, offsets)
        del trial, logits, loss
        if not torch.isfinite(grad).all():
            raise ValueError("nonfinite channel gradient")
        offsets.sub_(step * grad.sign())
    return channel.pack(offsets)


def _stable_fit(model, decoded, ids, teacher, kinds):
    enabled = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        return _fit(model, decoded, ids, teacher, kinds)
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn)


def factory(parent, name, cap, model=None):
    policy = STABLE.get(name, name)
    kinds = channel.PROFILES["copy_both" if policy in SHRINK else policy]

    class Recall(parent):
        @torch.no_grad()
        def compress(self, kv, queries, info):
            body = super().compress(kv, queries, info)
            n = body[0][0]
            self.last_stats.update(accepted=False, fit=False, over_budget=False)
            if n < 193:
                return body, None
            decoded = super().decompress(body)
            fit, check = _probes(info["input_ids"])

            def read(cache, ids):
                return _read(distill._log_probs(model, cache, ids)[0], ids)

            target = read(kv, fit)
            if name in STABLE:
                code = _stable_fit(model, decoded, fit, target, kinds)
                self.last_stats.update(full_sha256=hashlib.sha256(code.numpy().tobytes()).hexdigest())
            else:
                code = _fit(model, decoded, fit, target, kinds)
            if response._size((body, code)) > cap * n:
                self.last_stats.update(over_budget=True)
                return body, None
            trial = channel.apply(decoded, code, kinds)
            held = read(kv, check)

            def losses(cache):
                return float(_loss(target, read(cache, fit))), float(_loss(held, read(cache, check)))

            a, b = losses(decoded)
            c, d = losses(trial)
            if not all(map(math.isfinite, (a, b, c, d))):
                raise ValueError("nonfinite recall loss")
            accept = c < a and d < b
            if accept and policy in SHRINK:
                self.last_stats.update(full_fit=c, full_check=d)
                code, scale, (c, d) = _select(policy, code, decoded, losses, (a, b), (c, d),
                                              model, kv, info["input_ids"])
                self.last_stats.update(scale=scale)
                assert response._size((body, code)) <= cap * n
            self.last_stats.update(accepted=accept, fit=True, old_fit=a, old_check=b, new_fit=c, new_check=d)
            if accept and name in STABLE:
                self.last_stats.update(sent_sha256=hashlib.sha256(code.numpy().tobytes()).hexdigest())
            return body, code if accept else None

        def decompress(self, packet):
            body, code = packet
            return channel.apply(super().decompress(body), code, kinds)

    return Recall


def check():
    channel.check()
    assert _retains((4., 8.), (2., 4.), (3., 6.))
    assert not _retains((4., 8.), (2., 4.), (2., 6.1))
    q = torch.tensor([-.08, -.04, .04, .08])
    for scale in (.25, .5, 1.):
        shrunk = channel.pack(channel.offsets(channel.pack(q)) * scale)
        assert torch.equal(shrunk, channel.pack(q * scale))
    for n in (193, 355):
        a, b = _probes(torch.arange(n, device="cuda")[None])
        ids = torch.stack((a.view(8, 8), b.view(8, 8)), 1).reshape(16, 8)
        assert ids[0, 0] == 1 and ids[-1, -1] < n - 64
        assert (ids.diff(dim=1) == 1).all() and (ids[1:, 0] > ids[:-1, -1]).all()
    ids = torch.arange(64, device="cuda")[None]
    logits = torch.eye(64, device="cuda").roll(1, 1)[None]
    pred = _read(logits, ids)
    assert pred.shape == (8, 4) and (pred == 1).all()
    assert _loss(pred, pred * 2) == 0 and _loss(pred, pred * 0) == 1
