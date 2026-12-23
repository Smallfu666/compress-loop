import math

import torch

from notes.lag_pq import channel, distill, response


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


def factory(parent, name, cap, model=None):
    kinds = channel.PROFILES[name]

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
            self.last_stats.update(accepted=accept, fit=True, old_fit=a, old_check=b, new_fit=c, new_check=d)
            return body, code if accept else None

        def decompress(self, packet):
            body, code = packet
            return channel.apply(super().decompress(body), code, kinds)

    return Recall


def check():
    channel.check()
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
