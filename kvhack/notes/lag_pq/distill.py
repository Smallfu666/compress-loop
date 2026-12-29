import torch
from transformers import DynamicCache

from notes.lag_pq import response, signs, write_distill


PROFILES = ("error_v", "tail_kl", "spread_kl")


def _probes(ids, name):
    if name == "tail_kl":
        return ids[:, -64:]
    offsets = torch.arange(8, device=ids.device)
    starts = 1 + offsets * (ids.size(1) - 64 - 9) // 7
    return ids[:, (starts[:, None] + offsets).flatten()]


def _logits(model, kv, ids, *, grad=False, track_cache=False, position_ids=None, attention_mask=None, writes=None,
            append_positions=None):
    cache = DynamicCache() if writes is None else write_distill.WriteCache()
    end = -64
    if append_positions is not None:
        assert writes is None and position_ids is None and attention_mask is None
        end = kv[0][0].size(2)
        position_ids = append_positions
    values = []
    for i, (k, v) in enumerate(kv):
        key, val = k[:, :, :end].contiguous(), v[:, :, :end].contiguous()
        values.append(val if track_cache else val.detach().requires_grad_(grad))
        cache.update(key if track_cache else key.detach(), values[-1], i)
    if append_positions is not None:
        assert cache.layers[0].keys.size(2) == end
    if writes is not None:
        cache.writes = writes
    logits = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=ids.size(1),
                   position_ids=position_ids, attention_mask=attention_mask).logits
    if append_positions is not None:
        assert cache.layers[0].keys.size(2) == end + ids.size(1)
    if writes is not None:
        cache.finish(kv[0][0].size(2))
    return logits, values


def _log_probs(model, kv, ids, *, grad=False, track_cache=False, position_ids=None, attention_mask=None, writes=None,
               append_positions=None):
    logits, values = _logits(model, kv, ids, grad=grad, track_cache=track_cache, position_ids=position_ids,
                             attention_mask=attention_mask, writes=writes, append_positions=append_positions)
    return logits.float().log_softmax(-1), values


def _kl(target, actual):
    return (target.exp() * (target - actual)).sum(-1).mean()


def _select(original, decoded, gradients, body, limit):
    errors, scores = [], []
    for i, ((_, src), (_, dst)) in enumerate(zip(original, decoded, strict=True)):
        v = dst[0, :, 1:-64].float()
        error = src[0, :, 1:-64].float() - v
        amplitude = error.abs().mean(-1, keepdim=True).half().float()
        rounded = (v + torch.where(error >= 0, amplitude, -amplitude)).to(dst.dtype)
        change = rounded.float() - v
        direction = 2 * error - change if gradients is None else -gradients[i][0, :, 1:].float()
        scores.append((change * direction).sum(-1))
        errors.append(error)
    score = torch.stack(scores).flatten()
    if not torch.isfinite(score).all():
        raise ValueError("nonfinite V correction score")
    room = max(0, limit - response._size((body, None)))
    top = score.argsort(descending=True, stable=True)[:room // 22]
    selected = top[score[top] > 0]
    rows = torch.stack(errors).view(-1, 128)[selected]
    return response._allocate(body, selected.int().cpu(), signs.pack(rows), limit)


def factory(parent, name, cap, model=None):
    class Distill(parent):
        @torch.no_grad()
        def compress(self, kv, queries, info):
            body = super().compress(kv, queries, info)
            n = body[0][0]
            self.last_stats.update(proposed=0, accepted=0)
            if n < 129:
                return body, None
            decoded = super().decompress(body)
            gradients = None
            if name != "error_v":
                ids = _probes(info["input_ids"], name)
                target, _ = _log_probs(model, kv, ids)
                with torch.enable_grad():
                    actual, values = _log_probs(model, decoded, ids, grad=True)
                    loss = _kl(target, actual)
                    gradients = torch.autograd.grad(loss, values)
                before = float(loss.detach())
                del actual, values, loss
            packet = _select(kv, decoded, gradients, body, cap * n)
            if packet[1] is None:
                return packet
            count = len(packet[1][0])
            self.last_stats["proposed"] = count
            if gradients is not None:
                repaired = signs.apply(decoded, packet[1])
                after = float(_kl(target, _log_probs(model, repaired, ids)[0]))
                self.last_stats.update(kl_before=before, kl_trial=after)
                if not after < before:
                    return body, None
            self.last_stats["accepted"] = count
            return packet

        def decompress(self, packet):
            body, code = packet
            return signs.apply(super().decompress(body), code)

    return Distill


def check():
    signs.check()
    ids = torch.arange(129, device="cuda")[None]
    assert torch.equal(_probes(ids, "tail_kl"), ids[:, 65:])
    assert torch.equal(_probes(ids, "spread_kl"), ids[:, 1:65])
