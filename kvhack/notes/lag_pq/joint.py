import hashlib
import io

import torch

from notes.lag_pq import mass, response, signs


def _bound(p, r, shift):
    # log(1 + sum r*expm1(d)) <= sum r*expm1(d) for simultaneous distinct rows.
    valid = torch.isfinite(shift) & (shift <= 700)
    d = shift.masked_fill(~valid, 0)
    gain = (p * d - r * d.expm1()).sum(-2)
    return gain.masked_fill(~valid.all(-2) | ~torch.isfinite(gain), 0)


def _layer(src, dst, queries, positions, *, score):
    n = src.size(2)
    q = queries.index_select(2, positions)[0].reshape(8, 4 * 64, 128).double() * (128 ** -.5)
    future = torch.arange(n, device=q.device) > positions.repeat(4)[:, None]

    def log_probs(keys):
        return (q @ keys[0].double().mT).masked_fill_(future, -torch.inf).log_softmax(-1)

    truth, base = log_probs(src), log_probs(dst)
    p = truth.exp()
    loss = (p * (truth - base).masked_fill_(future, 0)).sum(-1).reshape(-1, 4).sum(0)
    kl = torch.stack((loss[:3].sum(), loss[3]))
    if not score:
        return kl

    rows = slice(1, n - signs.DISTANT_TAIL)
    x = dst[0, :, rows].float()
    error = src[0, :, rows].float() - x
    scale = error.abs().mean(-1, keepdim=True).half().float()
    rounded = (x + torch.where(error >= 0, scale, -scale)).to(dst.dtype)
    delta = (rounded.double() - x.double()).mT
    fit = torch.arange(q.size(1), device=q.device) % 4 != 3
    shift = (q[:, fit] @ delta).masked_fill_(future[fit, rows], 0)
    gain = _bound(p[:, fit, rows], base[:, fit, rows].exp(), shift)
    return kl, gain, error


def repair(kv, decoded, queries, packet, limit, stats):
    n = kv[0][0].size(2)
    room = limit - response._size(packet)
    stats.update(distant_rows=0)
    if n < 448 or room < 22:
        return packet
    if any(q.shape != (1, 32, n, 128) for q in queries):
        raise ValueError("expected full prefix queries")
    positions = 320 + (2 * torch.arange(64, device=queries[0].device) + 1) * (n - 384) // 128

    def layers(score):
        for (src, _), (dst, _), q in zip(kv, decoded, queries, strict=True):
            yield _layer(src, dst, q, positions, score=score)

    losses, gains, errors = zip(*layers(True))
    gain = torch.stack(gains).flatten()
    top = gain.argsort(descending=True, stable=True)[:room // 22]
    ids = top[gain[top] > 0]
    if not len(ids):
        return packet
    rows = torch.stack(errors).view(-1, 128)[ids]
    _, code = response._allocate(packet, ids.int().cpu(), signs.pack(rows), limit)
    if code is None:
        return packet
    result = (*packet, code)
    assert response._size(result) <= limit
    signs.apply(decoded, code, distant_keys=True)
    before = torch.stack(losses).sum(0)
    after = torch.stack(list(layers(False))).sum(0)
    count = len(code[0])
    bound = gain[ids[:count]].sum()
    assert torch.isfinite(before).all() and torch.isfinite(after).all()
    assert before[0] - after[0] + 1e-8 >= bound > 0
    stats.update(distant_rows=count, joint_bound=float(bound), fit_kl=float(before[0]), held_kl=float(before[1]),
                 fit_after=float(after[0]), held_after=float(after[1]))
    return result


def factory(aligned, cap, *, control=False, mass_k=False):
    correct = mass.repair if mass_k else repair

    class Joint(aligned):
        query_window = 64 if control else 0

        @torch.no_grad()
        def compress(self, kv, queries, info):
            tail = [q[:, :, -64:].contiguous() for q in queries]
            packet = super().compress(kv, tail, dict(info, query_window=64))
            buf = io.BytesIO()
            torch.save(packet, buf)
            self.last_stats.update(inner_sha256=hashlib.sha256(buf.getvalue()).hexdigest(), inner_bytes=buf.tell())
            if control:
                return packet
            self.last_stats.update(query_bytes=sum(q.nbytes for q in queries))
            result = correct(kv, super().decompress(packet), queries, packet, cap * kv[0][0].size(2), self.last_stats)
            self.last_stats.update(peak_allocated=torch.cuda.max_memory_allocated())
            return result

        def decompress(self, packet):
            if len(packet) == 3:
                cache = super().decompress(packet[:2])
                return mass.apply(cache, packet[2]) if mass_k else signs.apply(cache, packet[2], distant_keys=True)
            return super().decompress(packet)

    return Joint


def check():
    p = torch.tensor([[.64, .36]], device="cuda", dtype=torch.float64)
    r = torch.full_like(p, .5)
    shift = p.new_tensor([[1., -1.]])
    assert (p * shift - (r * shift.expm1()).log1p() > 0).all()
    assert (p * shift).sum() < (r * shift.expm1()).sum().log1p()
    assert (_bound(p, r, shift) < 0).all()
    assert not _bound(p, r, shift.abs() * 1000).any()
    peak = p.new_tensor([[1., 0.]])
    assert (_bound(peak, peak, shift) <= 0).all()

    k = torch.zeros(1, 8, 448, 128, device="cuda", dtype=torch.bfloat16)
    target = k.clone()
    target[0, 3, 1:3] = .0625
    q = k.new_ones(1, 32, 448, 128)
    positions = torch.arange(320, 384, device=k.device)
    original = _layer(target, k, q, positions, score=True)
    target[:, :, 384:] = 100
    q[:, :, 323:384:4] = 0
    held = _layer(target, k, q, positions, score=True)
    assert held[0][1] == 0 and original[0][1] > 0
    torch.testing.assert_close(original[1], held[1], rtol=0, atol=0)
    src, dst, packet = [(target, k)], [(k.clone(), k)], (None, None)
    assert repair(src, dst, [q], packet, 1, {}) == packet
    assert repair(dst, dst, [q], packet, 8192, {}) == packet
    stats = {}
    _, _, code = repair(src, dst, [q], packet, 8192, stats)
    assert sorted(code[0].tolist()) == [3 * 128, 3 * 128 + 1]
    assert torch.equal(dst[0][0][:, :, :384], target[:, :, :384])
    assert stats["fit_after"] == 0 and stats["fit_kl"] >= stats["joint_bound"] > 0
    # At position 320 a change at 321 is invisible, but the current key is eligible.
    x = k.new_zeros(1, 8, 641, 128)
    y = x.clone()
    y[:, :, 320:322] = .0625
    probe = k.new_zeros(1, 32, 641, 128)
    probe[:, :, 320] = 1
    gains = _layer(y, x, probe, positions, score=True)[1]
    assert (gains[:, 319] > 0).all() and not gains[:, 320].any()
    assert repair([(k[:, :, :-1], k)], dst, [q], packet, 8192, {}) == packet
    try:
        signs.apply(dst, (code[0] * 0, code[1]), distant_keys=True)
    except ValueError:
        return
    raise AssertionError("duplicate row accepted")
