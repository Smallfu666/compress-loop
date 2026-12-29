import hashlib
import itertools
import math

import torch

from notes.lag_pq import channel


def _search(a, b, k):
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("nonfinite normalized gradient")
    lo, hi = 0., 1.
    upper, best = math.inf, -math.inf
    for i in range(18):
        weight = float(i) if i < 2 else (lo + hi) / 2
        w = weight * a + (1 - weight) * b
        index = w.abs().argsort(descending=True, stable=True)[:k]
        d = torch.zeros_like(w)
        d[index] = w[index].sign()
        left, right = float(a @ d), float(b @ d)
        # Each mixture bounds the discrete optimum, even at a tie in the top k.
        upper = min(upper, float(w.abs()[index].sum()))
        if min(left, right) > best:
            best = min(left, right)
            direction = d
            info = dict(k=k, weight=weight, gains=(left, right), active=int(d.count_nonzero()))
        if i >= 2:
            if left < right:
                lo = weight
            else:
                hi = weight
    assert best <= upper + 1e-10 * max(1., abs(best))
    return direction, dict(info, lower=best, upper=upper)


def proposals(a, b, path, stats):
    seen = set(stats["path_sha256"])
    stats["sparse"] = dict(sign_check=float(b @ a.sign()), trials=[])
    n = a.numel()
    for k in (n, n // 4, n // 16, n // 64):
        direction, trial = _search(a, b, k)
        stats["sparse"]["trials"].append(trial)
        if trial["lower"] <= 0:
            continue
        offset = direction.float().reshape_as(channel.offsets(path[0])) * channel.STEP
        code = channel.pack(offset)
        assert torch.equal(channel.offsets(code), offset)
        digest = hashlib.sha256(code.numpy().tobytes()).hexdigest()
        trial.update(sha256=digest, duplicate=digest in seen)
        if digest not in seen:
            seen.add(digest)
            yield code, trial


def check():
    for x, y in [([1, 0], [0, 1]), ([0, 0], [0, 0]), ([1, -1], [-1, 1]),
                 ([1, 1, 1], [1, 1, 1]), ([3, 0, 1], [0, 3, 1])]:
        a, b = (torch.tensor(v, dtype=torch.float64) for v in (x, y))
        for k in range(1, len(a) + 1):
            d, info = _search(a, b, k)
            exact = max(min(sum(u*v for u, v in zip(row, p)) for row in (x, y))
                        for p in itertools.product((-1, 0, 1), repeat=len(a)) if sum(map(abs, p)) <= k)
            assert int(d.count_nonzero()) <= k and info["lower"] <= exact <= info["upper"]
            if x == [1, 1, 1]:
                assert d.tolist() == [1] * k + [0] * (3-k)
            if x == [3, 0, 1] and k == 1:
                assert info["lower"] == 0 and exact == 1
    try:
        _search(torch.tensor([math.nan]), torch.ones(1), 1)
    except ValueError:
        pass
    else:
        raise AssertionError("accepted nonfinite gradient")
    a = torch.ones(64, dtype=torch.float64)
    a[1:] = 0
    code = channel.pack(a.float() * channel.STEP)
    stats = {"path_sha256": []}
    assert len(list(proposals(a, a, [code], stats))) == 1
    stats["path_sha256"] = [hashlib.sha256(code.numpy().tobytes()).hexdigest()]
    assert not list(proposals(a, a, [code], stats))
    assert (1 + torch.tensor([.02, -.02])).bfloat16().tolist() == [1.0234375, .98046875]
