import hashlib
import io

import torch

from notes.lag_pq import joint_mask, predictor, side, value


def _challenge(keep, gain):
    order = gain.cpu().argsort(dim=1, descending=True, stable=True)
    count = keep.sum(1)
    rank = torch.arange(4)
    assert torch.equal(keep.gather(1, order), rank < count[:, None])
    rows = torch.where((count > 0) & (count < 4))[0]
    trial = keep.clone()
    trial[rows, order[rows, count[rows] - 1]] = False
    trial[rows, order[rows, count[rows]]] = True
    return trial


def loss(kv, decoded):
    return sum((x[:, :, 1:].double() - y[:, :, 1:].double()).square().sum((0, 1, 3))
               for a, b in zip(kv, decoded, strict=True) for x, y in zip(a, b, strict=True))


def _reverse(old, stale, fresh):
    if not torch.isfinite(torch.stack((old, stale, fresh))).all():
        raise ValueError("nonfinite predictor comparison")
    return (fresh < old) & (old < stale)


def select(codec, model, base, wire, packed, gain, kv):
    buf = io.BytesIO()
    torch.save((base, wire), buf)
    kept = side._mask(wire[0], len(gain))
    trial = _challenge(kept, gain)

    def pack(mask):
        ids = (mask.long() << torch.arange(4)).sum(1).byte()
        return joint_mask._pack(ids, packed)

    def read(groups):
        decoded = codec._restore((base, groups))
        update = predictor._predict(model, predictor.features(codec, decoded)) * model[-1]
        return decoded, update.flatten(1)

    def score(decoded, update):
        return loss(kv, value.add(codec.blocks, decoded, update.split(18432, 1)))

    original, correction = read(wire)
    # value.add scales its input and overwrites V. Keep both counterfactuals independent.
    old = score(original, correction.clone())
    del original
    challenger, revised = read(pack(trial))
    stale = score([(k, v.clone()) for k, v in challenger], correction)
    fresh = score(challenger, revised)
    changed = _reverse(old, stale, fresh)
    eligible = (trial != kept).any(1)
    assert not (changed.cpu() & ~eligible).any()
    selected = torch.where(changed.cpu()[:, None], trial, kept)
    result = pack(selected) if changed.any() else wire
    assert torch.equal(side._mask(result[0], len(gain)), selected)
    assert torch.equal(selected.sum(1), kept.sum(1)) and result[1].shape == wire[1].shape
    codec.flip_expected = torch.where(changed, fresh, old)
    codec.last_stats.update(original_sha256=hashlib.sha256(buf.getbuffer()).hexdigest(),
                            sparse_groups=len(wire[1]), eligible_rows=int(eligible.sum()),
                            fresh_wins=int((fresh < old).sum()), changed_rows=int(changed.sum()),
                            mask_before=float(old.sum()), mask_after=float(codec.flip_expected.sum()),
                            stale_penalty=float((stale - old)[changed].sum()),
                            fresh_gain=float((old - fresh)[changed].sum()))
    return result


def check():
    gain = torch.tensor([[3., 1., 3., -1.]] * 5, device="cuda")
    bits = (torch.tensor([0, 1, 5, 7, 15])[:, None] >> torch.arange(4)) & 1
    trial = _challenge(bits.bool(), gain)
    assert (trial.long() << torch.arange(4)).sum(1).tolist() == [0, 4, 3, 13, 15]
    old = gain.new_ones(5)
    fresh = gain.new_tensor([0., 0., 0., 1., 2.])
    stale = gain.new_tensor([2., 1., 0., 2., 2.])
    assert _reverse(old, stale, fresh).tolist() == [True, False, False, False, False]
    fresh[0] = torch.nan
    try:
        _reverse(old, stale, fresh)
    except ValueError:
        return
    raise AssertionError("accepted nonfinite challenger")
