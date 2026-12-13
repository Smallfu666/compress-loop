"""Run from repo root with python -m pytest kvhack/notes/p12."""
import math
import pytest
import torch

import multiplicity as m


def test_exact_duplicate_recovery_and_denominator():
    k = torch.tensor([[1., 0.], [0., 1.], [0., 1.], [0., 1.]])
    v = torch.tensor([[5., -1.], [-1., 3.], [-1., 3.], [-1., 3.]])
    q = torch.tensor([[2., 0.], [0., 2.], [1., 1.]])
    keep = torch.tensor([True, True, False, False])
    probs = (q @ k.T / math.sqrt(2)).softmax(-1)
    data = m.fit_counts(probs, v, keep, keep)
    assert len(data) == 32 and m.decode_counts(data, 2, 4).tolist() == [1, 3]
    keys, values = m.materialize(k[keep], v[keep], data, 4)
    assert torch.equal(keys, k) and torch.equal(values, v)
    logits = q @ k[keep].T / math.sqrt(2) + torch.tensor([0., math.log(3)])
    torch.testing.assert_close(logits.softmax(-1) @ v[keep], probs @ v)
    torch.testing.assert_close(logits.logsumexp(-1), (q @ keys.T / math.sqrt(2)).logsumexp(-1))


def test_no_space_or_no_candidate():
    k = torch.eye(3)
    all_rows = torch.ones(3, dtype=torch.bool)
    for kept in (all_rows, torch.tensor([True, False, True])):
        assert m.fit_counts(k, k, kept, ~all_rows) == bytes(32)


def test_reject_noncanonical_or_oversized():
    for payload in [bytes(28), m.ENTRY.pack(3, 2) + bytes(28), m.ENTRY.pack(0, 33) + bytes(28),
                    m.ENTRY.pack(0, 5) + bytes(28), m.ENTRY.pack(1, 1) * 2 + bytes(24)]:
        with pytest.raises(ValueError):
            m.decode_counts(payload, 2, 6)


def test_prefix_only_and_guards():
    g = torch.Generator().manual_seed(40)
    length = 108
    q = torch.randn(2, length, 8, generator=g)
    k, v = torch.randn(2, length, 8, generator=g)
    kept = torch.ones(length, dtype=torch.bool)
    kept[12:40] = False
    result = m.pack_head(q, k, v, kept)
    more = torch.cat([q, torch.randn(2, 19, 8, generator=g)], dim=1)
    assert result == m.pack_head(more, k, v, kept)
    n = m.decode_counts(result, int(kept.sum()), length)
    assert n.sum() <= length and n[:4].eq(1).all() and n[-64:].eq(1).all()
