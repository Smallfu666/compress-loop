"""CPU check of the P09 diagnostic's bookkeeping on synthetic captures."""
import os
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import diag  # noqa: E402


def test_duplicates_are_copyable_and_counted():
    torch.manual_seed(0)
    H, d, n, nsink, ntail = 2, 8, 44, 4, 2
    period = 10
    ids = torch.arange(n) % period  # every trigram repeats once per period
    nbody = n - nsink
    rows = torch.arange(nbody).repeat(H)
    head = torch.arange(H).repeat_interleave(nbody)
    body = torch.cat([torch.arange(nbody) < nbody - ntail] * H)
    base = torch.randn(H, period, d) * 4
    pos = nsink + rows
    scaled = base[head, pos % period] + 0.01 * torch.randn(rows.numel(), d)
    q = scaled.round()
    rec = dict(rows=rows, head=head, body=body)
    mask = torch.ones(1, H, nbody, dtype=torch.bool)
    cap = dict(layout=[[rec, rec]], q=[(scaled, q), (scaled, q)], S=torch.rand(1, H, n),
               tailrows=[[torch.arange(nbody)[-ntail:] for _ in range(H)]])
    K = torch.randn(1, H, n, d)
    kv = [(K, K.clone())]
    queries = [torch.randn(1, 2 * H, 3, d)]
    out = diag.analyse(SimpleNamespace(pred=None), cap, kv, queries, ids, nsink)
    nb = int(body.sum())
    first = H * period  # first occurrence of each trigram per head has no reference
    assert out["rows"] == 2 * nb
    assert abs(out["ref_frac"] - (nb - first) / nb) < 1e-9
    assert out["copyK_frac"] == out["copyV_frac"] == out["both_frac"] == out["ref_frac"]
    assert 0.1 < out["delete_frac"] < 0.3  # bottom quarter of scores among copyable rows
    assert 0 < out["delete_mass_mean"] < 1 and out["delete_mass_max"] <= 1
    assert out["resid_saving_frac"] == 0  # every row with a reference is copyable, nothing left to residual-code


def test_near_duplicates_give_residual_saving():
    torch.manual_seed(1)
    H, d, n, nsink, ntail, period = 1, 16, 404, 4, 2, 50
    ids = torch.arange(n) % period
    nbody = n - nsink
    rows, head = torch.arange(nbody), torch.zeros(nbody, dtype=torch.long)
    body = torch.arange(nbody) < nbody - ntail
    scaled = (torch.randn(period, d) * 20)[(nsink + rows) % period] + torch.randn(nbody, d)
    q = scaled.round()
    rec = dict(rows=rows, head=head, body=body)
    cap = dict(layout=[[rec, rec]], q=[(scaled, q), (scaled, q)], S=torch.rand(1, H, n),
               tailrows=[[torch.arange(nbody)[-ntail:]]])
    K = torch.randn(1, H, n, d)
    out = diag.analyse(SimpleNamespace(pred=None), cap, [(K, K)], [torch.randn(1, 2, 3, d)], ids, nsink)
    assert out["ref_frac"] > 0.8 and out["copyK_frac"] < 0.05
    assert out["resid_saving_frac"] > 0.2  # residuals of std ~1.4 against symbols of std ~20
