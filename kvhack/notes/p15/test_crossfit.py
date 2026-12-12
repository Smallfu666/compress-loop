import torch
import crossfit as c


def test_deletion_cost_against_literal_removal():
    g = torch.Generator().manual_seed(67)
    q = torch.randn(2, 3, 8, generator=g, dtype=torch.float64)
    k, v = torch.randn(2, 7, 8, generator=g, dtype=torch.float64)
    lk, lv = torch.randn(2, 3, 8, generator=g, dtype=torch.float64)
    raw, cost = c.score_segment(q, k, v, lk, lv)
    m, e = torch.zeros_like(raw), torch.zeros_like(raw)
    for head in q:
        for j, x in enumerate(head):
            keys, vals = torch.cat((k, lk[:j+1])), torch.cat((v, lv[:j+1]))
            logits = x @ keys.T / 8**.5
            p = logits.softmax(0)
            m += p[:7]
            y = p @ vals
            for i in range(7):
                active = torch.arange(len(keys)) != i
                other = logits[active].softmax(0) @ vals[active]
                e[i] += (other-y).square().sum()
    torch.testing.assert_close(raw, m)
    torch.testing.assert_close(cost, e, atol=1e-12, rtol=1e-12)


def test_omitted_slices_have_no_vote():
    x = torch.tensor([[6., 6., 6., 6., 6.], [2., 2., 2., 2., 2.]])
    reference = torch.tensor([2., 2., 4., 6., 6.])
    torch.testing.assert_close(c.omit_sources(x, [0, 3], 2), reference)
    x[0, :2] = float("nan")
    x[1, 3:] = 1.e9
    torch.testing.assert_close(c.omit_sources(x, [0, 3], 2), reference)


def test_identical_budget_and_protected_positions():
    g = torch.Generator().manual_seed(44)
    def cap(n):
        q = torch.randn(4, n, 8, generator=g)
        k, v = torch.randn(2, 2, n, 8, generator=g)
        return {0: (q, k, v)}
    masks = c.select(cap(900), [cap(16) for _ in range(8)], 900)
    for arm in c.ARMS:
        m = masks[arm][0]["keep"]
        assert m[:, :4].all() and m[:, -64:].all() and m.sum(1).eq(90).all()
