import torch


def margin(rows, target):
    top = rows.topk(2, dim=-1).values.double()
    gap = rows.gather(-1, target).double() - top[..., 1:]
    return 2 * (gap.clamp_min(0) / 2).tanh()


@torch.no_grad()
def residual(rows, target, lead):
    b = rows.double() - rows.gather(-1, target).double() + lead
    b.scatter_(-1, target, 0.)
    b.masked_fill_(lead == 0, 0.)
    delta = torch.zeros_like(lead)
    # Raising the target by delta lowers each rival by relu(b - delta).
    while True:
        active = b > delta
        updated = (b * active).sum(-1, keepdim=True) / (1 + active.sum(-1, keepdim=True))
        updated = torch.maximum(updated, delta)
        if torch.equal(updated, delta):
            break
        if not torch.isfinite(updated).all():
            raise ValueError("nonfinite decision threshold")
        delta = updated
    r = (b - delta).clamp_min_(0)
    r.scatter_(-1, target, -delta)
    if not (r.sum(-1).abs() < 1e-8).all():
        raise ValueError("inconsistent decision projection")
    return r


def loss(rows, target, lead, deficit, counts):
    r = residual(rows, target, lead)
    distance = r.square().sum(-1) / 2
    use = distance > deficit.detach()
    counts.append(int(use.sum()))
    # Half squared distance has gradient r, including at active-set boundaries.
    projected = distance + ((rows - rows.detach()) * r).sum(-1)
    return torch.where(use, projected, deficit).mean()


@torch.enable_grad()
def check():
    device = "cuda"
    teacher = torch.tensor([[.40, .35, .25], [.5, .5, 0.], [.1, .7, .2],
                            [.8, .1, .1]], device=device, dtype=torch.float64).log()
    target = torch.zeros((4, 1), dtype=torch.long, device=device)
    lead = margin(teacher, target)
    assert lead[0] > 0 and lead[1] == lead[2] == 0
    rows = torch.tensor([[.41, .45, .14], [.4, .3, .3], [.08, .8, .12],
                         [.8, .1, .1]], device=device, dtype=torch.float64).log().requires_grad_()
    deficit = (teacher[:, 0] - rows[:, 0]).clamp_min(0).square()
    counts = []
    value = loss(rows, target, lead, deficit, counts)
    grad, = torch.autograd.grad(value, rows)
    gap = rows[0, 1] - rows[0, 0] + lead[0, 0]
    assert counts == [1] and deficit[0] == 0
    torch.testing.assert_close(value, (gap.square()/4 + deficit.sum())/4)
    torch.testing.assert_close(grad[0, 1], gap/8)
    torch.testing.assert_close(grad[1:, 0], -deficit[1:].sqrt()/2)
    assert not grad[1:, 1:].any()
    crowded = torch.tensor([[3.] + [0.]*1000], device=device).log_softmax(-1)
    original = torch.tensor([[3., 0.] + [-5.]*999], device=device).log_softmax(-1)
    kept = margin(original, target[:1])
    cost = (original[:, 0] - crowded[:, 0]).square()
    assert cost.item() > 0 and loss(crowded, target[:1], kept, cost, counts) == cost
    x = torch.tensor([[2., 0., 1.8, -2.]], dtype=torch.float64, device=device, requires_grad=True)
    y = target[:1] + 1
    m = lead.new_ones(1, 1)
    r = residual(x, y, m)
    delta = (3 + 2.8)/3
    torch.testing.assert_close(r, x.new_tensor([[3-delta, -delta, 2.8-delta, 0.]]))
    torch.testing.assert_close(residual(x + 11, y, m), r)
    assert torch.autograd.gradcheck(lambda z: loss(z, y, m, z.new_zeros(1), []), (x,))
