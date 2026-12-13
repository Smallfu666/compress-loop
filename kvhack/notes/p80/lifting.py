import torch


def context(late,d):
    # Rows d, 3d, 5d, ... of late [m,1536]: left and right neighbours at distance d, a missing right one is zero.
    m = late.size(0)
    x = torch.cat((late.float().clamp(-31,31),torch.zeros(1,late.size(1),device=late.device)))
    t = torch.arange(d,m,2*d,device=late.device)
    return torch.cat((x[t-d],x[(t+d).clamp(max=m)]),1)


def lift(q,weights,inverse=False):
    # Integer lifting on the late half of q [3072,n-1]. The forward pass predicts odd rows from even rows (d=1),
    # then rows 2 mod 4 from rows 0 mod 4 (d=2); the inverse undoes the steps in reverse order.
    # Contexts are integers in [-31,31] and weights int8, so every product and FP32 partial sum is an exact integer.
    out = q.clone()
    late = out[1536:].T
    for d in ((2,1) if inverse else (1,2)):
        matrix,scale = weights[d-1]
        t = torch.arange(d,late.size(0),2*d,device=q.device)
        pred = (context(late,d) @ matrix.float() * scale).round().int()
        late[t] = late[t]+pred if inverse else late[t]-pred
    return out
