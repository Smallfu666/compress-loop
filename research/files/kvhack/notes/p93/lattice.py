import torch


def nearest(x):
    # Nearest D4 point for every group of four consecutive columns: round each coordinate, and when the group sum is
    # odd move the coordinate with the largest rounding error one step towards x (ties take the first one).
    n,d = x.shape
    g = x.float().reshape(n,d//4,4)
    r = g.round()
    res = g-r
    q = r.to(torch.int32)
    i = res.abs().argmax(-1,keepdim=True)
    odd = q.sum(-1,keepdim=True,dtype=torch.int32) & 1
    step = torch.where(res.gather(-1,i) < 0,-1,1).to(torch.int32)
    return q.scatter_add(-1,i,step*odd).reshape(n,d)


def pack(q):
    # Keep q1, q2, q3 and floor(q4/2) of every group; on D4 the parity of q4 equals that of q1+q2+q3.
    # Within every 32 columns the 8 groups are stored by coordinate: 8 first, 8 second, 8 third, then 8 halved fourth.
    n,d = q.shape
    g = q.to(torch.int32).reshape(n,d//32,8,4)
    g = torch.cat((g[...,:3],g[...,3:].div(2,rounding_mode="floor")),-1)
    return g.transpose(2,3).reshape(n,d)


def unpack(p):
    # Inverse of pack: restore the group order and rebuild q4 = 2*floor(q4/2) + parity(q1+q2+q3).
    n,d = p.shape
    g = p.to(torch.int32).reshape(n,d//32,4,8).transpose(2,3)
    head = g[...,:3]
    last = 2*g[...,3:]+(head.sum(-1,keepdim=True,dtype=torch.int32) & 1)
    return torch.cat((head,last),-1).reshape(n,d)
