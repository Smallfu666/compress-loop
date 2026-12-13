import torch


def choose(x,grad,randomize=False):
    # Round x [n,512], then move at most 1% of the coordinates to the other adjacent integer. Only coordinates at
    # least .4 away from their nearest integer may move. The default takes the moves with the largest first-order
    # decrease of the objective; randomize draws the same number of allowed coordinates uniformly instead.
    r = x.round()
    d = x-r
    step = 1-2*(d<0).to(x.dtype)
    allowed = (d.abs()>=.4).reshape(-1)
    gain = (-grad*step).reshape(-1).masked_fill(~allowed,0)
    k = x.numel()//100
    value,index = gain.topk(k)
    keep = value>0
    if randomize:
        g = torch.Generator(device=x.device).manual_seed(100)
        score = torch.rand(gain.numel(),generator=g,device=x.device).masked_fill(~allowed,-1)
        # Allowed coordinates sort first, and there are at least as many of them as beneficial moves.
        index = score.topk(k).indices
        keep = torch.arange(k,device=x.device)<keep.sum()
    out = r.reshape(-1)
    out.scatter_add_(0,index,step.reshape(-1)[index]*keep)
    return out.reshape(x.shape)
