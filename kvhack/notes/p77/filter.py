import torch


def features_late(x):
    late = x.T[:,1536:].float().clamp(-31,31)
    zero = torch.zeros_like(late[:1])
    return torch.cat((torch.cat((zero,late[:-1])),late,torch.cat((late[1:],zero))),1)


def predict(x,weights):
    matrix,scale = weights
    # Exact integer products and sums. Even the worst partial sum is < 2**24.
    # The column scales are powers of two.
    z = features_late(x) @ matrix.float()
    return (z*scale).round().T.to(torch.int32)
