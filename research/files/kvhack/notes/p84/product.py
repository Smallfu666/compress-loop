import torch


def normalize(x):
    # x [n,384] -> z [96,n,4] in units of the per-axis statistics that are actually sent (FP16).
    mean = x.mean(0)
    std = (x-mean).square().mean(0).sqrt().clamp_min(1e-5)
    stats = torch.stack((mean,std)).half()
    m,s = stats.float()
    z = ((x-m)/s).view(x.size(0),96,4).transpose(0,1).contiguous()
    return z,stats


def assign(z,books):
    # Nearest centroid per 4-dim block by squared distance; |z|^2 is shared by all candidates and dropped.
    c = books.float()
    norm = c.square().sum(-1)[:,None,:]
    ids = []
    for lo in range(0,z.size(1),2048):
        d = norm-2*(z[:,lo:lo+2048] @ c.transpose(1,2))
        ids.append(d.argmin(-1))
        del d
    return torch.cat(ids,1)


def reconstruct(ids,books,stats):
    # ids [96,n] -> [n,384] with the transmitted FP16 mean and standard deviation.
    c = books.float().to(ids.device)
    z = c[torch.arange(c.size(0),device=ids.device)[:,None],ids]
    m,s = stats.float().to(ids.device)
    return z.transpose(0,1).reshape(ids.size(1),-1)*s+m
