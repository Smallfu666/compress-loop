import torch
from solutions.v51 import rope, rope_cos_sin


def neighborhood(codec,archive):
    base,extra = archive
    main = codec.symbols(base).T.float() * base[1]
    x = torch.cat((main,codec.unpack(extra)),1)
    pad = torch.zeros_like(x[:1])
    return torch.cat((torch.cat((pad,x[:-1])),x,torch.cat((x[1:],pad))),1)


def restore(codec,decoded,archive,factors):
    xm,ym,left,right = factors
    z = (neighborhood(codec,archive)-xm) @ left.float()
    n = archive[0][0]
    c,s = rope_cos_sin(n,128,z.device)
    for l,pair in enumerate(decoded):
        y = (z @ right[l].float()+ym[l]).view(n-1,2,8,128)
        for j,a in enumerate(pair):
            error = y[:,j]
            if j==0:
                error = rope(error,c[1:],s[1:])
            current = a[0,:,1:].transpose(0,1)
            current.copy_(current.float()+error)
    return decoded
