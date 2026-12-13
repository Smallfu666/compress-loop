import torch


def inputs(codec,obj):
    primary,side = obj
    main = codec.symbols(primary).T.float() * primary[1]
    x = torch.cat((main,codec.unpack(side)),1)
    centered = x-x.mean(0)
    return (centered*centered.square().mean(0).clamp_min(1e-5).rsqrt()).clamp(-5.,5.)


def route(coords,weights):
    a,b,c,d = weights
    z = (coords @ a + b).tanh()
    # Features describe a position jointly across layers and across both streams.
    out = (z @ c + d).tanh().view(-1,36,2,8)
    return out*coords.new_tensor([.045,.12])[None,None,:,None]


def adjust(kv,gain):
    result = []
    for l,pair in enumerate(kv):
        block = []
        for j,t in enumerate(pair):
            mult = 1+gain[:,l,j].T[None,:,:,None]
            y = (t[:,:,1:].float()*mult).bfloat16()
            block.append(torch.cat((t[:,:,:1],y),2))
        result.append(tuple(block))
    return result
