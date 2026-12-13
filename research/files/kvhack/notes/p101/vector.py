import torch


def embedding(codec,archive):
    (primary,extra),_ = archive
    z = codec.symbols(primary).T.float()*primary[1]
    features = torch.cat((z,codec.unpack(extra)),1)
    centered = features-features.mean(0)
    return (centered*centered.square().mean(0).clamp_min(1e-5).rsqrt()).clamp(-4,4)


def shift(raw,x,parameters,blocks,rot,turn):
    up,bias,down = parameters
    hidden = (x @ up+bias).tanh()
    result = []
    for l,pair in enumerate(raw):
        block = []
        for j,t in enumerate(pair):
            lo = 1024*(2*l+j)
            std = blocks[l//18][1+3*j].reshape(18,1024)[l%18]
            patch = ((hidden @ down[:,lo:lo+1024]).tanh()*(.12*std)).view(-1,8,128)
            if not j:
                patch = turn(patch,rot[0][1:],rot[1][1:])
            y = t[0,:,1:].float()+patch.transpose(0,1)
            block.append(torch.cat((t[:,:,:1],y[None].bfloat16()),2))
        result.append(tuple(block))
    return result
