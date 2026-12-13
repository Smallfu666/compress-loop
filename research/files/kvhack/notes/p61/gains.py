import torch
from solutions.v51 import rope, rope_cos_sin


def apply_gains(kv, gains):
    length = kv[0][0].size(2)
    cos, sin = rope_cos_sin(length,128,kv[0][0].device)
    result = []
    for l,pair in enumerate(kv):
        block = []
        for j,t in enumerate(pair):
            z = t[0,:,1:].transpose(0,1).float()
            mean = (rope(z,cos[1:],sin[1:],inverse=True) if j==0 else z).mean(0,keepdim=True)
            dc, ac = gains[l,j].float().unbind(-1)
            # Preserve the exact sink and make the zero-gain mapping exactly identity.
            correction = mean * (dc-ac)[None,:,None]
            if j==0:
                correction = rope(correction,cos[1:],sin[1:])
            y = z*(1+ac[None,:,None]) + correction
            block.append(torch.cat((t[:,:,:1],y.transpose(0,1).to(t.dtype)[None]),2))
        result.append(tuple(block))
    return result


