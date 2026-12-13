import torch


def posterior(q,params):
    normalize,sign,first,last,previous,following,bias,output = params
    z = (q*normalize).clamp(-4,4)
    h = z @ first
    # Central coordinates carry all 896 channels, with 128 contextual channels at either end.
    left = z @ previous
    right = z @ following
    h[1:,:128] = h[1:,:128]+left[:-1]
    h[:-1,-128:] = h[:-1,-128:]+right[1:]
    guess = q.sign()*sign + (h+bias).tanh() @ last + output
    return q+guess.clamp(-.5,.5)*.88
