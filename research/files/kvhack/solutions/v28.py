"""Document-local interpolative decomposition. Decode from quantized landmarks and coordinates."""
import torch


def rotate(k, pos, inverse=False):
    d = k.shape[-1]
    f = 1_000_000.0 ** (-torch.arange(0,d,2,device=k.device).float()/d)
    phase = pos[:,None].float() * f
    c, s = phase.cos(), phase.sin()
    if inverse:
        s = -s
    a, b = k.float().chunk(2,-1)
    return torch.cat((a*c-b*s,b*c+a*s),-1)


def sizes(n, raw):
    # raw is the original bf16 bytes for one position. Reserve metadata and four exact sinks.
    base = n*raw//128 - 4*raw - 8192
    sample = raw*7//32 + 4
    return max(1,(base-2*n)//(sample+n)), max(1,base//sample)


def layer_data(pair, pos):
    k, v = pair
    return torch.stack((rotate(k[0,:,4:],pos,True), v[0,:,4:].float()))


def sketch_indices(kv, pos, count):
    """Select far-apart positions in a fixed channel subsample of every head and layer."""
    parts = []
    for li, pair in enumerate(kv):
        x = layer_data(pair,pos)[...,li%32::32]
        x = x.permute(2,0,1,3).reshape(pos.numel(),-1)
        parts.append((x-x.mean(0))/x.std(0,correction=0).clamp_min(1e-4))
    z = torch.cat(parts,1)
    z = z / z.norm(dim=1,keepdim=True).clamp_min(1e-6)
    # Start with the document boundary. A position cannot be selected twice, even on a constant file.
    chosen = torch.empty(count,dtype=torch.long,device=pos.device)
    chosen[0] = pos.numel()-1
    similarity = z.new_full((len(z),),-2.)
    for i in range(1,count):
        pivot = z.index_select(0, chosen[i-1:i])
        similarity = torch.maximum(similarity,(z @ pivot.T).flatten())
        similarity.scatter_(0,chosen[i-1:i],2.)
        chosen[i] = similarity.argmin()
    return chosen


def atoms(kv, idx):
    absolute = idx+4
    prefix = torch.stack([torch.stack([a[0,:,:4] for a in pair]) for pair in kv]).bfloat16()
    sampled = []
    for k,v in kv:
        keys = rotate(k[0].index_select(1,absolute),absolute,True)
        sampled.append(torch.stack((keys,v[0].index_select(1,absolute).float())))
    x = torch.stack(sampled).reshape(-1,32)
    scale = (.71*x.square().mean(-1,keepdim=True).sqrt()).clamp_min(1e-6).half()
    q = ((x/scale.float()).round().clamp(-3,3).int()+3).view(-1,8)
    shifts = torch.arange(8,dtype=torch.int32,device=x.device)
    bits = torch.stack([(((q>>b)&1)<<shifts).sum(1,dtype=torch.int32).byte() for b in range(3)])
    return dict(prefix=prefix, scale=scale, packed=bits, where=idx.int())


def restore_atoms(data):
    packed, scale = data["packed"], data["scale"]
    shifts = torch.arange(8,dtype=torch.int32,device=packed.device)
    q = torch.zeros((packed.shape[1],8),dtype=torch.int32,device=packed.device)
    for b, plane in enumerate(packed):
        q |= ((plane[:,None].int() >> shifts)&1) << b
    shape = (*data["prefix"].shape[:-2],data["where"].numel(),data["prefix"].shape[-1])
    return ((q.reshape(-1,32).float()-3)*scale.float()).reshape(shape)


def moments(kv, pos, sample):
    """Accumulate sufficient statistics without a full token-by-all-channels matrix."""
    s = sample.shape[-2]
    gram = sample.new_zeros(s,s)
    cross = sample.new_zeros(pos.numel(),s)
    norms = sample.new_zeros(pos.numel(),1)
    for li,pair in enumerate(kv):
        y = layer_data(pair,pos)
        a = sample[li]
        mu = a.mean(-2,keepdim=True)
        scale = (y-mu).square().mean((-1,-2),keepdim=True).sqrt().clamp_min(1e-6)
        x = ((a-mu)/scale).permute(2,0,1,3).reshape(s,-1)
        target = ((y-mu)/scale).permute(2,0,1,3).reshape(len(pos),-1)
        gram.addmm_(x,x.T)
        cross.addmm_(target,x.T)
        norms.add_(target.square().sum(-1,keepdim=True))
    return gram, cross, norms


def coefficients(stats, arm):
    gram, cross, norms = stats
    s = len(gram)
    if arm=="affine":
        stabilizer = (.015 * gram.diagonal().mean()).clamp_min(1e-5)
        a = torch.linalg.solve(gram+stabilizer*torch.eye(s,device=gram.device),cross.T).T
    elif arm=="local":
        dist = (norms+gram.diagonal()-2*cross).clamp_min(1e-5)
        val, ind = dist.topk(min(4,s),largest=False)
        w = val.reciprocal().square()
        a = torch.zeros_like(cross).scatter_(1,ind,w/w.sum(1,keepdim=True).clamp_min(1e-30))
    else:
        raise ValueError("unknown arm")
    step = (a.abs().amax(-1,keepdim=True)/127).clamp_min(1e-6).half()
    return dict(mix=(a/step.float()).round().clamp(-127,127).to(torch.int8), step=step)


def encode(kv, arms):
    n = kv[0][0].shape[2]
    if n < 64:
        return {arm:dict(short=[(k.clone(),v.clone()) for k,v in kv]) for arm in arms}
    pos = torch.arange(4,n,device=kv[0][0].device)
    raw = sum(x.numel()*2 for pair in kv for x in pair)//n
    small, large = sizes(n, raw)
    idx = sketch_indices(kv,pos,large)
    outputs = {}
    if "drop" in arms:
        outputs["drop"] = atoms(kv,idx.sort().values)
    fits = [arm for arm in arms if arm!="drop"]
    if fits:
        sample = atoms(kv,idx[:small].sort().values)
        stats = moments(kv,pos,restore_atoms(sample))
        for arm in fits:
            outputs[arm] = dict(**sample,**coefficients(stats,arm))
    return outputs


def decode(data):
    if "short" in data:
        return data["short"]
    sample = restore_atoms(data)
    idx = data["where"].long()
    mix = data["mix"].float()*data["step"].float() if "mix" in data else None
    pos = torch.arange(4,len(mix)+4,device=idx.device) if mix is not None else idx+4
    cache = []
    for li, a in enumerate(sample):
        if mix is not None:
            mu = a.mean(-2,keepdim=True)
            whole = mu + mix @ (a-mu)
            whole.index_copy_(-2,idx,a)
        else:
            whole = a
        k = rotate(whole[0],pos).bfloat16()
        v = whole[1].bfloat16()
        cache.append(tuple(torch.cat((p,x),-2)[None] for p,x in zip(data["prefix"][li],(k,v))))
    return cache


class KVCompressor:
    query_window = 1

    def __init__(self, model, tokenizer):
        pass

    def compress(self, kv, queries, info):
        return encode(kv, ["affine"])["affine"]

    def decompress(self, obj):
        return decode(obj)
