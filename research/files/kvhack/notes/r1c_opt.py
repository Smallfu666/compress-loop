import json, torch, pathlib
sens=torch.load("kvhack/out/sens_r1c.pt",map_location="cpu",weights_only=True)["sens"].double()
rows=json.loads(pathlib.Path("kvhack/notes/r1c_layers.json").read_text())["layers"]
L=len(rows)
C=torch.tensor([r["K"]["ncol_fit"]+r["V"]["ncol_fit"] for r in rows],dtype=torch.float64)
s=sens.sum(1)
def curve(d):
    ks=sorted(float(k) for k in d); ys=[d[f"{x:g}"] for x in ks]
    def g(p):
        if p<=ks[0]: return ys[0]
        if p>=ks[-1]: return ys[-1]
        for i in range(len(ks)-1):
            if ks[i]<=p<=ks[i+1]:
                t=(p-ks[i])/(ks[i+1]-ks[i]); return ys[i]*(1-t)+ys[i+1]*t
    return g
cur=[(curve(rows[l]["K"]["dropped_frac"]),curve(rows[l]["V"]["dropped_frac"])) for l in range(L)]
def f(l,p): return 0.5*(cur[l][0](p)+cur[l][1](p))
def loss(k): return float(sum(float(s[l])*f(l,float(k[l])) for l in range(L)))
budget=0.10*float(C.sum())
p=torch.full((L,),0.10,dtype=torch.float64)
for it in range(6000):
    h=1e-4
    g=torch.tensor([(f(l,float(p[l])+h)-f(l,float(p[l])-h))/(2*h)*float(s[l]) for l in range(L)],dtype=torch.float64)
    p=(p-0.02*g).clamp(0.05,0.20)
    for _ in range(40):
        over=float((p*C).sum())-budget
        if abs(over)<1e-10: break
        free=(p>0.0501)&(p<0.1999)
        if not bool(free.any()): break
        p=(p-torch.where(free,over/float(C[free].sum()),torch.zeros(L,dtype=torch.float64))).clamp(0.05,0.20)
flat=torch.full((L,),0.10,dtype=torch.float64)
print(f"flat .10 loss {loss(flat):.4f}   optimised loss {loss(p):.4f}   gain {100*(1-loss(p)/loss(flat)):+.2f}%")
print(f"optimised keep {float(p.min()):.3f}..{float(p.max()):.3f}, price-avg {float((p*C).sum()/C.sum()):.4f}")
print("keep:", " ".join(f"{float(v):.3f}" for v in p))
r=s/C
print(f"s/C max/min {float(r.max()/r.min()):.2f}x  sd/mean {float(r.std()/r.mean()):.2f}")
print(f"sens K max/min {float(sens[:,0].max()/sens[:,0].min()):.2f}x, w/o L35 {float(sens[:-1,0].max()/sens[:-1,0].min()):.2f}x")
print(f"sens V max/min {float(sens[:,1].max()/sens[:,1].min()):.2f}x, w/o L35 {float(sens[:-1,1].max()/sens[:-1,1].min()):.2f}x")
# pure sensitivity ranking (price ignored): what a flat-price allocator would do
print("most sensitive (s):", " ".join(f"L{l}" for l in torch.argsort(s,descending=True)[:6].tolist()))
print("least sensitive (s):", " ".join(f"L{l}" for l in torch.argsort(s)[:6].tolist()))

# bytes at equal modelled loss: shrink the budget until loss hits the flat-.10 value
def solve(target):
    lo,hi=0.05,0.10
    for _ in range(40):
        mid=(lo+hi)/2; B=mid*float(C.sum())
        q=torch.full((L,),0.10,dtype=torch.float64)
        for it in range(2500):
            h=1e-4
            g=torch.tensor([(f(l,float(q[l])+h)-f(l,float(q[l])-h))/(2*h)*float(s[l]) for l in range(L)],dtype=torch.float64)
            q=(q-0.02*g).clamp(0.05,0.20)
            for _ in range(30):
                over=float((q*C).sum())-B
                if abs(over)<1e-10: break
                free=(q>0.0501)&(q<0.1999)
                if not bool(free.any()): break
                q=(q-torch.where(free,over/float(C[free].sum()),torch.zeros(L,dtype=torch.float64))).clamp(0.05,0.20)
        if loss(q) <= target: lo=mid
        else: hi=mid
    return lo
avg=solve(loss(flat))
print(f"equal-loss budget: avg keep {avg:.4f} vs flat 0.10  -> ratio {62.49*(0.20/avg):.1f}x vs {62.49*(0.20/0.10):.1f}x "
      f"({100*(0.10/avg-1):+.1f}% bytes)")
