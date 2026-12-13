import json, math, torch, pathlib
CAP = str(pathlib.Path.home() / "tmp/compress-hackathon-prep/kv1211/autocache-search/captured")
store=torch.load(f"{CAP}/klt_v1.pt",map_location="cpu",weights_only=True)
basis,var=store["head_all"]; var=var.float()          # [36,2,8,128] fitted coefficient variance, standardized units
steps=(1.6,1.5)                                       # K,V steps of the 663 family
sens=torch.load("kvhack/out/sens_r1c.pt",map_location="cpu",weights_only=True)["sens"].double()
rows=json.loads(pathlib.Path("kvhack/notes/r1c_layers.json").read_text())["layers"]
L=len(rows)
def curve(d):
    ks=sorted(float(k) for k in d); ys=[d[f"{x:g}"] for x in ks]
    def g(p):
        p=min(max(p,ks[0]),ks[-1])
        for i in range(len(ks)-1):
            if ks[i]<=p<=ks[i+1]:
                t=(p-ks[i])/(ks[i+1]-ks[i]); return ys[i]*(1-t)+ys[i+1]*t
        return ys[-1]
    return g
F=[[curve(r["K"]["dropped_frac"]),curve(r["V"]["dropped_frac"])] for r in rows]
# real price: model entropy of a uniform quantiser per coded column, bits per kept row
bits=torch.zeros(L,2,dtype=torch.float64); ncol=torch.zeros(L,2,dtype=torch.float64)
for l in range(L):
    for j in range(2):
        v=var[l,j].double().clamp_min(1e-24).sqrt()
        s=steps[j]
        b=(2*(v/s).log2()).round().long()
        coded=b>=-4
        ent=(2*(v/s).log2()).clamp_min(1.0)            # bits per symbol, floored at 1 bit
        bits[l,j]=float(ent[coded].sum()); ncol[l,j]=float(coded.sum())
print("price of one kept row (bits, sum of per-column model entropy):")
print(f"  K mean {float(bits[:,0].mean()):.0f} bits  (cols {float(ncol[:,0].mean()):.0f})")
print(f"  V mean {float(bits[:,1].mean()):.0f} bits  (cols {float(ncol[:,1].mean()):.0f})")
print(f"  V/K price ratio {float(bits[:,1].mean()/bits[:,0].mean()):.2f}x")
sK=[float(sens[l,0]) for l in range(L)]; sV=[float(sens[l,1]) for l in range(L)]
h=0.005
def marg(j,s,p):
    return sum(s[l]*abs((F[l][j](p+h)-F[l][j](p-h))/(2*h))/float(bits[l,j]) for l in range(L))
def loss(pK,pV): return sum(sK[l]*F[l][0](pK)+sV[l]*F[l][1](pV) for l in range(L))
BK=float(bits[:,0].sum()); BV=float(bits[:,1].sum())
print(f"\nK share of the bytes at equal keep: {BK/(BK+BV):.2f}")
print("keep   K/V marginal-loss-per-bit   best split at equal bytes    model change")
for p in (0.20,0.15,0.12,0.10):
    r=marg(0,sK,p)/marg(1,sV,p); budget=p*(BK+BV); base=loss(p,p); best=None
    for i in range(1,600):
        pK=i/1000.0; pV=(budget-pK*BK)/BV
        if not (0.02<=pV<=0.45): continue
        l_=loss(pK,pV)
        if best is None or l_<best[0]: best=(l_,pK,pV)
    print(f"  {p:.2f}      {r:.2f}x                    pK {best[1]:.3f} / pV {best[2]:.3f}      {100*(best[0]/base-1):+.2f}%")
budget=0.12*(BK+BV)
for pK in (0.13,0.14,0.15,0.16):
    pV=(budget-pK*BK)/BV
    print(f"  pK {pK:.2f} -> pV {pV:.3f} bytes-equal: {100*(loss(pK,pV)/loss(0.12,0.12)-1):+.2f}%")
