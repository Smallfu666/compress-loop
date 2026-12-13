import sys, torch
a = torch.load(sys.argv[1], weights_only=False); b = torch.load(sys.argv[2], weights_only=False)
ok = True
for k in ("w", "b", "q", "scale", "var", "unit"):
    x, y = a[k], b[k]
    same = torch.equal(x, y) if torch.is_tensor(x) else (x == y if not isinstance(x, dict) else all(torch.equal(x[i], y[i]) for i in x))
    print(k, same); ok &= bool(same)
p = a.get("pred"); print("pred", None if p is None else (p.get("order"), p.get("previous"), sorted(p.keys())))
print("BASIS_OK" if ok else "BASIS_DIFF")
