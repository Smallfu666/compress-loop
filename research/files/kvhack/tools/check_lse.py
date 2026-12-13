"""All row_lse paths must agree (flash, efficient, blocked matmul), causal and not."""
import importlib.util
import sys

import torch

spec = importlib.util.spec_from_file_location("sol", sys.argv[1])
sol = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sol)
torch.manual_seed(0)
q = torch.randn(1, 32, 700, 128, device="cuda", dtype=torch.bfloat16)
for causal, n in ((False, 3000), (True, 700)):
    k = torch.randn(1, 32, n, 128, device="cuda", dtype=torch.bfloat16)
    ref = sol.row_lse(q.float(), k.float(), causal, 128 ** -0.5, "matmul")
    for p in ("flash", "efficient", "matmul"):
        d = (sol.row_lse(q, k, causal, 128 ** -0.5, p) - ref).abs().max().item()
        print(f"causal={causal} {p:9s} max|diff|={d:.4f}")
        assert d < 0.05, p
print("ok")
