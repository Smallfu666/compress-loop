"""Check the frozen 3072-symbol wire against the previous decoder, including escapes and partial lanes."""
import hashlib
import importlib.util
from pathlib import Path
import sys

import torch

from build import CONTROL


def module(directory, expected):
    path = directory / "compress.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
    spec = importlib.util.spec_from_file_location("packed", path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def check(old, new, n, pattern):
    g = torch.Generator().manual_seed(11000 + n)
    groups = torch.randint(old.CTX_GROUPS, (n,), dtype=torch.int16, generator=g)
    if pattern == "constant":
        symbols = torch.zeros_like(groups)
        groups.zero_()
    elif pattern == "escapes":
        symbols = torch.randint(-32768, 32768, (n,), dtype=torch.int16, generator=g)
        symbols[:8] = torch.tensor([-32768, -32, -31, 0, 1, 31, 32, 32767])
    else:
        symbols = torch.randn(n, generator=g).mul_(2.6).round_().short()
    # Simulate uneven block sizes, then request them in the encoder's original visit order.
    boundaries = [0, n // 7, n // 2, n]
    parts = [slice(a, b) for a, b in zip(boundaries, boundaries[1:]) if b > a]
    encoded = new._ctx_encode([symbols[s] for s in parts], [groups[s] for s in parts], None)
    assert encoded["states"].numel() == (n + 3071) // 3072
    decoded = old.ContextQueues(encoded, None)
    for s in parts:
        assert torch.equal(decoded.take(groups[s]), symbols[s])
    assert torch.equal(decoded.cursor, decoded.ends)
    print(n, pattern, encoded["states"].numel(), encoded["words"].numel(), "ok", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    base = module(Path(sys.argv[1]), CONTROL)
    arm = module(Path(sys.argv[2]), "6c26c44c98ebe2a35b5c0cd26ec4e10523e565d079560bb40b7b9f1848ee0ffb")
    for size in (1, 1023, 1024, 1025, 3071, 3072, 3073, 6143, 6144, 6145, 1048577, 4200007):
        check(base, arm, size, "normal")
    check(base, arm, 65539, "constant")
    check(base, arm, 65539, "escapes")
