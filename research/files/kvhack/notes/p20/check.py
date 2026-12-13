"""Exact cache comparisons on the frozen head pack. No model or dataset needed."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import torch


def load(path):
    spec = importlib.util.spec_from_file_location("packed", path / "compress.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.KVCompressor(None, None)


def digest(cache):
    sha = hashlib.sha256()
    for layer in cache:
        assert len(layer) == 3
        for x in layer:
            assert torch.isfinite(x).all()
            sha.update(str((x.dtype, tuple(x.shape))).encode())
            sha.update(x.contiguous().view(torch.uint8).numpy().tobytes())
    return sha.hexdigest()


def compare(base, arm, n):
    torch.manual_seed(20 + n)
    scores = {i: torch.randn(8, n) for i in range(36)}
    kv = [(torch.randn(1, 8, n, 128, dtype=torch.bfloat16),
           torch.randn(1, 8, n, 128, dtype=torch.bfloat16)) for _ in range(36)]
    result = []
    with tempfile.TemporaryDirectory() as tmp:
        wire = Path(tmp) / "archive.pt"
        for pack in (base, arm):
            c = load(pack)
            c.seen = scores.copy()
            start = time.perf_counter()
            torch.save(c.compress(kv, None, {}), wire)
            elapsed = time.perf_counter() - start
            del c
            cold = subprocess.check_output([sys.executable, __file__, "decode", pack, wire], text=True)
            result.append(dict(size=wire.stat().st_size, encode=elapsed, decoded=cold.strip()))
    print(json.dumps(dict(n=n, control=result[0], longer=result[1])), flush=True)
    assert result[0]["decoded"] == result[1]["decoded"]


if __name__ == "__main__":
    torch.set_num_threads(2)
    if sys.argv[1] == "decode":
        print(digest(load(Path(sys.argv[2])).decompress(torch.load(sys.argv[3], weights_only=True))))
    else:
        for size in (4, 257, 4096):
            compare(Path(sys.argv[1]), Path(sys.argv[2]), size)
