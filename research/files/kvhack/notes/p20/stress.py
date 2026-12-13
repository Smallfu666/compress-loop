"""Isolate the P20 lane change at 16k-scale symbol counts, without weights or data."""
import inspect
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "solutions"))
import v10


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def trial(encode, symbols, groups):
    start = clock()
    wire = encode(symbols, groups, None)
    middle = clock()
    decoder = v10.ContextQueues(wire, None)
    for sym, group in zip(symbols, groups):
        assert torch.equal(sym, decoder.take(group))
    assert torch.equal(decoder.cursor, decoder.ends)
    end = clock()
    return dict(symbols=wire["n"], lanes=wire["states"].numel(),
                raw_stream_bytes=sum(t.nbytes for t in wire.values() if isinstance(t, torch.Tensor)),
                encode=middle-start, decode_and_check=end-middle)


if __name__ == "__main__":
    assert v10.CTX_GROUPS == 800 and v10.SIDE and torch.cuda.is_available()
    old = inspect.getsource(v10._ctx_encode)
    target = "(n + 1023) // 1024"
    assert old.count(target) == 1
    ns = vars(v10).copy()
    exec(compile(old.replace(target, "(n + 3071) // 3072"), "p20", "exec"), ns)
    torch.manual_seed(115)
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    for size in (131073, 3276801):
        groups = [torch.randint(800, (size,), device="cuda", dtype=torch.int16) for _ in range(72)]
        symbols = [torch.randn(size, device="cuda").mul_(.79).round_().short() for _ in groups]
        result = {name:trial(fn, symbols, groups)
                  for name, fn in (("control", v10._ctx_encode), ("longer", ns["_ctx_encode"]))}
        assert result["longer"]["lanes"] == (72*size + 3071)//3072
        print(json.dumps(result), flush=True)
