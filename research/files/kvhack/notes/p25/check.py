"""Use the exact P24 tests and diagnostic with an explicitly built pack, in a new process."""
import sys
import subprocess
import tempfile
from pathlib import Path

here = Path(__file__).resolve().parent
pack = Path(".runs/factorized").resolve()
prev = here.parent / "p24"
with tempfile.TemporaryDirectory() as temp:
    target = Path(temp)
    # The decoder test re-imports the standalone file in a separate process.
    test = (prev/"test_v24.py").read_text()
    test = test.replace('str(Path(__file__).resolve().parents[2]/"solutions")', repr(str(pack)))
    test = test.replace("from v24 import", "from compress import")
    (target/"test_factor.py").write_text(test)
    subprocess.run([sys.executable, "-m", "pytest", "-q", target/"test_factor.py"], check=True)
sys.path[:0] = [str(pack),str(prev)]
import compress
import diagnose
import torch

diagnose.v24 = compress
import json
import io
torch.set_num_threads(2)
codec = compress.KVCompressor(None,None)
for n in (4096,8192,16384):
    torch.manual_seed(n)
    k,v = [torch.randn(1,8,n,128,dtype=torch.bfloat16) for _ in range(2)]
    obj = codec.compress([(k,v)], None, {})
    assert codec.decompress(obj)[0][0].shape == k.shape
    obj["sinks"] = torch.cat([obj["sinks"]]*36)
    obj["streams"] = tuple(tuple(torch.cat([x]*36, dim=int(i>=2)) for i,x in enumerate(group))
                           for group in obj["streams"])
    buf = io.BytesIO()
    torch.save(obj,buf)
    print("geometry", n, buf.tell(), 147456*n/buf.tell(), flush=True)
model, tok = diagnose.t.p11.load()
with open(".runs/components.jsonl","x") as out, torch.no_grad():
    for seed in (91,92):
        row = diagnose.evaluate(model,tok,seed)
        print(json.dumps(row,allow_nan=False), file=out, flush=True)
        print(seed, row["ratio"], diagnose.t.pool(row["arms"]["dictionary"]), flush=True)
