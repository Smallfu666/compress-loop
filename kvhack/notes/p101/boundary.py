"""Run write and read as separate processes inside one allocation, never in a candidate."""
import hashlib
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p29.screen import REV, harness
from notes.p51.fit import prefill
from notes.p101.replay import PACK, digest
from tools.sens import wikitext_segments

LENGTHS = (4096,16384)


def fingerprint(kv, n):
    assert len(kv)==36
    h = hashlib.sha256()
    for pair in kv:
        assert len(pair)==2
        for t in pair:
            assert t.dtype==torch.bfloat16 and tuple(t.size())==(1,8,n,128) and torch.isfinite(t).all()
            h.update(t.contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


def write():
    hashes = digest()
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL, revision=REV, local_files_only=True)
    model = harness.AutoModelForCausalLM.from_pretrained(harness.MODEL, revision=REV, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation="kvh", device_map="cuda").eval()
    versions = [p._version for p in model.parameters()]
    compressor = harness.load_solution(str(PACK/"compress.py"),model,tok)
    ref = harness.load_solution(str(PACK/"compress.py"),None,None)
    harness.check_hooks(model)
    records = []
    with torch.no_grad():
        for n in LENGTHS:
            seq = wikitext_segments(tok, 4, n)[-1]
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start = time.monotonic()
            harness.ST.update(mode="prefill",W=compressor.query_window,queries={},masks={})
            kv = prefill(model,seq)
            obj = compressor.compress(kv,[harness.ST["queries"][i] for i in range(36)],dict(input_ids=torch.tensor([seq],device="cuda"),context_length=n))
            torch.save(obj,f"boundary-{n}.pt")
            del kv
            torch.cuda.synchronize()
            t = time.monotonic()-start
            decoded = ref.decompress(obj)
            torch.cuda.synchronize()
            dt = time.monotonic()-start
            peak = torch.cuda.max_memory_allocated()/2**30
            assert dt<60 and peak<=29
            wire = Path(f"boundary-{n}.pt").stat().st_size
            assert wire>0 and wire<=2*147456*n
            records.append(dict(n=n,wire=wire,encoded=t,through_decode=dt,peak=peak,decoded=fingerprint(decoded,n)))
            del decoded,obj
            harness.check_hooks(model)
            assert [p._version for p in model.parameters()]==versions
            print(records[-1],flush=True)
    Path("write.json").write_text(json.dumps(dict(hashes=hashes,records=records)))


@torch.no_grad()
def read():
    report = json.loads(Path("write.json").read_text())
    assert digest()==report["hashes"]
    # There is no model or tokenizer in this process.
    dec = harness.load_solution(str(PACK/"compress.py"),None,None)
    verified = []
    for record in report["records"]:
        n = record["n"]
        payload = torch.load(f"boundary-{n}.pt",weights_only=True)
        assert fingerprint(dec.decompress(payload),n)==record["decoded"]
        verified.append(n)
        print("fresh process",n,"matched",flush=True)
    assert verified==list(LENGTHS)
    report.update(independent=True,verified_lengths=verified)
    Path("roundtrip.json").write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    {"write":write,"read":read}[sys.argv[1]]()
