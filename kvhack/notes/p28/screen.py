"""Small, predeclared public RULER screen. Execute from the repository root."""
import hashlib
import json
from pathlib import Path
import sys

import torch
import transformers

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import harness

REV = "b968826d9c46dd6066d109eabc6255188de91218"
PICKS = (0, 8, 14, 22)


def main():
    assert harness.PROTOCOL == "agnostic:mask=normal"
    print(torch.__version__, transformers.__version__, torch.cuda.get_device_name(), flush=True)
    items = []
    for length in (4096, 8192, 16384):
        rows = harness.load_items([length], 2, "kvh", 2)
        assert len(rows) == 26
        items.extend(rows[i] for i in PICKS)
    digest = hashlib.sha256("\n".join(harness.item_identity(r) for r in items).encode()).hexdigest()
    print("public set", digest, flush=True)
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL, revision=REV, local_files_only=True)
    model = harness.AutoModelForCausalLM.from_pretrained(
        harness.MODEL, revision=REV, dtype=torch.bfloat16, device_map="cuda",
        attn_implementation="kvh", local_files_only=True).eval()
    assert (getattr(model.config, "_commit_hash", None) or REV) == REV
    from solutions import v28
    assert digest == "655962620f272b310ce6ad543bd9e1fdbdaef6a3e4647c33faeb0554f748563f"
    extra = []
    for length in (4096,8192,16384):
        rows = harness.load_items([length],2,"kvh",2)
        extra.extend(rows[i] for i in (1,9,15,23))
    d2 = hashlib.sha256("\n".join(harness.item_identity(r) for r in extra).encode()).hexdigest()
    assert d2 == "9eadd5c6660eb83e593b2364352ab90d00c3e103c57696e19917f0462a87ea81"
    assert len(set(map(harness.item_identity, items+extra)))==24

    class Encoder(v28.KVCompressor):
        def __init__(self, arm):
            super().__init__(model,tok)
            self.arm=arm

        def compress(self, kv, queries, info):
            return v28.encode(kv,[self.arm])[self.arm]

    arms=["drop","affine","local"]
    enc={a:Encoder(a) for a in arms}
    dec={a:harness.load_solution("kvhack/solutions/v28.py",None,None) for a in arms}
    harness.check_hooks(model)
    with open("out/v28.jsonl","x") as out:
        for phase,panel,reference in (("screen",items,12.),("confirm",extra,11.)):
            rows={a:[] for a in arms}
            for item in panel:
                for arm in arms:
                    torch.cuda.reset_peak_memory_stats()
                    r = harness.run_item(model,tok,enc[arm],dec[arm],item)
                    harness.check_hooks(model)
                    n = r["n"]
                    assert r["orig"]==n*147456
                    assert r["kept_frac"]==((4+v28.sizes(n,147456)[1])/n if arm=="drop" else 1.)
                    r.update(arm=arm,phase=phase,item_hash=harness.item_identity(item),
                             protocol=f"{harness.PROTOCOL}:model={harness.MODEL}@{REV}",
                             peak_gb=torch.cuda.max_memory_allocated()/2**30,ratio=r["orig"]/r["nbytes"])
                    rows[arm].append(r)
                    print(json.dumps(r),file=out,flush=True)
                    print(phase,arm,r["id"],r["score"],r["ratio"],r["t_total"],flush=True)
            metrics={}
            for arm,lst in rows.items():
                metrics[arm]=dict(rate=sum(r["orig"] for r in lst)/sum(r["nbytes"] for r in lst),
                                  score=sum(r["score"] for r in lst),slowest=max(r["t_total"] for r in lst))
            advance=[a for a in arms[1:] if metrics[a]["rate"]>120 and metrics[a]["score"]>=.95*reference
                     and metrics[a]["score"]>metrics["drop"]["score"] and metrics[a]["slowest"]<=60]
            print(json.dumps(dict(phase=phase,metrics=metrics,passing=advance)),flush=True)
            if not advance:
                break
            arms=["drop",*advance]


if __name__=="__main__":
    main()
