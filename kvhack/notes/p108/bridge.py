"""Recompute two predeclared scorings on identical outputs for #232. No fitting."""
import hashlib
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from notes.p104.diagnose import JOBS, load_candidate, SRC, CODE, ASSET, files, REV, harness, OUT


def summarize(groups, continuous):
    def score(row):
        if continuous and row["shard"] == "mrcr":
            return row["custom"]
        return row["score"]

    pairs = [(score(g["corrected"]), score(g["full"])) for g in groups]
    score_sum, full = (math.fsum(v) for v in zip(*pairs))
    return dict(n=len(groups), score=score_sum, full=full, P=100*score_sum/full if full else None,
                wins=sum(a-b >= .25 for a, b in pairs), losses=sum(b-a >= .25 for a, b in pairs),
                below_quarter=sum(a < .25 for a, b in pairs))


def main():
    assert harness.PROTOCOL == "agnostic:mask=normal"
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL, revision=REV, local_files_only=True)
    baseline = files(SRC, CODE, ASSET)
    result = {}
    for name, job in JOBS.items():
        batch, hashes, items = load_candidate(job, tok, baseline)
        rows = [g for _, g in batch.values()]
        # load_candidate verifies the primary scores and the prefix/difflib field from each prediction.
        signature = hashlib.sha256("\n".join(batch).encode()).hexdigest()
        if not result:
            keys = list(batch)
            original = [g["full"] for g in rows]
        assert list(batch) == keys and [g["full"] for g in rows] == original
        talk = [g for g in rows if g["full"]["shard"] == "mrcr"]
        assert len(talk) == 24
        result[name] = dict(sha=hashes["code"], main=summarize(rows, False),
                            bridge=summarize(rows, True), mrcr=summarize(talk, True))
    assert result["P82"]["main"]["score"] == 48 and result["P82"]["main"]["full"] == 51
    groups = {}
    for shard in ("r4", "r8", "r16", "lb", "mrcr"):
        ns = [r["n"] for r in original if r["shard"] == shard]
        assert 4096 <= min(ns) <= max(ns) <= 16384
        groups[shard] = dict(n=len(ns), low=min(ns), high=max(ns),
                             buckets=[sum(a <= n < b for n in ns)
                                      for a, b in ((4096,8192),(8192,12288),(12288,16385))])
    report = dict(complete=True, items=signature, lengths=groups, scores=result)
    (OUT/"probe.json").write_text(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
