"""Aggregate-only, deliberately unattainable upper bounds. No per-prompt route is retained."""
import hashlib
import json
from fractions import Fraction
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p29.screen import harness,REV
from notes.p79.replay import OUT,ROOT,complete,files,SRC,CODE,ASSET,SETS
from notes.p79.audit import loadjob

FIXED = {
    69:("81842fad7743e8c0972f573ea5ee9cf835ae9645fbaaf9d0c60e36b6c36d92a0",
        "c789fba6948b0ad23d23fa6fca68acd1f2c033e1d4d7e5f7bda7a7e11864c790"),
    71:("48234ae2b27bbb62c3329afdca39e2226e35cb967083d41bdcfc1ed66a7c5375",
        "7c9b2d8c0c1ec2898664689cd9c1445e34f22fd4cf0d9f79cff19cfe3b393cfd"),
    72:("4d4c5a78dd1f7c5c12a4aebbdb5d3f33a4b7160497956255c320e434d6643c4c",
        "acdb3158f520a53b2984ef1abcd6beceaf8c0e05532c7ef0ae84e965fa693996"),
    73:("89aaf76a7304b4535368da6bff5b787e1b62afdd2c53185515cafb305bcdff52",
        "1679c8a811655d47c084fbfc109896aea16c108f94bc6912b957298738881fbc"),
    75:("7b410953b8ff7a2cea57e7b47eb775e1cad3b5cb577503c23152ecc3b7d02fd0",
        "3219ccdb6aad80c9c47405bfdb88211f3674bb8552c5a5db7453f7210d66f582"),
    79:("382e498a2d52484475133a0de2b7b06e8e1a126a7498bbbdb4b77e9c29a20ec7",
        "0b5a70c07c101f3cf291f96c03732d7eda481f1b24e47247dc6b2255dac189d0"),
}


def fetch(i,tok):
    tag = f"p{i}-"
    code,asset = FIXED[i]
    hashes = dict(control=files(SRC,CODE,ASSET),corrected=files(ROOT/(tag+"fit")/"kvhack/corrected",code,asset))
    folder = ROOT/(tag+"audit")/"out"
    complete(folder)
    audit = json.loads((folder/"audit.json").read_text())
    assert audit["code"]==code and audit["assets"]==asset and audit["count"]==96
    assert audit["check"]["independent"] and audit["check"]["verified_lengths"]==[4096,16384]
    rows = {}
    contexts = set()
    for name,panels in SETS.items():
        key = tag+name
        meta,batch = loadjob(key,panels,tok,hashes)
        assert meta["items"]==audit["items"][key]
        contexts.update(meta["contexts"])
        for _,g in batch:
            rows[g["full"]["item_hash"]] = g
    assert len(rows)==len(contexts)==96
    assert sum(g["corrected"]["nbytes"] for g in rows.values())==audit["wire"]
    assert abs(sum(g["corrected"]["score"] for g in rows.values())-audit["score"])<1e-7
    print(i,len(rows),audit["score"],audit["wire"],flush=True)
    return rows


def bound(rows,columns):
    # Keep only minimum cost per achievable total credit. No backpointer can reveal decisions.
    dp = {Fraction():0}
    for group in rows:
        updated = {}
        for arm in columns:
            rec = group[arm]
            credit = Fraction(rec["score"]).limit_denominator(10000)
            assert abs(float(credit)-rec["score"])<1e-10
            for total,cost in dp.items():
                updated[total+credit] = min(cost+rec["nbytes"],updated.get(total+credit,10**30))
        dp = updated
    raw = sum(g["full"]["orig"] for g in rows)
    full = sum(g["full"]["score"] for g in rows)
    def report(target):
        candidates = [s for s,c in dp.items() if raw>target*c]
        if not candidates:
            return None
        s = max(candidates)
        return dict(score=float(s),P=100*float(s)/full,bytes=dp[s],ratio=raw/dp[s])
    return dict(count=len(rows),raw=raw,full=full,unlimited=report(0),over200=report(200),over300=report(300),
                missed_by_all=sum(max(g[a]["score"] for a in columns)<g["full"]["score"] for g in rows))


def main():
    start = time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL,revision=REV,local_files_only=True)
    runs = {i:fetch(i,tok) for i in FIXED}
    assert all(d.keys()==runs[69].keys() for d in runs.values())
    rows = []
    for uid,ref in runs[69].items():
        assert all(d[uid][k]["pred"]==ref[k]["pred"] and d[uid][k]["score"]==ref[k]["score"]
                   for d in runs.values() for k in ("full","control"))
        group = {"full":ref["full"],58:ref["control"]}
        group.update({i:d[uid]["corrected"] for i,d in runs.items()})
        rows.append(group)
    counts = {}
    for a,b in ((72,73),(72,75),(73,75)):
        counts[f"{a}-{b}"] = dict(different_predictions=sum(g[a]["pred"]!=g[b]["pred"] for g in rows),
                                   different_scores=sum(g[a]["score"]!=g[b]["score"] for g in rows))
    result = dict(primary=bound(rows,[58,69,71,79]),expanded=bound(rows,[58,*FIXED]),
                  observed=counts,diagnostic_only=True,seconds=time.monotonic()-start,
                  ids=hashlib.sha256("\n".join(sorted(runs[69])).encode()).hexdigest(),
                  gpu=torch.cuda.get_device_name())
    (OUT/"frontier.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(result,flush=True)


if __name__=="__main__":
    main()
