"""Recompute exact QA scores and byte sums, retaining every non-overlapping validation result."""
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p29.screen import bench2,harness
from notes.p56.audit import combine, digest as control_digest
from notes.p58.fit import build
from notes.p58.panels import NAMES, EXTRA, ROOT, panel_items

OUT = Path("../out")
PACK = ROOT/"p58-fit/kvhack/corrected"
CODE = "4d4c5a78dd1f7c5c12a4aebbdb5d3f33a4b7160497956255c320e434d6643c4c"
ASSET = "c789fba6948b0ad23d23fa6fca68acd1f2c033e1d4d7e5f7bda7a7e11864c790"


def digest():
    code = (PACK/"compress.py").read_bytes()
    assets = (PACK/"assets.pt").read_bytes()
    assert 0<len(code)<=1<<20 and 0<len(assets)<=100<<20
    assert code==build() and hashlib.sha256(code).hexdigest()==CODE
    assert hashlib.sha256(assets).hexdigest()==ASSET
    return dict(code=CODE,assets=ASSET,code_bytes=len(code),asset_bytes=len(assets))


def inspect(panel,tok,hashes):
    folder = ROOT/("p58-"+panel)/"out"
    assert all((folder/f).read_text().strip()=="0" for f in ("inner_rc.txt","rc.txt"))
    d = json.loads((folder/"summary.json").read_text())
    assert d["panel"]==panel and d["hashes"]==hashes
    assert d["torch"].startswith("2.11.0") and d["transformers"]=="4.57.6"
    expected = panel_items(panel,tok)
    groups = [json.loads(line) for line in (folder/"pairs.jsonl").read_text().splitlines()]
    assert len(groups)==len(expected)==len(d["ids"])==len(d["contexts"])
    assert hashlib.sha256("\n".join(d["ids"]).encode()).hexdigest()==d["items"]
    for i,(group,(shard,it,n)) in enumerate(zip(groups,expected)):
        uid = harness.item_identity(it)
        ctx = hashlib.sha256(it["context"].encode()).hexdigest()
        assert uid==d["ids"][i] and ctx==d["contexts"][i]
        assert set(group)=={"full","control","corrected"} and 4096<=n<=16384
        for row in group.values():
            assert row["shard"]==shard and row["item_hash"]==uid and row["n"]==n and row["id"]==it["id"]
            assert row["orig"]==147456*n and row["nbytes"]>0 and row["kept_frac"]==1
            assert row["answer"]==list(it["answer"]) and row["task"]==it["task"]
            assert row["score"]==harness.score(row["pred"],it["answer"],it["task"])
            if shard=="mrcr":
                assert row["custom"]==bench2.mrcr_score(row["pred"],it["answer"],it.get("random_string_to_prepend",""))
            if shard=="lb":
                assert row["custom"]==bench2.score_row(row["pred"],it["answer"])["token_f1"]
            assert 0<row["t_total"] and 0<row["peak_gb"]
        assert group["control"]["nbytes"]==group["corrected"]["nbytes"]
    totals = combine(groups)
    for key in ("count","P","score","raw","wire","ratio"):
        assert totals[key]==d["report"]["all"]["corrected"][key]
    return d,groups


def summarize(groups):
    m = combine(groups)
    m["control"] = math.fsum(g["control"]["score"] for g in groups)
    if all("custom" in g["full"] for g in groups):
        m["aux_sums"] = {a:math.fsum(g[a]["custom"] for g in groups) for a in groups[0]}
    return m


def main():
    from notes.p29.screen import REV
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL,revision=REV,local_files_only=True)
    hashes = {"corrected":digest(),"control":control_digest()}
    rows,panels,items = {},{},{}
    ids,contexts = set(),set()
    for name in NAMES+EXTRA:
        d,groups = inspect(name,tok,hashes)
        for uid,ctx in zip(d["ids"],d["contexts"]):
            assert uid not in ids and ctx not in contexts
            ids.add(uid)
            contexts.add(ctx)
        panels[name] = summarize(groups)
        items[name] = d["items"]
        rows[name] = groups
    def pool(names):
        return summarize([x for name in names for x in rows[name]])
    all_items = pool(NAMES+EXTRA)
    nonpilot = pool(NAMES[1:]+EXTRA)
    fresh = pool(EXTRA)
    domains = dict(ruler=pool(("pilot","confirm")),lb=pool(("lb","docs0","docs1")),
                   mrcr=pool(("mrcr","dialog0","dialog1","dialog2")))
    assert domains["mrcr"]["count"]==24
    weak = [k for k,r in domains.items() if r["P"] is None or r["P"]<95]
    result = dict(**hashes["corrected"],**all_items,original=pool(NAMES),nonpilot=nonpilot,
                  fresh=fresh,domains=domains,panels=panels,weak=weak,items=items,passed=False)
    check = json.loads(Path("roundtrip.json").read_text())
    assert check["hashes"]==hashes["corrected"] and check["verified_lengths"]==[4096,16384] and check["independent"]
    result["check"] = check
    (OUT/"audit.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("pooled",all_items,"excluding pilot",nonpilot,"fresh",fresh,flush=True)
    print("domains",domains,flush=True)
    scores = [all_items,nonpilot,fresh]
    if weak or not all(r["P"] is not None and r["P"]>=95 and r["ratio"]>200 and r["worst"]<60 and
                       r["peak"]<=29 and r["score"]>=r["control"] for r in scores):
        return
    result.update(passed=True, check=check)
    dest = OUT/"candidate"
    dest.mkdir()
    for file in ("compress.py","assets.pt"):
        shutil.copyfile(PACK/file,dest/file)
    (OUT/"verified.json").write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
