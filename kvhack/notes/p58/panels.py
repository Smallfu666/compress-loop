"""Fixed, outcome-independent expansion sets. The original development rows stay in every audit."""
import hashlib
import json
import os
from pathlib import Path

from notes.p29.screen import bench2, harness
from notes.p36.transfer import actual_length
from notes.p46.screen import panel_items as original

ROOT = Path.cwd().parents[1]
NAMES = ("pilot","confirm","lb","mrcr")
EXTRA = ("dialog0","dialog1","dialog2","docs0","docs1")


def unique(panel, tok):
    seen, contexts = set(), set()
    for name in NAMES:
        prev = json.loads((ROOT/("p56-"+name)/"out/summary.json").read_text())
        seen.update(prev["ids"])
        contexts.update(prev["contexts"])
    assert len(seen)==len(contexts)==52
    task = "mrcr" if panel.startswith("dialog") else "lb"
    key = "mrcr" if task=="mrcr" else "bench2"
    path = Path(os.environ["SB_DATA2"])/key/(key+"-validation.jsonl")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    print("source file sha256",sha,flush=True)
    data = bench2.load_items(path,"validation")
    if task=="lb":
        assert len(data)==39 and sha=="b49193153df752ac7da7a0a1bf02f4942df5743e2f0d78e66fa21f2b2da8655b"
    else:
        assert len(data)==24
    todo = []
    for index,item in enumerate(data):
        uid = harness.item_identity(item)
        ctx = hashlib.sha256(item["context"].encode()).hexdigest()
        if uid in seen or ctx in contexts:
            print("prior item or context",index,flush=True)
            continue
        n = actual_length(tok,item)
        if not 4096<=n<=16384:
            print("outside band",index,n,flush=True)
            continue
        todo.append((task,item,n))
        contexts.add(ctx)
        seen.add(uid)
    if task=="mrcr":
        assert len(todo)==18
    print("eligible",len(todo),flush=True)
    return todo


def panel_items(panel,tok):
    if panel in NAMES:
        return original(panel,tok)
    if panel not in EXTRA:
        raise ValueError(panel)
    stride = 3 if panel.startswith("dialog") else 2
    return unique(panel,tok)[int(panel[-1])::stride]
