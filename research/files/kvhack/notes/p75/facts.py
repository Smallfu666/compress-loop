"""Synthetic entity binding. One record gives a location, a second gives its ticket number."""
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p51.fit import prefill
from notes.p54.probe import harness,N,score
from notes.p61.prompts import load

FIRST = "Field Valley Moor Swan Oak Heather Dawn Birch Sand Pearl Jade South Old New Grey Green Stone North Bright Gold Wind".split()
LAST = "Point Town Park Center Village Island Harbor Hill Glen Lake Place Gate Crossing View Market Mill Farm Bridge Dock Bay".split()
NAMES = "Alma Ronan Tina Luca Joel Rose Sarah Noor Yusuf June Linda Clara Stan Sofia Sandy Peng Mona Asma Casey".split()
FAMILY = "Kennedy Hsu Chang Smith Haddad Cruz Lee Stein Zhou Klein Palmer Garcia Diaz Webb Lin Hill Brown Flores".split()
ITEMS = ("wrought iron benches","art books","family photographs","mosaic panels","stained glass",
         "furniture","water jugs","luggage racks","wooden chests","handmade quilts")
Q,T = 6,6


def examples(tok,count,seed):
    def ids(s):
        return tok(s,add_special_tokens=False).input_ids
    rng = random.Random(seed)
    data = []
    for _ in range(count):
        people = rng.sample([f"{a} {b}" for a in NAMES for b in FAMILY],68)
        towns = rng.sample([f"{a} {b}" for a in FIRST for b in LAST],68)
        numbers = rng.sample(range(100000,1000000),68)
        text = ["<|im_start|>user\nThe association runs an annual fair. Read these records from the local archives. "
                "Each coordinator manages one fair site. Each site has its own delivery ticket.\n"]
        for i in rng.sample(range(68),68):
            text.append(rng.choice((
                f"At the spring meeting {people[i]} was appointed coordinator for the fair at {towns[i]}.",
                f"The committee has chosen {people[i]} to coordinate the fair at {towns[i]}.",
                f"{people[i]} manages the {towns[i]} fair on behalf of the association.")))
        for i in rng.sample(range(68),68):
            text.append(f"The {towns[i]} delivery of {rng.choice(ITEMS)} was recorded under ticket number {numbers[i]}.")
        seq = ids("\n".join(text)+"\n\nAppendix.\n")
        assert len(seq)<N
        while len(seq)<N:
            seq += ids(f"At {rng.choice(towns)} the organisers checked {rng.choice(ITEMS)}. "
                       f"The remaining {rng.choice(ITEMS)} arrived by train.\n")
        tags = []
        for j,i in enumerate(rng.sample(range(68),Q)):
            subject = (f"the {towns[i]} fair" if j%2==0 else f"the fair coordinated by {people[i]}")
            question = f"Which delivery ticket number belongs to {subject}? Give only the six digits."
            answer = ids(str(numbers[i]))
            assert len(answer)==T
            tags.append((question,answer))
        data.append(("facts",seq[:N],tags))
    assert len({tuple(d[1]) for d in data})==count
    return data


def request(tok,tags):
    tokens,pos,group,targets,answers = [],[],[],[],[]
    for i,(question,answer) in enumerate(tags):
        line = "\n"+question+"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        q = tok(line,add_special_tokens=False).input_ids
        start = len(tokens)+len(q)-1
        targets.extend(range(start,start+T))
        answers += answer
        tokens += q+answer
        pos.extend(range(N,N+len(q)+T))
        group.extend([i]*(len(q)+T))
    gpu = lambda x:torch.tensor(x,device="cuda")
    p,g = gpu(pos),gpu(group)
    causal = (g[:,None]==g[None,:]).tril()
    assert torch.equal(causal.sum(1),p-N+1)
    mask = torch.zeros((1,1,len(g),N+len(g)),device="cuda",dtype=torch.bfloat16)
    mask[0,0,:,N:].masked_fill_(~causal,torch.finfo(mask.dtype).min)
    return gpu(tokens)[None],p[None],mask,gpu(targets),gpu(answers)


@torch.no_grad()
def main():
    start = time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    model,tok = load()
    data = examples(tok,8,750)
    report = {k:dict(tokens=0,spans=0) for k in ("direct","bridge")}
    for _,seq,tags in data:
        kv = prefill(model,seq)
        req = request(tok,tags)
        valid = (score(model,kv,req).argmax(-1)==req[-1]).view(Q,T)
        for j,row in enumerate(report.values()):
            row["tokens"] += int(valid[j::2].sum())
            row["spans"] += int(valid[j::2].all(1).sum())
        print(report,flush=True)
        del kv
    harness.check_hooks(model)
    meta = dict(corpus=hashlib.sha256(str(data).encode()).hexdigest(),gpu=torch.cuda.get_device_name(),
                seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated()/2**30,
                report=report,passed=sum(r["spans"] for r in report.values())>=12)
    Path("out/summary.json").write_text(json.dumps(meta,indent=2))
    print(meta,flush=True)


if __name__=="__main__":
    main()
