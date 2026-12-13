"""Probe a later transition without requiring an initial space or guessing a continuation length."""
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p51.fit import prefill
from notes.p54.probe import REV, harness, score, N
from tools.sens import wikitext_segments

Q, T = 2,128


def data(tok,skip,count,seed):
    def ids(text):
        return tok(text,add_special_tokens=False).input_ids
    rng = random.Random(seed)
    parts = wikitext_segments(tok,skip+count,N)[skip:]
    prefix = ids("<|im_start|>user\nThe following exchange contains numbered notes and their complete contents.\n")
    records = []
    for i,seq in enumerate(parts):
        for kind in ("text","symbols"):
            doc = prefix.copy()
            entries = []
            for j in range(20):
                label = f"{rng.getrandbits(28):07x}"
                doc += ids(f"\nEditor: Please archive note {label}.\nArchivist: ")
                if kind=="text":
                    p = 40+282*j
                    text = tok.decode(seq[p:p+278]).lstrip()
                    text = text.partition(" ")[2].strip() or text
                    body = ids(text)
                else:
                    body = []
                    while len(body)<230:
                        item = "".join(rng.choice("abcdefghijklmnop") for _ in range(8))
                        token = f"{rng.getrandbits(84):021x}"
                        body.extend(ids(f"{item} | {token} | {rng.randrange(1000,10000)}\n"))
                title = " ".join(rng.choice(("Cedar","Sky","Orchard","Hill","East","Stone")) for _ in range(3))
                content = ids(f"**{title}**\n\n")+body[:230]
                assert T<len(content)<260
                doc += content + ids("\n[Filed]\n")
                entries.append((label,content[:T]))
            assert len(doc)<N and len(set(t[0] for t in entries))==20
            doc += seq[-(N-len(doc)):]
            chosen = [entries[rng.randrange(10)],entries[10+rng.randrange(10)]]
            assert len(doc)==N
            records.append((kind,doc,chosen))
    assert len({tuple(x[1]) for x in records})==2*count
    return records


def request(tok,entries):
    tokens, positions, group, targets, answer = [],[],[],[],[]
    for j,(tag,body) in enumerate(entries):
        prompt = (f"\nReproduce the contents of note {tag} verbatim, starting with the bold title. "
                  "Preserve punctuation, spaces and line breaks. Omit the role name and the filing marker. "
                  "Output the contents only.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        q = tok(prompt,add_special_tokens=False).input_ids
        start = len(tokens)+len(q)-1
        targets.extend(range(start,start+T))
        tokens += q+body
        positions.extend(range(N,N+len(q)+T))
        group.extend([j]*(len(q)+T))
        answer += body
    gpu = lambda v: torch.tensor(v,device="cuda")
    pos,g = gpu(positions),gpu(group)
    causal = (g[:,None]==g[None,:]).tril()
    assert torch.equal(causal.sum(1),pos-N+1)
    mask = torch.zeros((1,1,len(g),N+len(g)),device="cuda",dtype=torch.bfloat16)
    mask[0,0,:,N:].masked_fill_(~causal,torch.finfo(mask.dtype).min)
    return gpu(tokens)[None],pos[None],mask,gpu(targets),gpu(answer)


def load():
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL,revision=REV,local_files_only=True)
    model = harness.AutoModelForCausalLM.from_pretrained(harness.MODEL,revision=REV,local_files_only=True,
        dtype=torch.bfloat16,attn_implementation="sdpa",device_map="cuda").eval()
    model.requires_grad_(False)
    return model,tok


@torch.no_grad()
def main():
    start = time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    model,tok = load()
    samples = data(tok,510,5,610)
    report = {}
    for kind,seq,tags in samples:
        req = request(tok,tags)
        kv = prefill(model,seq)
        lp = score(model,kv,req)
        match = (lp.argmax(-1)==req[-1]).reshape(Q,T)
        item = report.setdefault(kind,dict(tokens=0,opening=0,complete=0,second_half=0))
        item["tokens"] += int(match.sum())
        item["opening"] += int(match[:,:8].all(1).sum())
        item["second_half"] += int(match[:,64:].all(1).sum())
        item["complete"] += int(match.all(1).sum())
        del kv,lp
        print(kind,item,flush=True)
    harness.check_hooks(model)
    result = dict(corpus=hashlib.sha256(str(samples).encode()).hexdigest(),report=report,
                  gpu=torch.cuda.get_device_name(),seconds=time.monotonic()-start,
                  peak=torch.cuda.max_memory_allocated()/2**30)
    Path("out/summary.json").write_text(json.dumps(result,indent=2))
    print(result,flush=True)


if __name__=="__main__":
    main()
