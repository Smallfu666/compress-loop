"""Disambiguate repeated subjects by order alone, then copy the correct document verbatim."""
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p51.fit import prefill
from notes.p54.probe import N,score,harness
from notes.p61.prompts import load,T,Q

TOPICS = ("wildflowers","harbor cranes","school outings","glassworks","trail closures","owls","coral reefs","rainfall")
PLACES = ("North Shore","South Bank","Oak Forest","Mount Alba","White River","Crown Hill","South Wharf","West Pier")
NOUNS = ("painted shutters","field notes","tent poles","wooden steps","signed maps","public records","measuring rods","wool coats")
PEOPLE = ("Mai","Esteban","Zora","Karina","Ioan","Nuri","Clara","Julien","Iris","Maeve","Soren","Dara")
VERBS = ("checked","borrowed","restored","unpacked","sketched","counted","labelled","inspected")
DAYS = ("Sunday","Monday","Tuesday","Wednesday","Thursday","Friday","Saturday")


def records(tok,count,seed):
    rng = random.Random(seed)
    def ids(s):
        return tok(s,add_special_tokens=False).input_ids
    def entry(kind,topic):
        pick = rng.choice
        words = [f'**{pick(PLACES)} — {topic.title()}**\n\n']
        for i in range(13):
            if kind=="text":
                sentence = f'On {pick(DAYS)}, {pick(PEOPLE)} {pick(VERBS)} the {pick(NOUNS)} near {pick(PLACES)}.'
                words.append(sentence+rng.choice((" "," ","\n","\n\n")))
            else:
                words.append(f'- {pick(PEOPLE)}: {rng.getrandbits(72):018x} / {rng.randrange(1111,9999)}\n')
        tokens = ids("".join(words))
        assert len(tokens)>T
        return tokens[:212]
    result = []
    prefix = ids("<|im_start|>user\nThis collection contains several field reports on each topic. Read them in order.\n")
    for i in range(count):
        for kind in ("text","symbols"):
            order = list(TOPICS)*3
            rng.shuffle(order)
            saved = {t:[] for t in TOPICS}
            doc = prefix.copy()
            for topic in order:
                doc += ids(f'\n### Report on {topic}\n')
                seq = entry(kind,topic)
                saved[topic].append(seq[:T])
                doc += seq+ids("\n[End of report]\n")
            assert len(doc)<N
            while len(doc)<N:
                doc += entry(kind,"appendix")
            doc = doc[:N]
            queries = []
            for j,topic in enumerate(rng.sample(TOPICS,Q)):
                num = (i+j)%3
                ans = saved[topic][num]
                assert sum(doc[p:p+T]==ans for p in range(len(doc)-T+1))==1
                queries.append((topic,num,ans))
            result.append((kind,doc,queries))
    assert len({tuple(x[1]) for x in result})==len(result)==2*count
    return result


def request(tok,queries):
    tokens,positions,labels,target,answer = [],[],[],[],[]
    for j,(topic,num,ans) in enumerate(queries):
        which = ("first","second","third")[num]
        s = (f"\nReproduce the {which} report on {topic} exactly as it appeared in the collection. "
             "Begin with its bold title. Preserve spaces and line breaks. Omit the heading and end marker. "
             "Do not add any explanation.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        q = tok(s,add_special_tokens=False).input_ids
        start = len(tokens)+len(q)-1
        tokens.extend(q+ans)
        target.extend(range(start,start+T))
        positions.extend(range(N,N+len(q)+T))
        labels.extend([j]*(len(q)+T))
        answer.extend(ans)
    gpu = lambda x:torch.tensor(x,device="cuda")
    g,pos = gpu(labels),gpu(positions)
    causal = (g[:,None]==g[None,:]).tril()
    assert torch.equal(causal.sum(1),pos-N+1)
    mask = torch.zeros((1,1,len(g),N+len(g)),device="cuda",dtype=torch.bfloat16)
    mask[0,0,:,N:].masked_fill_(~causal,torch.finfo(mask.dtype).min)
    return gpu(tokens)[None],pos[None],mask,gpu(target),gpu(answer)


@torch.no_grad()
def main():
    start = time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    model,tok = load()
    data = records(tok,6,720)
    corpus = hashlib.sha256(str(data).encode()).hexdigest()
    report = {}
    for kind,seq,tags in data:
        kv = prefill(model,seq)
        req = request(tok,tags)
        lp = score(model,kv,req)
        valid = (lp.argmax(-1)==req[-1]).view(Q,T)
        s = report.setdefault(kind,dict(spans=0,openings=0,tokens=0))
        s["spans"] += int(valid.all(1).sum())
        s["openings"] += int(valid[:,:8].all(1).sum())
        s["tokens"] += int(valid.sum())
        print(kind,s,flush=True)
        del kv,lp
    harness.check_hooks(model)
    result = dict(corpus=corpus,report=report,seconds=time.monotonic()-start,gpu=torch.cuda.get_device_name(),
                  peak=torch.cuda.max_memory_allocated()/2**30,passed=all(x["spans"]>=3 for x in report.values()))
    out = Path("out")
    out.mkdir(exist_ok=True)
    (out/"summary.json").write_text(json.dumps(result,indent=2))
    print(result,flush=True)


if __name__=="__main__":
    main()
