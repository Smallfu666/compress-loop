"""Screen independent memory writers, stop losing arms, validate survivors on a new document pair."""
import io
import json
import math
from pathlib import Path
import random
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"solutions"))
import v26

REV = "c1899de289a04d12100db370d81485cdf75e47ca"
MODEL = "Qwen/Qwen3-0.6B"
WRITERS = ("recent","rewrite","soft","readout")
COLORS = ("green","pink","yellow","brown","black","blue","red","white","purple","orange","silver","gold")


def document(seed):
    rng = random.Random(seed)
    pairs = [(code,rng.choice(COLORS)) for code in rng.sample(range(10000,99999),154)]
    if seed%2:
        template = "Case {0} has a {1} label. The items were checked before storage and cleared for dispatch."
        prompt = "What color is the label for case {}? Answer only the color."
    else:
        template = "Locker number {0} | door color {1} | status inspected | access restricted to staff | open on weekdays"
        prompt = "Give only the door color of locker number {}."
    return "\n".join(template.format(k,v) for k,v in pairs), pairs, prompt


def prefill(model,tok,seed):
    text,pairs,question = document(seed)
    mark = "<<<BOUNDARY>>>"
    messages = [dict(role="user",content="Here is the log.\n"+text+"\n"+mark)]
    chat = tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    before,after = chat.split(mark)
    ids = tok(before,add_special_tokens=False,return_tensors="pt").input_ids
    cache = DynamicCache()
    model(input_ids=ids,past_key_values=cache,use_cache=True,logits_to_keep=1)
    kv = [(x.keys,x.values) for x in cache.layers]
    return ids,kv,(pairs,question,after)


def greedy(model,tok,kv,n,text):
    cache = DynamicCache()
    for i,(k,v) in enumerate(kv):
        cache.update(k.float(),v.float(),i)
    x = tok(text,add_special_tokens=False,return_tensors="pt").input_ids
    generated = []
    for _ in range(4):
        pos = torch.arange(n,n+x.shape[1])[None]
        out = model(input_ids=x,position_ids=pos,past_key_values=cache,use_cache=True,logits_to_keep=1)
        token = int(out.logits[0,-1].argmax())
        if token in (tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")):
            break
        generated.append(token)
        n += x.shape[1]
        x = torch.tensor([[token]])
    return tok.decode(generated,skip_special_tokens=True).strip().lower()


def trial(model,tok,seed,active):
    start = time.monotonic()
    ids,kv,held = prefill(model,tok,seed)
    n = ids.shape[1]
    original = sum(x.numel()*2 for pair in kv for x in pair)
    arms = {"full": [(k.bfloat16(),v.bfloat16()) for k,v in kv]}
    sizes, seconds = {}, {}
    versions = [x._version for pair in kv for x in pair]
    for writer in active:
        t = time.monotonic()
        memory = v26.write_memory(model,kv,ids,writer)
        assert all(k.shape[2] == v26.capacity(n) for k,v in memory)
        buf = io.BytesIO()
        torch.save(v26.pack(memory),buf)
        sizes[writer] = buf.tell()
        buf.seek(0)
        arms[writer] = v26.KVCompressor(None,None).decompress(torch.load(buf,weights_only=True))
        seconds[writer] = time.monotonic()-t
        assert len(arms[writer]) == len(kv)
        assert all(torch.isfinite(x).all() for pair in arms[writer] for x in pair)
        assert [x._version for pair in kv for x in pair] == versions
    del kv
    # Materialize all questions only after every memory is frozen.
    pairs, question, after = held
    questions = [(question.format(pairs[i][0])+after,pairs[i][1]) for i in (6,30,59,88,119,148)]
    scores = {}
    for name,states in arms.items():
        scores[name] = [int(answer in greedy(model,tok,states,n,q)) for q,answer in questions]
    return dict(seed=seed,n=n,capacity=v26.capacity(n),raw=original,bytes=sizes,scores=scores,
                codec_seconds=seconds,wall=time.monotonic()-start)


def decide(rows, active):
    total = sum(sum(r["scores"]["full"]) for r in rows)
    ref = sum(sum(r["scores"]["recent"]) for r in rows)
    verdict = {}
    for writer in active:
        hits = sum(sum(r["scores"][writer]) for r in rows)
        ratio = sum(r["raw"] for r in rows) / sum(r["bytes"][writer] for r in rows)
        quality = 100*hits/total if total else None
        failures = []
        if total < 4*len(rows):
            failures.append("weak full-cache reference")
        if ratio <= 120:
            failures.append("rate")
        if quality is None or quality < 95:
            failures.append("quality")
        if hits < ref:
            failures.append("below recent")
        verdict[writer] = dict(reference=total,hits=hits,ratio=ratio,performance=quality,failures=failures)
    return verdict


def run(model,tok,out):
    active = list(WRITERS)
    for phase, seeds in (("screen",(101,102)), ("confirmation",(103,104))):
        rows = []
        for seed in seeds:
            row = trial(model,tok,seed,active)
            rows.append(row)
            print(json.dumps(dict(phase=phase,**row),allow_nan=False),file=out,flush=True)
        result = decide(rows,active)
        promote = [w for w in active if w!="recent" and not result[w]["failures"]]
        print(json.dumps(dict(phase=phase,result=result,promote=promote),allow_nan=False),file=out,flush=True)
        if not promote:
            break
        active = ["recent",*promote]


if __name__=="__main__":
    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(MODEL,revision=REV,local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,local_files_only=True,
                                                dtype=torch.float32,attn_implementation="sdpa").eval()
    with open(sys.argv[1],"x") as out, torch.no_grad():
        run(model,tok,out)
