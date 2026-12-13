"""Content-addressed quotation without leaking the requested answer into the question."""
import random

import torch

from notes.p54.probe import N
from tools.sens import wikitext_segments

FIT, HOLD, START = 14, 6, 370
Q, T = 4, 48


def samples(tok, start=START, count=FIT+HOLD, seed=58):
    rng = random.Random(seed)
    seqs = wikitext_segments(tok, start+count, N)[start:]
    def ids(s):
        return tok(s, add_special_tokens=False).input_ids
    header = ids("<|im_start|>user\nBelow is an archive. Each entry has a unique label and a body.\n")
    result = []
    for i, seq in enumerate(seqs):
        for kind in ("text","symbols"):
            doc = header.copy()
            entries = []
            for j in range(24):
                tag = f"{i*100+j+10000:05d}-{rng.randint(100,999)}"
                doc += ids(f"\n[Entry {tag}]\n")
                p = 32+j*235
                if kind == "symbols":
                    body = []
                    while len(body)<222:
                        name = "".join(rng.choice("abcdefgkmnpqxyz") for _ in range(6))
                        body += ids(f"{name} records {rng.getrandbits(104):026x} for group {rng.randrange(1000)}.\n")
                    body = body[:222]
                else:
                    body = seq[p:p+222]
                assert len(body)==222
                entries.append((tag,body[:T]))
                doc.extend(body)
            assert len(doc)<=N
            doc.extend(seq[-(N-len(doc)):] if len(doc)<N else [])
            selected = [entries[6*j+rng.randrange(6)] for j in range(Q)]
            assert len(doc)==N and len({e[0] for e in entries})==24
            result.append((i,kind,doc,selected))
    return result


def requests(tok, entries):
    tokens, positions, group, target, truth = [], [], [], [], []
    for j,(tag, body) in enumerate(entries):
        q = f"\nCopy the body of entry {tag} exactly, starting with its first word. Omit the label. Output only the body."
        suffix = q + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        prompt = tok(suffix, add_special_tokens=False).input_ids
        start = len(tokens)+len(prompt)-1
        target.extend(range(start,start+T))
        truth.extend(body)
        tokens.extend(prompt+body)
        positions.extend(range(N,N+len(prompt)+T))
        group.extend([j]*(len(prompt)+T))
    gpu = lambda v: torch.tensor(v,device="cuda")
    g = gpu(group)
    allowed = (g[:,None]==g[None,:]).tril()
    pos = gpu(positions)
    assert torch.equal(allowed.sum(1),pos-N+1)
    mask = torch.zeros((1,1,len(g),N+len(g)),device="cuda",dtype=torch.bfloat16)
    mask[0,0,:,N:].masked_fill_(~allowed,torch.finfo(mask.dtype).min)
    return gpu(tokens)[None],pos[None],mask,gpu(target),gpu(truth)
