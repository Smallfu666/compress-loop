"""Detect within-prefix duplicates. Use separate full WikiText windows for padding new probes."""
from notes.p61.prompts import data, N
from tools.sens import wikitext_segments


def windows(ids):
    return {tuple(ids[i:i+16]) for i in range(len(ids)-15)}


def boundary(tok,seq):
    end = tok("\n[Filed]\n",add_special_tokens=False).input_ids
    return max(i for i in range(len(end),len(seq)) if seq[i-len(end):i]==end)


def overlaps(tok,records):
    result = []
    for kind,seq,entries in records:
        k = boundary(tok,seq)
        pad = windows(seq[k:])
        result.append((kind,len(pad & windows(seq[:k])),
                       sum(bool(windows(answer) & pad) for _,answer in entries)))
    return result


def clean_data(tok,skip,count,seed):
    records = data(tok,skip,count,seed)
    padding = wikitext_segments(tok,skip+3*count,N)[skip+count:]
    fresh = []
    for (kind,seq,entries),filler in zip(records,padding):
        k = boundary(tok,seq)
        left = windows(seq[:k])
        for j in range(64,N-(N-k),256):
            suffix = filler[j:j+N-k]
            if len(suffix)==N-k and not (left & windows(suffix)):
                break
        else:
            raise AssertionError("separate segment contained repeated material")
        fresh.append((kind,seq[:k]+suffix,entries))
    assert len(fresh)==2*count and all(not x and not y for _,x,y in overlaps(tok,fresh))
    return fresh
