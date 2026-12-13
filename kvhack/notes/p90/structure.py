def classes(tok,seq):
    counts = {}
    for x in seq:
        counts[x] = counts.get(x,0)+1
    words = {x:tok.decode([x],skip_special_tokens=False) for x in counts}
    boundary = [int(any(c in words[x] for c in "\n.!?:;。！？：；") or words[x] in ("<|im_start|>","<|im_end|>")) for x in seq]
    digit = [int(any(c.isdigit() for c in words[x])) for x in seq]+[0]
    return [boundary[i]+2*boundary[i-1]+4*digit[i]+8*int(counts[seq[i]]<=2)+16*digit[i+1]
            for i in range(1,len(seq))]
