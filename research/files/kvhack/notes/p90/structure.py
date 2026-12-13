def classes(tok,seq):
    counts = {}
    for x in seq:
        counts[x] = counts.get(x,0)+1
    words = {x:tok.decode([x],skip_special_tokens=False) for x in counts}
    boundary = [int(any(c in words[x] for c in "\n.!?:;。！？：；") or words[x] in ("<|im_start|>","<|im_end|>")) for x in seq]
    digit = [int(any(c.isdigit() for c in words[x])) for x in seq]+[0]
    return [boundary[i]+2*boundary[i-1]+4*digit[i]+8*int(counts[seq[i]]<=2)+16*digit[i+1]
            for i in range(1,len(seq))]


# Estimated once from synthetic training data at N4, before the held-out run.
def relative(tok,seq):
    weights = (.666651,2.011231,3.097104,3.099685,.310460,1,1,1,
               2.281325,14.873714,6.248774,1,1,1,1,1,
               .161547,1,.830096,1,.830834,1,1,1,.437678,1,.649634,1,1,1,1,1)
    steps = [max(.80,min(1 if i&20 else 1.08,w**(-.16))) for i,w in enumerate(weights)]
    return [steps[i] for i in classes(tok,seq)]
