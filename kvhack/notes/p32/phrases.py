def retained(ids):
    """Keep the first occurrence of each 16-gram and both margins around recurrent spans."""
    src=ids.reshape(-1).tolist()
    n=len(src)
    seen=set()
    cut=[]
    begin=None
    for i in range(n-15):
        gram=tuple(src[i:i+16])
        if gram in seen:
            if begin is None:
                begin=i
        else:
            seen.add(gram)
            if begin is not None:
                cut.append((begin,i+15))
                begin=None
    if begin is not None:
        cut.append((begin,n))
    mask=bytearray([1])*n
    for a,b in cut:
        lo=max(192,a+24)
        hi=min(n-192,b-24)
        if hi-lo>=64:
            mask[lo:hi]=bytes(hi-lo)
    if mask.count(0)<n*.08:
        return None
    return [i for i,x in enumerate(mask) if x]
