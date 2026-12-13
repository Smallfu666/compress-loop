import hashlib
from pathlib import Path

from notes.p82.fit import build as parent
from notes.p82.replay import NEW


def build():
    code = parent()
    assert hashlib.sha256(code).hexdigest()==NEW
    patches = (
        (b"def quantized(self, codes, n):",b"def quantized(self, codes, n, scale):"),
        (b"def quantized(self,codes,n):",b"def quantized(self,codes,n,scale):"),
        (b"super().quantized(codes,n)",b"super().quantized(codes,n,scale)"),
        (b"        self.blocks = []",b"        self.blocks = []\n        self.tok = tokenizer"),
        (b"        sample = rough[",b"        rough.div_(scale)\n        sample = rough["),
        (b"593 - 171000/n",b"591 - 171000/n"),
        (b"        q = []\n        for k, v, cross",b"        hi = (hi*scale).half().float()\n        q = []\n        for k, v, cross"),
        (b"to(torch.int32), hi\n",b"to(torch.int32), hi.half().cpu()\n"),
        (b"        q, step = self.quantized(self.analyze(kv), n)",
         b"        factors = relative(self.tok,info['input_ids'].flatten().tolist())\n"
         b"        scale = torch.tensor(factors,device=kv[0][0].device,dtype=torch.float32)[:,None]\n"
         b"        q, step = self.quantized(self.analyze(kv), n, scale)"),
        (b"self.symbols(archive).T.float() * step",b"self.symbols(archive).T.float() * step.cuda().float()"),
        (b"payload = [header[2],*side]",b"payload = [header[1],header[2],*side]"),
    )
    for x,y in patches:
        assert code.count(x)==1,x
        code = code.replace(x,y)
    return code+b"\n\n"+Path("notes/p90/structure.py").read_bytes()
