"""Attach P30 value repair to the exact P33 mask once per item. No decoder changes."""
from pathlib import Path
import hashlib
import shutil
import sys

WRAPPER = """
class KVCompressor(_Evict):
    query_window = 64

    def _scores(self, kv):
        if self._cached is not None:
            return self._cached
        return super()._scores(kv)

    @torch.no_grad()
    def compress(self,kv,queries,info):
        self._cached=None
        try:
            self._cached=super()._scores(kv)
            n=kv[0][0].shape[-2]
            if n>SINK+TAIL and len(queries)==len(kv) and queries[0].shape[-2]>=32:
                mask=F.pad(self._select(self._cached,SINK,n-SINK,TAIL),(SINK,0),value=True)
                kv=[(k,_p30_repair(k[0],v[0],q[0],m,SINK,TAIL)[None]) for (k,v),q,m in zip(kv,queries,mask)]
            return super().compress(kv,queries,info)
        finally:
            self._cached=None
            self.seen.clear()
            self._p33_q.clear()
            self._p33_t=self._p33_n=None
"""

def build(src,dst):
    data=(src/"compress.py").read_text()
    assert data.count("class KVCompressor(_Codec):")==1
    data=data.replace("class KVCompressor(_Codec):","class _Evict(_Codec):")
    repair=(Path(__file__).resolve().parents[1]/"p30/encoder.py.in").read_text()
    repair=repair[repair.index("_P30_FIT ="):repair.index("class KVCompressor")]
    code=data+"\n"+repair+"\n"+WRAPPER
    compile(code,"compress.py","exec")
    dst.mkdir()
    (dst/"compress.py").write_text(code)
    shutil.copyfile(src/"assets.pt",dst/"assets.pt")
    print("hybrid",hashlib.sha256((dst/"compress.py").read_bytes()).hexdigest())

if __name__=="__main__":
    build(*map(Path,sys.argv[1:]))
