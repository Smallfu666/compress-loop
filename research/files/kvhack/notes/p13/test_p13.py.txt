"""CPU checks for P13: proxies depend on the prefix length only, and lookups never reach the compressor."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "p11"))
import p13  # noqa: E402
from test_p11 import tiny  # noqa: E402,F401 (fixture)


def test_starts_are_positional():
    s = p13.proxy_starts(1000)
    assert len(s) == 8 and s[0] == 4 and s[-1] == 1000 - 16 and s == sorted(set(s))


def test_lookups_never_reach_the_compressor(tiny):
    model, tok = tiny
    prefix, cont = p13.p11.document(5, records=30, lookups=6)
    r = p13.evaluate(model, tok, 5, doc=(prefix, cont))
    other = ["Lookup: nothing to see here, the code is 0000.\n"] * len(cont)
    r2 = p13.evaluate(model, tok, 5, doc=(prefix, other))
    assert r["proxy_starts"] == r2["proxy_starts"] and r["sse"]["full"] == [0.0, 0.0]
    for li in r["_fitted"]:
        (m, s), (m2, s2) = r["_fitted"][li], r2["_fitted"][li]
        assert torch.equal(m, m2)
        for x, y in zip(s, s2):
            assert x["count"] == y["count"] and all(torch.equal(u, w) for u, w in zip(x["fit"], y["fit"]))
    assert r["sse"]["A"] != r2["sse"]["A"]
