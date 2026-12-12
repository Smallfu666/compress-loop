"""CPU checks for P11 (p11.py). The tiny-model test needs the Qwen3 tokenizer in the local cache, nothing else."""
import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p11  # noqa: E402


def literal(q, Kp, Vp, kept, summary, Kl, Vl):
    """The same attention with the summary written out as `count` identical rows."""
    k, v, c = summary
    keys = torch.cat([Kp[kept], k[None].expand(c, -1), Kl])
    vals = torch.cat([Vp[kept], v[None].expand(c, -1), Vl])
    logits = q @ keys.T / math.sqrt(q.shape[1])
    n, m = q.shape[0], Kl.shape[0]
    local = torch.ones(n, m, dtype=torch.bool).tril()
    logits[:, -m:] = logits[:, -m:].masked_fill(~local, float("-inf"))
    lse = logits.logsumexp(-1)
    return logits.softmax(-1) @ vals, lse


def test_repeated_rows_equal_log_count():
    g = torch.Generator().manual_seed(0)
    d, P, n = 16, 50, 7
    Kp, Vp = torch.randn(P, d, generator=g, dtype=torch.float64), torch.randn(P, d, generator=g, dtype=torch.float64)
    Kl, Vl = torch.randn(n, d, generator=g, dtype=torch.float64), torch.randn(n, d, generator=g, dtype=torch.float64)
    q = torch.randn(n, d, generator=g, dtype=torch.float64) * 3
    kept = torch.rand(P, generator=g) < 0.3
    summ = (torch.randn(d, generator=g, dtype=torch.float64), torch.randn(d, generator=g, dtype=torch.float64), 9)
    o, z = p11.attend(q, Kp, Vp, kept, summ, Kl, Vl)
    o2, z2 = literal(q, Kp, Vp, kept, summ, Kl, Vl)
    assert torch.allclose(o, o2, atol=1e-12) and torch.allclose(z, z2, atol=1e-12)


def test_identical_evicted_rows_are_restored():
    g = torch.Generator().manual_seed(1)
    d, P, Hk, grp = 32, 200, 1, 2
    K = torch.randn(Hk, P, d, generator=g)
    V = torch.randn(Hk, P, d, generator=g)
    kept = torch.zeros(Hk, P, dtype=torch.bool)
    kept[:, :p11.SINK] = True
    kept[:, -p11.WINDOW:] = True
    kept[:, 10:30] = True
    K[0, ~kept[0]] = K[0, 50].clone().half().float()  # every evicted row is the same (fp16-exact) key and value
    V[0, ~kept[0]] = V[0, 50].clone().half().float()
    win = torch.arange(P - p11.WINDOW, P)
    Qf = torch.randn(Hk * grp, p11.WINDOW, d, generator=g) * 2
    s = p11.summaries(Qf, K, V, kept, d, win)[0]
    q, Kl, Vl = torch.randn(5, d, generator=g) * 2, torch.randn(5, d, generator=g), torch.randn(5, d, generator=g)
    allp = torch.ones(P, dtype=torch.bool)
    o_ref, z_ref = p11.attend(q, K[0], V[0], allp, None, Kl, Vl)
    err = {}
    for name, summ in (("A", None), ("B", (*s["mean"], s["count"])), ("C", (*s["fit"], s["count"]))):
        o, z = p11.attend(q, K[0], V[0], kept[0], summ, Kl, Vl)
        err[name] = (float((o - o_ref).pow(2).sum()), float((z - z_ref).pow(2).sum()))
    assert err["B"][0] < 1e-9 and err["B"][1] < 1e-9  # exact: the mean of identical fp16 rows is the row
    assert err["C"][0] < 1e-3 * err["A"][0] and err["C"][1] < 1e-3 * err["A"][1]  # ridge shrinks by ~1e-3 only


@pytest.fixture(scope="module")
def tiny():
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
    p11.register()
    tok = AutoTokenizer.from_pretrained(p11.MODEL, revision=p11.REV, local_files_only=True)
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=32, max_position_embeddings=4096,
                      attn_implementation="p11")
    return Qwen3ForCausalLM(cfg).eval(), tok


def test_held_lines_never_decide_and_full_is_exact(tiny):
    model, tok = tiny
    prefix, cont = p11.document(3, records=30, lookups=10)
    r = p11.evaluate(model, tok, 3, doc=(prefix, cont))
    assert all(v == [0.0, 0.0] for v in (r["sse"][s]["full"] for s in r["sse"]))
    moved = [line if p11.group(i) != "held" else "Lookup: nothing to see here, the code is 0000.\n"
             for i, line in enumerate(cont)]
    r2 = p11.evaluate(model, tok, 3, doc=(prefix, moved))
    for li in r["_masks"]:
        assert torch.equal(r["_masks"][li], r2["_masks"][li])
        for a, b in zip(r["_fitted"][li], r2["_fitted"][li]):
            for x, y in zip(a, b):
                assert x["count"] == y["count"]
                assert all(torch.equal(u, w) for u, w in zip((*x["mean"], *x["fit"]), (*y["mean"], *y["fit"])))
    assert r["sse"]["fit"] == r2["sse"]["fit"] and r["sse"]["gate"] == r2["sse"]["gate"]
    assert r["sse"]["held"] != r2["sse"]["held"]
