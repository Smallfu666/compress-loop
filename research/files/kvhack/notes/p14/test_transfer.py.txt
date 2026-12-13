import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

import transfer as t


def test_explicit_repeat_geometry():
    kept = torch.arange(24).reshape(3, 4, 2).float()
    summary = kept[:, 1].half()
    decoded = t.expand(kept, summary, 9)
    assert torch.equal(decoded[:, :4], kept)
    assert torch.equal(decoded[:, 4:], summary[:, None].float().repeat(1, 5, 1))
    with pytest.raises(ValueError):
        t.expand(kept, summary, 3)


def test_correct_kl_direction_and_token_alignment():
    a = torch.tensor([[.75, .25], [.5, .5]]).log()
    b = torch.tensor([[.5, .5], [.5, .5]]).log()
    r = t.compare(a, b, [1, 1, 0])
    assert r["kl"] == pytest.approx(.75*t.math.log(1.5)+.25*t.math.log(.5))
    assert r["nll"] == pytest.approx(2*t.math.log(2))
    assert t.compare(a, a, [1, 1, 0])["nll"] == pytest.approx(-t.math.log(.125))


@torch.no_grad()
def test_cache_replay_matches_direct_and_lines_are_isolated():
    torch.manual_seed(9)
    t.p11.register()
    cfg = Qwen3Config(vocab_size=83, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=32, max_position_embeddings=1024,
                      attn_implementation="p11")
    model = Qwen3ForCausalLM(cfg).eval()
    length = 160
    tokens = torch.randint(0, 83, (1, length))
    pre, proxies = t.replay(model, tokens, [tokens[0, s:s+16].tolist() for s in t.proxy_starts(length)])
    plan = t.summarize(pre, proxies, length)
    line = [5, 7, 8, 13, 12]
    direct = model(input_ids=torch.cat((tokens, torch.tensor([line[:-1]])), 1)).logits[0, length:].log_softmax(-1)
    for arm in ("full", *t.ARMS):
        cache = t.cache_for(pre, plan, arm)
        expected = dict(drop=68, extra15=83).get(arm, length)
        assert cache.get_seq_length() == expected
        first = t.logp(model, cache, length, line)
        t.logp(model, cache, length, [8, 14, 10, 9])
        torch.testing.assert_close(t.logp(model, cache, length, line), first)
        assert torch.isfinite(first).all()
        if arm == "full":
            torch.testing.assert_close(first, direct, atol=2e-5, rtol=1e-5)
