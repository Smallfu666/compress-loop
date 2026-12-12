"""CPU checks for S4."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s4  # noqa: E402


def tiny_gen():
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
    s4.register()
    tok = AutoTokenizer.from_pretrained(s4.p11.MODEL, revision=s4.p11.REV, local_files_only=True)
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=32, max_position_embeddings=4096)
    cfg._attn_implementation = "s4"
    return Qwen3ForCausalLM(cfg).eval(), tok


def test_full_mask_matches_sdpa_and_short_mask_changes_logits():
    gm, tok = tiny_gen()
    _, qs, P, cache = s4.prefill(gm, tok, 1)
    q = tok(qs[0][0], return_tensors="pt", add_special_tokens=False).input_ids
    a = tok(" " + qs[0][1], return_tensors="pt", add_special_tokens=False).input_ids
    full = s4.logprob(gm, cache, {}, q, a)
    ones = {li: torch.ones(2, P, dtype=torch.bool) for li in range(3)}
    assert abs(full - s4.logprob(gm, cache, ones, q, a)) < 1e-4
    assert abs(full - s4.logprob(gm, cache, s4.layer_split(3, 2, P, set()), q, a)) > 1e-4
    assert cache.get_seq_length() == P
    gm.config._attn_implementation = "sdpa"
    _, _, _, ref = s4.prefill(gm, tok, 1)
    assert abs(full - s4.logprob(gm, ref, {}, q, a)) < 1e-3


def test_rows_and_split():
    m = s4.layer_split(4, 2, 300, {1})
    assert m[1] is None and int(m[0].sum()) == 2 * 68
    assert s4.rows(m, 4, 2, 300) == 2 * 300 + 3 * 2 * 68
