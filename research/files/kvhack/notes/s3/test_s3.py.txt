"""CPU checks for S3."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s3  # noqa: E402


def test_novelty_scores_repeated_frames_low():
    ids = torch.tensor([5, 6, 7, 9, 5, 6, 7, 8])
    s = s3.novelty(ids)
    assert s[1] > s[5] and s[2] > s[6] and s[7] > s[6]


def test_top_forces_sinks_and_window_and_counts():
    P = 200
    m = s3.top(torch.arange(P).float() * -1, 0.5, P)
    assert m.sum() == 100 and m[:4].all() and m[-64:].all()


def test_masking_all_ones_equals_unmasked_and_masking_changes_output():
    from transformers import AutoTokenizer, DynamicCache, Qwen3Config, Qwen3ForCausalLM
    tok = AutoTokenizer.from_pretrained(s3.p11.MODEL, revision=s3.p11.REV, local_files_only=True)
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=32, max_position_embeddings=4096)
    gm = Qwen3ForCausalLM(cfg).eval()
    gm.config._attn_implementation = "sdpa"
    prefix, qs = s3.registry(1, records=6, questions=2)
    ids = tok(prefix, return_tensors="pt", add_special_tokens=False).input_ids
    P = ids.shape[1]
    cache = DynamicCache()
    with torch.no_grad():
        gm(input_ids=ids, past_key_values=cache, use_cache=True)
    full = s3.answer(gm, tok, cache, torch.ones(P, dtype=torch.bool), qs[0][0])
    assert cache.get_seq_length() == P
    q = tok(qs[0][0], return_tensors="pt", add_special_tokens=False).input_ids
    ref = DynamicCache()
    with torch.no_grad():
        gm(input_ids=ids, past_key_values=ref, use_cache=True)
        out = gm(input_ids=q, past_key_values=ref, use_cache=True)
        new = []
        for _ in range(10):
            nxt = out.logits[0, -1].argmax().view(1, 1)
            new.append(int(nxt))
            out = gm(input_ids=nxt, past_key_values=ref, use_cache=True)
    assert full == tok.decode(new)
    sparse = torch.zeros(P, dtype=torch.bool)
    sparse[:4] = True
    with torch.no_grad():
        logits_full = gm(input_ids=q, past_key_values=cache, attention_mask=torch.ones(1, P + q.shape[1], dtype=torch.long)).logits
        cache.crop(-q.shape[1])
        m = torch.cat([sparse.long(), torch.ones(q.shape[1], dtype=torch.long)])[None]
        logits_sparse = gm(input_ids=q, past_key_values=cache, attention_mask=m).logits
    assert not torch.allclose(logits_full, logits_sparse)
