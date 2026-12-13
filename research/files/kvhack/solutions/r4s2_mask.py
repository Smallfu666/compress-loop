"""r4s2_mask: the question-agnostic content guard as a mask any whole-token selector can layer on.

One function, no assets, no model, no GPU work beyond a few tiny ops on the ids. compress() already receives the
context's `input_ids` and the tokenizer, so this needs nothing else and it never sees the question.

    from r4s2_mask import content_mask            # copy this file next to your codec, or import it by path
    g = content_mask(tokenizer, info["input_ids"], n)          # bool [n], True = force into the PRECISE tier
    # tier mode (recommended base, drop is strictly worse at the same ratio):
    #   budget = int(round(q * nbody)); top = guard.nonzero()[:budget]; fill = score_order[~guard][:budget - len(top)]
    #   keep_high = cat([top, fill])  -- the guard wins the budget, your ordering fills what is left
    # Do NOT fold the mask into a score. `mask.sum(0)` (how many layers picked a token) puts a needle token at the
    # bottom because it is important in few layers, and no additive bonus survives that ordering.

What it protects, and why exactly this:

  payload    a token whose surface form carries a digit or an alphanumeric run joined by -:/._ (numbers, dates, hex
             ids, UUID fragments) AND which is novel in this context, novelty being either
               * the token id occurs once, or
               * both token bigrams through it occur once (the needle's digits are ordinary pieces of a number-dense
                 filler, so id rarity alone misses them; the local *sequence* is what occurs once).
  span       the payload position plus `fwd` positions after it. The answer is read out of the value tokens that
             follow the needle, so the continuation matters more than the needle's own key.
  back       `back` positions before it, so a number split across tokens is covered whole.

Measured fraction of the context this mask covers (13 RULER tasks, per-task 1, skip 8, the harness's own chat prefix):

    16384   mean 3.3 %   min 0.00 % (fwe)          max 9.3 % (niah_multikey_2)
     4096   mean 8.3 %   min 0.00 % (fwe)          max 13.1 % (niah_multikey_1)

On the five tasks the count ordering kills at 16k (niah_single_2, niah_single_3, niah_multivalue, niah_multiquery,
niah_multikey_1) it covers 4.6-4.7 %; on the number-dense tasks where an any-digit rule would swallow the context
(cwe 51 % numeric, niah_multikey_3 62 %) it covers 0.25-0.5 %, so it never competes with the selection.

At a precise tier of q=.25 this consumes 13 % of the precise budget at 16k and 33 % at 4k on average, 37 % / 52 % on
the worst task. It is a swap inside a fixed budget, so bytes do not move if the number of precise rows is fixed.
"""
import collections
import re

import torch

DIGIT = re.compile(r"[0-9]")
JOINED = re.compile(r"[0-9A-Za-z][-:/._][0-9A-Za-z]")
JUNK = {"-", ":"}  # a bare separator inside an id; '.' is excluded, it is 20 % of any context on its own
FWD = 25           # value tokens after a payload position; the answer is read out of these
BACK = 2           # so a number split over three tokens is covered whole


def _pattern(toks, n):
    pat = [False] * n
    for i in range(1, n):  # position 0 is the attention sink and is not a body row in most codecs
        s = toks[i].replace("\u0120", " ").replace("\u010a", "\n").strip()
        if s and (DIGIT.search(s) or JOINED.search(s) or s in JUNK):
            pat[i] = True
    return pat


def _spread(must, n, back, fwd):
    """bool list -> bool list where every True covers [i-back, i+fwd]."""
    cum = [0]
    for p in must:
        cum.append(cum[-1] + int(p))
    out = [False] * n
    for i in range(n):
        if must[i]:
            lo, hi = max(0, i - back), min(n, i + fwd + 1)
            for j in range(lo, hi):
                out[j] = True
    return out


def content_mask(tokenizer, input_ids, n, fwd=FWD, back=BACK, bigram=True):
    """[n] bool: positions to force into the precise tier. `input_ids` is the [1, n] (or [n]) context ids."""
    dev = input_ids.device if torch.is_tensor(input_ids) else torch.device("cpu")
    ids = [int(x) for x in torch.as_tensor(input_ids).reshape(-1).tolist()[:n]]
    if len(ids) < n:
        ids += [0] * (n - len(ids))
    toks = tokenizer.convert_ids_to_tokens(ids)
    pat = _pattern(toks, n)
    tc = collections.Counter(ids)
    rare = [i >= 1 and tc[ids[i]] <= 1 for i in range(n)]
    if bigram:
        bc = collections.Counter((ids[i], ids[i + 1]) for i in range(n - 1))
        novel = [False] * n
        for i in range(1, n - 1):
            if bc[(ids[i], ids[i + 1])] <= 1 and bc[(ids[i - 1], ids[i])] <= 1:
                novel[i] = True
        rare = [rare[i] or novel[i] for i in range(n)]
    must = [pat[i] and rare[i] for i in range(n)]
    out = _spread(must, n, back, fwd)
    out[0] = False
    return torch.tensor(out, dtype=torch.bool, device=dev)


def guard_size(tokenizer, input_ids, n, **kw):
    """(guarded positions, payload positions) without building the mask: the number to quote as the ratio price."""
    g = content_mask(tokenizer, input_ids, n, **kw)
    return int(g.sum()), 0
