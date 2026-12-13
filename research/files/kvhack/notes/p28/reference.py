"""Synthetic generators and scoring functions from P11, P14 and P16 at 6dd161b."""
import math
import random

import torch


NAMES = ["Alder", "Brook", "Cedar", "Dune", "Ember", "Fjord", "Grove", "Heath", "Isle", "Juniper", "Kestrel", "Larch",
         "Moss", "Nettle", "Onyx", "Pine", "Quill", "Rowan", "Sorrel", "Thorn", "Umber", "Vale", "Willow", "Yarrow"]
CITIES = ["Oslo", "Lima", "Quito", "Perth", "Kyiv", "Riga", "Dakar", "Hanoi", "Turin", "Accra", "Bern", "Cusco"]
FILLER = ["The weather report mentioned light rain in the afternoon.", "Nothing else happened that week.",
          "A committee reviewed the schedule and approved it without changes.",
          "The archive was moved to the second floor of the building.", "Several visitors asked about parking.",
          "The printer on the east wing ran out of paper again.", "Lunch was served at noon as usual."]


def document(seed, records=60, lookups=60):
    """Synthetic records separated by filler, then lookup lines that repeat facts from the records."""
    rng = random.Random(seed)
    facts = []
    lines = []
    for i in range(records):
        name, city, code = rng.choice(NAMES) + str(rng.randint(10, 99)), rng.choice(CITIES), rng.randint(1000, 9999)
        facts.append((name, city, code))
        lines.append(f"Record {i}: {name} lives in {city}; access code {code}.")
        lines += rng.sample(FILLER, 2)
    prefix = " ".join(lines) + "\n"
    cont = [f"Lookup: the access code of {facts[j][0]} is {facts[j][2]} and the city is {facts[j][1]}.\n"
            for j in rng.sample(range(records), lookups)]
    return prefix, cont


def inventory(seed):
    rng = random.Random(seed)
    entries, prompts = [], []
    for i in range(112):
        item = rng.choice(["cables", "folders", "brushes", "lamps", "clocks", "aprons"])
        count = rng.randrange(110, 995)
        loc = rng.choice("BCGHPRST") + str(rng.randrange(100, 999))
        entries.append(f"Batch {i} | {item} | bin {loc} | stock {count} units. "
                       "Recount completed by the morning shift. The next check is due at month end.")
        prompts.append(f"Which bin contains batch {i}? Bin {loc} holds {count} units.\n")
    return "\n".join(entries)+"\n", rng.sample(prompts, 30)


def logp(model, cache, length, line):
    """Use original rotary positions. Each call restores the prefix even with a shorter physical cache."""
    x = torch.tensor([line[:-1]])
    pos = torch.arange(length, length + x.shape[1])[None]
    before = cache.get_seq_length()
    logits = model(input_ids=x, position_ids=pos, past_key_values=cache, use_cache=True).logits[0]
    cache.crop(-x.shape[1])
    assert cache.get_seq_length() == before
    return logits.float().log_softmax(-1)


def compare(reference, predicted, line):
    assert len(predicted) == len(reference) == len(line) - 1
    a, b = reference.double(), predicted.double()
    return dict(tokens=len(a), kl=float((a.exp() * (a-b)).sum()),
                agree=int((a.argmax(-1) == b.argmax(-1)).sum()),
                nll=float(-b[torch.arange(len(b)), torch.tensor(line[1:])].sum()))


def pool(records):
    count = sum(r["tokens"] for r in records)
    return dict(tokens=count, **{k: math.fsum(r[k] for r in records) / count for k in ("kl", "agree", "nll")})
