# c36. Entropy-priced V shrinkage

## Decision before measurement

Compare each positive `KVH_VSHRINK` arm with lambda 0 at keep 0.16, K row
restoration, k16v15, KVzap, 128 half-step tail rows, previous-layer VK,
16 prediction buckets, three passes, archive tables, pack2 and side coding.
Change no other setting. An arm is a board candidate only if all three hold:

- LongBench dev + validation (39 + 39): lose at most one item net, using
  case-insensitive containment (`score`), not token F1.
- RULER (`r16 s16 t16 r8`): pooled P drops by at most 0.5 points.
- Pooled ratio across all six shards improves by at least 4%.

P is 100 times the sum of item scores divided by the matched identity sum.
Pool bytes before dividing original by archive bytes. Require complete paired
items and positive identity denominators; no decision on a partial run.
CPU byte savings target 4% and 8%, not ratio gains. Synthetic measurements
can select lambda values for screening but cannot pass the board gate.

## Method

Zero or unset means off. Positive lambda is a price in bits per squared
error unit in the normalized transform space. Protect sinks, the entire
tail, uncoded columns and the top quarter of the **kept non-tail** KVzap
scores across all layers and heads. Round the protected count up and
protect ties. This needs neither an extra score pass nor a transmitted mask.

For a nonzero rounded symbol `q` at step `s`, let `m = abs(x/s) - abs(q) + 0.5`.
Changing it to `q - sign(q)` adds exactly `2*m*s²` squared error before
inverse transform. Require `0 <= m <= 0.25` and estimated bits saved strictly
greater than `lambda * 2*m*s²`. No other symbol is considered. A pilot with
a 0.20-step cap saved 7.62% at lambda 0.25. The final sweep uses a quarter
step so a higher price can still approach 8% without accepting tiny savings.

Use the normal provisional V context IDs, including temporal refinements.
Pool live provisional V counts through the current layer within this item,
including tail observations. K has disjoint groups. Use the archive's 4096
frequency normalization, price unseen alternatives at one count, and charge
16 extra bits for escapes. This estimates the pre-change price, not the final
byte delta. Replay that layer's V contexts with the chosen symbols before K:
the changed anchors, earlier heads and previous-layer feedback must match
the decoder. Fit the actual archive tables normally on the final stream.
No decoder, asset or wire-format change. Fixed tables, parametric contexts
and reconstruction offsets (`KVH_SHRINK`) are not supported with this option.

## CPU result

**Screen lambda 7 and 2.** Lambda 7 saved 4.08% of bytes at 3.53% more
V body MSE. Lambda 2 saved 7.88% at 17.80% more MSE. Going to 1.75 bought
only another 0.21 percentage points of byte saving at 19.55% more MSE than
control. The stronger arm is a quality risk, not a board recommendation.

| Lambda | Archive bytes | Bytes saved | Ratio gain | V changed | V body MSE | Added MSE |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 3,429,051 | 0.00% | 0.00% | 0.00% | 0.128596 | 0.000000 |
| 16 | 3,357,243 | 2.09% | 2.14% | 1.39% | 0.129701 | 0.001105 |
| 8 | 3,302,459 | 3.69% | 3.83% | 2.53% | 0.132252 | 0.003657 |
| 7.5 | 3,296,123 | 3.88% | 4.03% | 2.67% | 0.132657 | 0.004061 |
| **7** | **3,289,211** | **4.08%** | **4.25%** | **2.82%** | **0.133137** | **0.004541** |
| 4 | 3,225,403 | 5.94% | 6.31% | 4.34% | 0.139206 | 0.010611 |
| **2** | **3,158,779** | **7.88%** | **8.56%** | **6.55%** | **0.151487** | **0.022891** |
| 1.75 | 3,151,739 | 8.09% | 8.80% | 6.92% | 0.153737 | 0.025141 |
| 1.5 | 3,144,955 | 8.28% | 9.03% | 7.30% | 0.156243 | 0.027647 |
| 1 | 3,134,203 | 8.60% | 9.41% | 8.06% | 0.161348 | 0.032752 |

These are paired CPU measurements (PyTorch 2.15.0), not model data. Fit
previous-layer VK and linear temporal predictors on six separate 2,048-token
synthetic windows. Evaluate one new window at each length with 12 layers,
four heads, width 64, bf16 KV, RoPE, unequal variances, Zipf tokens, repeated
blocks, a decaying lexical signal, temporal and cross-head correlation, noise
and overlapping score masks. At 4,096 / 8,192 / 16,384 tokens the savings
were 3.25 / 4.02 / 4.34% for 7 and 6.25 / 7.67 / 8.46% for 2. The smaller
windows have more forced tail relative to the available budget.

Pool complete `torch.save` archives including tables, masks, side payloads
and padding. Original KV totals 352,321,536 bytes. Pooled ratios are 102.75x
(control), 107.11x (7) and 111.54x (2). V body MSE compares decoded bf16
rows with their original bf16 rows at the selected positions. Sum squared
errors before dividing by 12,907,328 scalar values (201,677 rows). Changes
use the same denominator: 364,567 and 845,930 symbols, respectively, or
3.54% and 8.22% of the live body columns alone. Sinks, tail and dropped rows
do not dilute the error measurement. The CPU data say nothing about P.

## Paired quality run

Run `bash kvhack/tools/loop_c36.sh` from the repo root in an existing
allocation with cached model and datasets. Set `KVH_STORE`, `KVH_DATA`,
`KVH_C28_WEIGHTS` and `KVH_C29_TEMPORAL`; `SB_DATA2` defaults to `kvhack/data`
and contains `bench2/`. Each item runs through identity, lambda 0, 7 and 2
in one process. Read `board.log` and `paired.jsonl` in the printed run
directory. Flips are score increases/decreases against 0, not text changes;
fractional RULER changes count by their actual score in P. The four RULER
shards have 26, 26, 39 and 26 items. CPU fixtures accepted the exact three
thresholds together and rejected each miss separately, a short shard and a
zero identity denominator. No GPU or quality run was made in this round.

<details>
<summary>Reproduce the synthetic CPU sweep</summary>

Run the following Python from the repo root with `PYTHONPATH=kvhack` and
no other `KVH_*` settings. The asset loader supplies synthetic tensors in
memory. The scorer inputs are simulated ranks, not a trained KVzap model.

```python
import io, os, torch
os.environ.update(KVH_KEEP="0.16", KVH_NORM_K="row", KVH_STEP_K="1.6", KVH_STEP_V="1.5",
                  KVH_PRED="ctx", KVH_CTX_BUCKETS="16", KVH_CTX_PASSES="3", KVH_PACK2="1", KVH_SIDE="1")
from solutions import v10
from tools import dpcm_probe as probe, fit_pred, pack_v10

torch.set_num_threads(2)
layers, heads, width = 12, 4, 64
shape = (layers, 2, heads, width)
spread = torch.stack([torch.logspace(0, -decay, width) for decay in (1.4, 1.05)])
spread /= spread.square().mean(1, keepdim=True).sqrt()
variance = spread[:, None].square().expand(shape).contiguous()
quantized, scale = pack_v10.quantise(v10.hadamard(width).expand(*shape, width))
basis = v10.orthonormal(quantized, scale, "cpu")
scorer = dict(w=torch.zeros(layers, heads, width), b=torch.zeros(layers, heads))
selector = probe.KVzapSelection(scorer)
selector.keep = 0.16
lexicon = torch.randn(4096, heads, width, generator=torch.Generator().manual_seed(3600))

def sample(length, seed, repeat):
    rng = torch.Generator().manual_seed(seed)
    def noise(*size):
        return torch.randn(*size, generator=rng)
    tokens = torch.multinomial(1 / torch.arange(1, 4097).float(), length, True, generator=rng)
    copies = int(repeat * length / 8)
    if copies:
        tokens.view(-1, 8)[1:copies+1] = tokens[:8].clone()
    lexical = lexicon[tokens]
    pos = torch.arange(length)
    knots = noise(length // 16 + 2, heads, width)
    smooth = torch.lerp(knots[pos // 16], knots[pos // 16 + 1], (pos % 16)[:, None, None] / 16)
    shared = noise(length, 1, width)
    salience = noise(1, length)
    trig = v10.rope_cos_sin(length, width, "cpu")
    kv, scores = [], {}
    for layer in range(layers):
        signal = lexical / (1 + layer / 3)
        if layer:
            signal = signal + 0.65 * smooth + 0.4 * shared + 0.5 * noise(*lexical.shape)
        values = (signal * spread[1]) @ basis[layer, 1, 0].T
        keys = signal.roll(1, -1) if not layer else 0.6 * signal + 0.5 * smooth + 0.5 * noise(*lexical.shape)
        keys = (keys * spread[0]) @ basis[layer, 0, 0].T
        kv.append(tuple(block.transpose(0, 1)[None].bfloat16() for block in (v10.rope(keys, *trig), values)))
        scores[layer] = salience + 0.7 * noise(heads, length) + 0.2 * noise(heads, 1)
    return kv, scores

training = []
for seed in range(6):
    kv, selector.seen = sample(2048, seed, 0.125)
    training.append(probe.selected_coefficients(kv, selector, basis))
pred, _ = probe.fit_joint(training, variance, "VK", True)
pred["ctx_temporal"] = fit_pred.fit_ctx_temporal(training, variance, pred, "linear")
v10.load_assets = lambda path: dict(**scorer, unit="head", q=quantized, scale=scale, var=variance,
                                    pred=pred, mult=None, ctx_freq=None)
decoder = v10.KVCompressor(None, None)
shrink = v10._vshrink_symbols
def count_changes(symbols, *args):
    result = shrink(symbols, *args)
    changes.append(int((result != symbols).sum()))
    return result
v10._vshrink_symbols = count_changes

for length, repeat in [(4096, 0), (8192, 0.25), (16384, 0.5)]:
    kv, scores = sample(length, 3600 + length, repeat)
    mask = selector._select(torch.stack(list(scores.values())), 4, length - 4, 128)[:, :, :-128]
    truth = torch.cat([pair[1][0, :, 4:-128][keep] for pair, keep in zip(kv, mask)]).float()
    for price in (0, 16, 8, 7.5, 7, 4, 2, 1.75, 1.5, 1):
        changes = []
        os.environ["KVH_VSHRINK"] = str(price)
        encoder = v10.KVCompressor(None, None)
        encoder.seen = scores.copy()
        archive = encoder.compress(kv, None, {})
        stream = io.BytesIO()
        torch.save(archive, stream)
        decoded = decoder.decompress(archive)
        rows = [cache[1][0, head, 4:4+count] for cache, counts in zip(decoded, mask.sum(-1).tolist())
                for head, count in enumerate(counts)]
        sse = (truth - torch.cat(rows).float()).square().sum(dtype=torch.float64)
        print(length, price, stream.tell(), sum(changes), truth.numel(), sse.item(), flush=True)
```

</details>
