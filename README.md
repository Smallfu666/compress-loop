# Qwen3-8B KV cache compression

How much of a long context can we compress **before we know the question**? Our team kept every token position and compressed the keys and values across layers. The official entry reached **120.27×** while retaining **97.52%** of the uncompressed model's score.

[Results](RESULTS.md) · [Official codec](kvhack/notes/final-method.md) · [Research codec](kvhack/notes/lag_pq/README.md) · [GPU setup](kvhack/README.md) · [Team archive](kvhack/notes/team-archive/README.md)

## Results at a glance

| Codec | Evaluation | Packet ratio | Performance (P) |
|---|---|---:|---:|
| [C7](kvhack/notes/final-method.md) | Official entry #1434 | **120.27×** | **97.52** |
| [p82tree](kvhack/notes/latent_residual/README.md) | 39 public RULER pairs | **307.31×** | **99.44** |
| [aligned_pair](kvhack/notes/lag_pq/README.md#aligned-differences-along-repeated-spans) | Same 39 public pairs | **667.77×** | 93.61 |
| [Cross-layer value corrections](RESULTS.md#final-confirmation) | Same 39 public pairs | **632.01×** | 93.89 |

**Research closed on 31 December 2026.** The contest required P ≥ 95. None of the post-contest runs exceeded both 600× and P95 on all 39 pairs. The last full run lost 2 of its 2.2 points at 8K. These public examples had been used before, and the research codecs were never submitted.

## How it works

A 16,384-token context occupies **2.25 GiB** of BF16 cache. [C7](kvhack/solutions/v17_pca_allpos.py) projects each token's keys and values into smaller vectors, rounds the coefficients and entropy-codes them. The research codecs add a second source of savings by encoding differences between repeated tokens.

![Research codec. The encoder predicts keys and values from the prefix, packs quantized differences and corrections, and sends one packet. A separate decoder restores the full-length cache before the model receives the question.](kvhack/notes/figures/architecture.svg)

- **Repeated tokens.** [p82tree](kvhack/notes/latent_residual/conditional.py) groups occurrences by token ID and sorts them by preceding context. Each pair contributes a shared component and a difference. The decoder reverses the transform to restore the original order.
- **Repeated spans.** [aligned_pair](kvhack/notes/lag_pq/pairing.py) also pairs differences from adjacent positions in matching spans. It predicts values from reconstructed keys so both sides use the same information.
- **Sparse corrections.** [The last full experiment](kvhack/notes/lag_pq/depth_path.py) exchanged value corrections across layers at a fixed byte budget. It reduced reconstruction errors but tied its parent on every answer score.

The [evaluation harness](kvhack/harness.py) scores each answer against the same example with a full cache. P is the ratio of total scores, multiplied by 100. The packet ratio divides total raw KV bytes by total serialized bytes. The decoder expands the cache back to full length, so the packet ratio alone says little about GPU memory or inference speed.

## Explore the project

- [Read the results](RESULTS.md) for per-length scores, fixed asset costs, independent replay and the limits of the public comparison.
- [Run the harness](kvhack/README.md) or inspect the [C7 basis](kvhack/notes/final-method.md#assets-and-verification) and [p82tree prerequisites](kvhack/notes/latent_residual/README.md#reproduce-p82tree). Model weights, datasets and fitted parameter files are external.
- [Browse the research log](kvhack/notes/log.md), [experiments](https://github.com/Smallfu666/compress-loop/issues?q=is%3Aissue+label%3Aexperiment) and [archived branches](kvhack/notes/team-archive/README.md). The root [CPU practice task](task/TASK.md) is separate from the GPU contest in [`kvhack/`](kvhack/).

Three-person team · KV cache compression hackathon · 11–13 December 2026
