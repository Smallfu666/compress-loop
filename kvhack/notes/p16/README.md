# P16 · Quantized transfer of replay-based row selection

Issue #109 checks whether the promising controls in #108 transfer to fresh documents through an actual serialized representation. Run in the local contest environment from the repository root.

    OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 python -m pytest -q kvhack/notes/p16
    OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 python -u kvhack/notes/p16/replicate.py

T uses trailing-window attention mass. R uses attention mass from eight replayed 16-token prefix segments. F uses the squared change in attention output from deleting each prefix row under the same replays. All use P15's fixed 10% selection, four sinks and a 64-token tail. Only prefix-derived information enters the archive. Each independent continuation starts at the full original position. Seeds 51 and 52 use the P11 generator with 112 records. Seeds 53 and 54 use 112 inventory records with bins and quantities. Each document has six held lookup lines, positions 4, 9, 14, 19, 24 and 29.

The diagnostic codec stores the first four rows in FP16. It uses signed 8-bit symbols with per-head per-channel RMS scales in FP16. Keys are rotated back to their original basis before quantization and forward at their retained positions on decode. K and V use steps 1.6 and 1.5, halved for the last 64 tokens. Pack channel-major symbols with zlib level 1. Serialize indices, sinks, scales and streams with torch.save. The model receives reconstructed bf16 values cast to its float32 CPU dtype. Ratios divide total bf16 K+V bytes by total archive bytes. This isolates selection under a shared codec. It does not include the calibrated 8B KLT, KVzap or the leaderboard harness.

Require R and F separately to reduce full-model KL by at least 10% vs T, improve KL for every document, and increase neither target NLL nor bytes by more than 2%. Also require F to beat R in pooled KL. Report both document types separately.

## Measured results at 54ab75a

All three wire tests passed, including decompression in a new interpreter without Transformers. The four documents contained 4,468, 4,530, 4,165 and 4,163 tokens. The model scored all 24 independent continuations, 492 predicted tokens. Total raw size was 1,987,084,288 bf16 bytes. See [issue #109](https://github.com/Smallfu666/compress-loop/issues/109).

| Method | Bytes | Ratio | Record KL | Inventory KL | Pooled KL | Agreement | NLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| T | 46,356,956 | 42.865× | 3.43613 | 3.91152 | 3.66030 | 16.06% | 5.91761 |
| R | 46,758,428 | 42.497× | 3.85281 | 3.39936 | 3.63899 | 18.09% | 5.62685 |
| F | 46,967,772 | 42.307× | 3.95234 | 3.69237 | 3.82975 | 14.84% | 5.71879 |

R and F both failed the pre-registered conditions. Their KL improved on the two inventory documents and worsened on the two record documents. This does not separate the effect of changing documents from the effect of quantization.
