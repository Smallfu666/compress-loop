# Exact repeated phrase compaction

[Experiment #133](https://github.com/Smallfu666/compress-loop/issues/133), rejected. Detect recurring 16-grams in source order. Protect the first and last 192 positions, keep a 24-token margin and remove only interiors of at least 64 tokens. Skip if less than 8% would be removed. No question or reference is used by the encoder.

| Job | Panel | Variant | P | Ratio | Worst |
|---|---|---|---:|---:|---:|
| 1024931, H200 | 18 RULER | Re-prefill only, BF16 | 100 | 1.169× | 8.29 s |
| 527532, H100 | 16 mixed | Fixed .20 original | 109.09 | 71.29× | 15.31 s |
| 527532 | 16 mixed | Short prefill + .20 | 81.82 | 86.63× | 11.01 s |
| 527532 | 16 mixed | Short prefill + .17 | 72.73 | 99.99× | 15.74 s |

The BF16 probe at 46d7dbb preserved 16.6 points and saved 14.48% of bytes, concentrated in three documents in a single task family. That probe assigned right-aligned positions on the second prefill. The complete pack at c0b6041 performed a shorter zero-based prefill and shifted keys after quantization. The mixed public panel lost three and four scores respectively. In the actual length range P was 85.71 and 71.43. Changes in panel, second eviction, quantization and phase convention prevent assigning the regression to a single cause. Do not submit either pack.
