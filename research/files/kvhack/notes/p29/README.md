# Source recall as a document budget selector

Issue [#130](https://github.com/Smallfu666/compress-loop/issues/130). Rejected on the second panel.

The encoder appends eight isolated 12-token excerpts of the source. It compares model logits on each excerpt with a full prefix, a 20% mask and a 10% mask. A fixed KL and confidence threshold chooses 10%, 15.5% or 20%. The question never participates in this decision. Only the original sparse codec runs at decode. The two panels were specified in advance in screen.py with disjoint item hashes.

| Job | Input | Full score | Fixed score | Adaptive score | Fixed ratio | Adaptive ratio | Adaptive P | Worst time |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 527503 | 16 public | 11 | 12 | 12 | 71.293× | 106.205× | 109.09 | 15.31 s |
| 527512 | 22 disjoint | 18 | 16.667 | 15 | 71.463× | 95.916× | 83.33 | 19.91 s |

Both runs used the Qwen3-8B bf16 revision and H100 80 GB with Transformers 4.57.6 at 8b55b94. These are public harness scores, not contest results. Several contexts lie outside the contest length after tokenization. Restricting the second set to the 15 in-range inputs gives 95.485× and P93.939. The first panel had zero usable full containment score on its MRCR and LongBench items. On the second panel, two items lost credit without gains. A possible explanation is that self-recall on a few spans overlooks relationships elsewhere. We did not test that cause. Do not submit.

NCHC4 fixture 1024771 on H200 checked isolated masking against separate cache crops and branch decisions at 9330373. Maximum log-probability difference was 9.54e-7. Hook cleanup passed both the normal and forced-error checks.
