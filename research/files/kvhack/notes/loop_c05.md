# c05 · Per-layer K and V steps on v10

Can the same number of kept slots tolerate coarser steps if the most sensitive layers get finer ones? All arms use KVzap keep 0.20, the head basis fitted on all rows, v10 rANS, and the usual half step on the tail.

| Arm | Base K / V step | Layer allocation |
|---|---|---|
| `c05_h20c` | 1.0 / 1.5 | Uniform reference |
| `c05_h20c_sens` | 1.0 / 1.5 | Fitted K and V multipliers |
| `c05_h20d_sens` | 1.3 / 2.0 | Same fitted multipliers |

## Expected rate

With equally many kept coefficients per layer and high-rate scalar quantization, multiplying a step by $m$ saves $\log_2 m$ bits per coefficient. The fitted multipliers have geometric mean one separately for K and V. **h20c-sens therefore targets lower distortion at roughly zero first-order bit saving.** Relative to plain h20c, h20d-sens is predicted to save 0.379 bits per kept K coefficient and 0.415 per kept V coefficient, averaging **0.397 bits per kept scalar**, or about **0.079 bits per original scalar** at keep 0.20. The latter estimate neglects the small sink fraction.

Let $s_l$ be a layer's KL per unit noise power for one kind. Under the quadratic noise model, the clamped allocation permits a common step increase of $\sqrt{\mathrm{mean}(s)/\mathrm{mean}(s m^2)}$ at equal modeled KL. The probe prints the base-2 log of this factor as the potential bit saving. Without the clamp the denominator is the geometric mean of $s$. For h20d to recover the h20c modeled distortion, the fitted factor would need to reach 1.30 for K and 1.33 for V. The 8B factors are unmeasured. Actual slot counts vary by layer, and skipped columns, coarse rounding, the rANS tables and fixed archive bytes affect the real rate.

Compare all three arms on complete matching question-agnostic RULER, LongBench and MRCR dev items. Compare total archive bytes and P separately for each set. Look for a quality gain at comparable size for h20c-sens and smaller archives with preserved P for h20d-sens. A size gain accompanied by a P drop on any set is a trade-off. The plain h20d arm from c04 can isolate the effect of allocation at 1.3 / 2.0 if its item hashes and settings match.

## Offline inputs and probe cost

The original `fit_basis.plan` reads one pinned training shard each from WikiText-103 raw, FineWeb-Edu and UltraChat. The c05 script chooses `--corpus wikitext` and streams three disjoint text spans from the first WikiText training shard. The model and tokenizer use the existing Qwen3-8B revision `b968826d9c46dd6066d109eabc6255188de91218`. The supplied cache inventory leaves **one training file to restore**. Run this on the login node with the same Hugging Face cache as the allocation.

```bash
HF_HUB_OFFLINE=0 python - <<'PY'
from huggingface_hub import hf_hub_download
print(hf_hub_download(
    "Salesforce/wikitext", "wikitext-103-raw-v1/train-00000-of-00002.parquet",
    repo_type="dataset", revision="b08601e04326c79dfdd32d625aee71d232d685c3",
))
PY
```

In the allocation, run `bash kvhack/tools/loop_c05.sh` from the repo root with the same `KVH_STORE` as c04. The runner expects `klt_v1.pt`, `assets_kvzap.pt`, and the usual staged sbench dev data. It checks the dev files before fitting so sbench can run offline. Only WikiText enters the fit. The probe output and pack logs go under `kvhack/out/`.

Each 2,048-token segment has one 1,983-token prefill and 145 continuation forwards of 64 positions each (one clean, 36 layers × K/V × two noise powers). Across three segments that is **3 prefills and 435 short forwards**, or 27,840 continuation positions versus 334,080 in the original defaults. The probe loads the model once, reuses each clean prefix, and reports wall time per segment. GPU time and peak memory for Qwen3-8B remain unmeasured.

## Calibration and codec checks

The probe now scores the distributions predicting the final 64 tokens, including the first continuation target. It measures each head's centered key RMS after undoing RoPE. Isotropic noise with that RMS can be added directly to the rotated keys. Each layer and kind gets one independent noise direction per segment, shared between powers 0.02 and 0.08 so their KL ratio checks local linearity. It solves the per-kind normalization with the [0.5, 2.5] clamp in place. The fit measures a full generic-text cache. Selection, tail protection and coarse quantization can change layer sensitivity in the benchmark.

`pack_v10.py --sens` places only the fitted float32 multiplier tensor in the existing assets file alongside the basis. For Qwen this adds 288 bytes of tensor data once and zero bytes per item. Both processes read the same factors. Each layout entry uses the same effective body and tail steps for quantization, column omission, rANS table IDs and reconstruction.

The CPU tests compare complete packed h20c archives against frozen v10 with the multipliers absent and with all ones. For random K/V multipliers they independently compute the expected table IDs, recover the exact integer stream, and check the reconstructed bf16 values and masks in a fresh decoder for both head and layer bases. A tiny randomly initialized CPU Qwen exercises the probe end to end on synthetic tokens, including a full-forward check on the clean continuation logits.

The full `kvhack/tests` suite passed all 135 CPU tests. Transformers emitted two deprecation warnings about the existing `past_key_values` argument. The c05 runner also passed `bash -n`.
