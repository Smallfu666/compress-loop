# c10. Restore the norms of kept v10 body rows

Compare each restored arm with its plain arm on the same dev2 and dev3 RULER items and LongBench dev items. The hypothesis is that some of the coarse-step quality loss comes from changing the lengths of the kept keys. A head gain corrects a common scale error. A row norm can also correct variation between tokens. Both preserve the reconstructed direction, including its angular error. The comparison of K-head with K-head + V-head at h20e isolates the value correction. Check paired quality and total archive bytes before assigning a gain to either correction.

## Gaussian energy prediction

The local packed h20c head-basis asset has SHA-256 `430f98269e46e17fb70100963341acb54aa4852fbb31bd914ee62c977ca2f0bb`. Its `var` tensor contains 36 layers × 2 kinds × 8 heads × 128 KLT columns from the all-row fit. Mean variance is 1 for each kind. Model coefficient i as σᵢ Z with Z standard normal and σᵢ² equal to its fitted variance. Use plain body rounding, zero shrink and no row normalization.

For step s, v10 codes a column if round(2 log₂(σᵢ/s)) ≥ −4. A dropped column contributes zero reconstructed energy and retains its full original energy in the denominator. For a coded column, summing the Gaussian tails at the rounding boundaries gives

$$
E[\hat x_i^2] = s^2 \sum_{k\ge 1} (2k-1)\,\mathrm{erfc}\left(\frac{(k-1/2)s}{\sqrt{2}\,\sigma_i}\right).
$$

Sum through k = ceil(12 max(σᵢ)/s + 0.5) in float64. For each kind, divide summed reconstructed energy by summed original variance to get R. The RMS amplitude factor is √R. Multiplying decoded keys by 1/√R multiplies their logits by that same gain for fixed queries.

| Body step | K energy R | V energy R | K gain 1/√R | V gain 1/√R |
|---:|---:|---:|---:|---:|
| 1.0 | 1.05288 | 1.08257 | 0.97457 | 0.96111 |
| 1.3 | 1.07098 | 1.13420 | 0.96630 | 0.93898 |
| 1.6 | 1.08197 | 1.18304 | 0.96138 | 0.91939 |
| 2.0 | 1.08314 | 1.21708 | 0.96085 | 0.90644 |
| 2.5 | 1.06478 | 1.18455 | 0.96911 | 0.91881 |
| 3.0 | 1.03139 | 1.07699 | 0.98467 | 0.96360 |

Rounding adds enough energy in surviving columns to outweigh the energy lost in dropped columns at all six steps. This predicts modest aggregate K downscaling at both candidate steps. The implemented gain is measured on selected rows per item and per head after restoring the physical channel means and scales. Selection, non-Gaussian coefficients and mean energy can all change the gain. This calculation yields no numerical prediction for RULER P.

## Restoration and byte cost

Use each head's physical vector after inverse KLT and de-standardization. Restore K before reapplying RoPE at its original position. RoPE preserves Euclidean length. Restore V directly in the value domain. The encoder fits against original inputs and uses the decoder's fp16 mean, scale and shrink when reconstructing. Sink and forced tail rows retain their existing coding.

- **Off.** Zero additional bytes. The decoder reads restoration metadata from the archive, so it also accepts older archives.
- **Head.** Store one fp16 gain per head for each active layer and kind with kept body rows. Fit the square root of the ratio of summed original and decoded squared lengths. Use unit gain for zero decoded energy. The gain is capped at the largest finite fp16. Two bytes give finer gain resolution near one than an octave code at negligible item cost. At 36 layers and 8 heads the payload is at most 576 bytes for K or 1,152 bytes for K and V together, plus archive framing.
- **Row.** Store one signed byte per kept body row and head of the enabled kind. The head reference is the typical physical length computed from the existing header, √(‖μ‖² + d·scale²). Store round(16 log₂(length/reference)), clipped to [−127, 127], with −128 reserved for exact zero. A nonzero in-range target is within half a cell, a factor of 2^(1/32) or about 2.19%. Finite endpoint codes cover about eight octaves on each side of the reference. The final bf16 cast adds its usual rounding. A decoded zero stays zero. The item log reports zero and checked row counts in K, V order. Packed runs print those counts into the benchmark log.
- **Interaction with KVH_ROWNORM.** The old byte describes the centered, standardized transform row's RMS. Adding the head mean changes its physical length. With both options enabled, the physical norm byte supplies the body quantizer's input scale as well as the restoration target. Use the decoded length relative to the head reference, with a 2⁻⁸ floor for division. A layer-basis transform row uses the RMS of its heads' relative lengths. This changes body coefficient quantization in this combination and avoids a second body scale. Tail rows keep their original RMS byte. All six c10 arms use the default KVH_ROWNORM=0.

Budget roughly **3–5% lower compression ratio for K-only row mode**. The byte adds 4–6.25% to a 128–200 bit K body coefficient payload. The whole-archive change depends on the unmodified V stream, mask, sink and tail. For an 8,192-token item at a plain 84.5×, raw bytes are 36 × 8 × 8,192 × 128 × 2 kinds × 2 bytes. At keep 0.2, round(0.2 × 36 × 8 × (8,192 − 4)) − 36 × 8 × 128 = 434,765 K body codes. Adding those bytes predicts **82.01×**, a 2.95% ratio loss before archive framing. One K head gain per head and layer adds about 0.004% to the same archive.

## Six benchmark arms

| Arm | K / V step | K restoration | V restoration |
|---|---|---|---|
| h20e | 1.6 / 2.5 | off | off |
| h20e_khead | 1.6 / 2.5 | head | off |
| h20e_krow | 1.6 / 2.5 | row | off |
| h20e_kvhead | 1.6 / 2.5 | head | head |
| k25v20 | 2.5 / 2.0 | off | off |
| k25v20_krow | 2.5 / 2.0 | row | off |

The runner packs the all-row head basis at keep 0.2 and uses shards `r16 s16 r8 s8 lb r4 s4`. Compare each restored arm with the control at its own step pair.

Local CPU verification passed all 155 tests in `kvhack/tests`, including 12 c10 cases, with `.venv/bin/python -m pytest -p no:cacheprovider -q kvhack/tests`. The six-arm runner also packed and round-tripped synthetic CPU inputs for every candidate with the benchmark call intercepted. Each row arm logged 0 zero reconstructions among 50 checked synthetic K rows. Dev quality and realized contest archive costs await benchmark data.
