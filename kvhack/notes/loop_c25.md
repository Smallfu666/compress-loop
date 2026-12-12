# c25. Lossless prediction of v10 symbols

## Decision before the run

Submit the integer arm only if every item on `mrcr r16 r8 r4` has identical prediction text and scores (including MRCR difflib) to plain k16v15, the pooled archive ratio is strictly higher, and the largest per-item sum of compression and decompression times on r16 is under 15 seconds on H200. A failed or incomplete comparison rules out submission. Only a person submits.

## Method

Keep plain v10's selected rows, spread masks, quantizer and reconstruction. In each layer, visit V heads in order, then K heads in order. Use the c24 independent-layer weights, the earlier heads of the same kind, and for K the same-slot V head. Each source contributes its decoded coefficients and a presence bit, followed by one bias for the full feature vector.

Multiply the features and fitted weights in float64 on the device. Divide by the decoder's row step and round to the nearest integer, ties to even. Float64 keeps the predictor out of TF32 and avoids an fp32 rounding decision near a half step. The plain v10 transforms keep their original precision.

Send the plain symbol minus this integer prediction using v10's group tables. Differences outside ±32767 use the reserved rANS escape payload −32768 and an ordered int64 overflow stream. Add the prediction back before plain reconstruction and use those reconstructed coefficients for later heads. Masked coordinates contribute zero.

Run `bash kvhack/tools/loop_c25.sh` in an existing H200 allocation with cached data. Set `KVH_PRED_WEIGHTS` to reuse a fitted file. The launcher can also reuse `out/c24_weights.pt` or fit VK independent on the six WikiText calibration windows. Compare the ratios as total original bytes divided by total archived bytes across the four sets.
