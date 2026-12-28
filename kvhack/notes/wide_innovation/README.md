# Wide innovations for Qwen3-8B

[Experiment #497](https://github.com/Smallfu666/compress-loop/issues/497) tests whether a sparse choice over all positions and projected coordinates can recover information lost to the narrow residual subspaces in [#241](../closed_loop/README.md). The prediction order follows the public [R4 decoder](https://github.com/weige15/edgeai/commit/ded104f6682753439393157d832257f309af4170). This implementation fits its own factors, uses its own packet format and requires no third-party weights beyond the base model for calibration.

The existing calibration pass uses seven WikiText-2 train blocks, each with a 1,792-token prefix and 256-token continuation. Exclude the sink. For each layer and stream, center and scale the physical channels with the gradient-weighted head scales from #241, remove RoPE before K analysis and fit a PCA basis. Quantize basis columns and both rank-64 ridge factors to signed int8 with FP32 scales before use. Single-precision synthesis uses the transposed decoded basis. K has 512 components and V has 768. K uses up to two prior layers of decoded K,V for the same position. V also uses decoded K at this layer. During both fitting and inference, standardize each decoded coordinate by its calibration mean and SD with a floor of 10% of innovation RMS.

Unit budget shares are proportional to RMS of the scaled, centered calibration features. Fit feedback at 240 bytes per non-sink row. At inference charge the 300-byte WI01 header, lossless first row (XOR against the included public chat reference or raw BF16) and a 2,048-byte serialization reserve before allocating bytes. Round cumulative budgets down and carry unused bytes forward. Check the actual serialized size against 244 bytes per position.

For innovation e, evaluate signed levels of magnitude (0.85, 1.8, 3.5, 7) times coordinate RMS. Rank positive gains w(2ea − a²). The diagonal weight w projects scaled channel variances with squared basis entries and has a 5% within-unit mean floor. This proxy ignores interactions and subsequent changes to prediction. The remaining coordinates retain their prediction.

The little-endian header stores magic, length, sink length and 72 uint32 counts. For k positive corrections in U addresses use b = floor(log₂(U/k)). Concatenate k low b-bit fields, a high vector with bit (address >> b) + ordinal set for each sorted address, and k three-bit codes (negative flag in bit 2). Pad once per unit, least significant bit first. The exact bit cost is k(b+4) + ceil(U/2ᵇ) − 1. Zero counts cost no body bytes. The byte allocator maximizes feasible k over all integer b without fitting a rate to evaluation scores.

Run from the repository root using the pinned research environment and PYTHONPATH pointing to kvhack. Supply AR_MODEL, KVH_DATA, a fresh AR_OUT and the legacy AR_P82 control directory for development. Use KVH_AGNOSTIC=1 and KVH_MASKMODE=normal with no SDPA override.

```bash
python -m notes.wide_innovation.run dev "$asset"
env -u AR_MODEL -u KVH_DATA python -m notes.wide_innovation.run replay "$asset" --digest "$digest"
```

Use the SHA-256 from the development manifest for replay and for both confirmation modes, short and long, only after the paired development gate passes. Diagnostic error columns compare prediction alone, unquantized projected coefficients and coded reconstruction at the same history. Separate model-free replay checks complete BF16 cache hashes. The live aligned-pair control uses its own assets and its independently checked NCHC5 diagnostic hashes. Repeated public panels provide no hidden-set guarantee.
