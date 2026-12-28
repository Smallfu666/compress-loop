# Cross-fitted value prediction (#499)

Start with the complete aligned_pair packet (#351). The encoder and decoder both recover the same frozen predictor activations and physical synthesis basis B as in #478. The only optional field is an m × 192 contiguous FP16 tensor. Leave 1,024 bytes for serialization, choose the largest m ≤ 64 fitting the remaining slack at 384 bytes per landmark and check the actual serialized size against 244 bytes per position. The original packet is the fallback. Keys, the sink and the final 64 value rows are unchanged.

Use the N interior rows. Standardize the decoded features per column with population standard deviation floored at 1e-6. Landmark j is row floor((2j+1)N/(2m)). The RBF bandwidth is the lower median positive distance between distinct landmark indices. For C Cᵀ = K_LL + 0.001 I, use Φ = K_XL C⁻ᵀ. Reject fewer than two landmarks or no positive distances.

Normalize each head in both the residual R and B by the RMS vector norm of its **decoded** middle values, floored at 1e-6. With J = BBᵀ retain eigenvalues above 1e-6 times its maximum. The physical ridge loss is ‖R − ΦAB‖² + λ‖AB‖². For H = ΦᵀΦ and λ = 0.01 tr(H)/m the minimum-norm solve is

    A = (H + λI)⁻¹ Φᵀ (RBᵀ J†).

Form the row targets in parentheses once. Solve in FP64, round A to FP16, multiply in FP32 with the original physical basis and write BF16. The projection diagnostic ‖RBᵀ J†⁄²‖² bounds improvement in the continuous synthesis space before rounding.

Assign whole token types by decreasing count, ties by token ID, to the lightest of four groups, ties by group index. Block i is floor(4i/N). For each nonempty intersection fit on rows outside **both** its group and its block, round and score that intersection. An empty training set rejects the extension. Each row is scored once. Require strictly lower aggregate normalized squared error on these held rows and on the all-row fit. Also require lower causal attention-output error with the actual decoded keys on each of the first two consecutive 24-query groups in the final 64 prefix positions. The last 16 are diagnostic. This is a within-prefix test conditional on the same underlying packet. It cannot establish generalization to other documents or future queries.

Use `notes.lag_pq.run --rates <params> --crossfit-values` for public development, with live identity and #351, and `--replay-rates` in a separate model-free process. The confirmation arm is `crossfit_values`. Its reference digest is pinned to the NCHC5 control from #497. Prior experiments retain their pins. Expansion requires activation, exact checks and the strict generation and packet gates. No additional weights.
