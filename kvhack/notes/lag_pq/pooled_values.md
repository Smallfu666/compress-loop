# Joint scales for pooled value reads (#505)

Start from the complete #404 packet. On each consecutive block of up to eight
positions between the sink and the last 64 tokens, let r be the residual from
the calibrated #351 reconstruction and u the #404 signed synthesis direction
after rotating keys. Put u = 0 for unpatched rows. Fit positive FP16 scales s
by first solving the unconstrained FP64 system for

    sum_i ||r_i - s_i u_i||² + ||sum_i (r_i,V - s_i u_i,V)||² / m

where m includes unpatched rows. Directions sharing a physical head use that
head's residual once. The first term covers individual reads. The second
penalizes coherent value error in a uniform read. A constant logit shift
cancels under softmax, so there is no pooled key penalty.

Try fractions 1, 1/2, 1/4 and 1/8 of the step in order. After FP16 rounding
and BF16 reconstruction, accept the first strict loss reduction per block
with positive row gains over the inner packet and at most 1% more error per
patched row than #404, separately for K and V on touched heads. Otherwise
keep the original scales. No question information enters the objective.
The pooled metric omits terms constant across proposals.

Only bytes 0 and 1 of each 14-byte record can change. Restore these bytes
and verify the original serialized hash. Generation and model-free replay
use the original omitted_side decoder. The public development option is
`--pooled-values` with `--rates` or `--replay-rates`. The disjoint confirmation
arm is `pooled_values`. Use the pinned NCHC5 reference and the same four fixed
files as #351. Neither the surrogate nor the reused panel measures accuracy
on unseen data.
