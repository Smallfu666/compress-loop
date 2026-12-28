# Learned innovations at a measured byte cap

[Experiment #501](https://github.com/Smallfu666/compress-loop/issues/501) tests the
[public R4 inference equations and tensors by weige15](https://github.com/weige15/edgeai/tree/ded104f6682753439393157d832257f309af4170/kvcompress/submit/codec_r4_450x).
The source blob is `d3ed6c1bdfbc3608f9ac7f995b3c0e9e6b224c22` and the tensor blob is
`721a3272b81c4c42ec3e042cc63aeb6121ac34b0`. This independent implementation uses only the
102,605,274-byte tensor file, with SHA-256 pinned in codec.py. No upstream Python is loaded.
The branch contains no weights. The training details and competition performance are unknown.

Keys are projected after undoing RoPE. Each rank-224 prediction uses individually projected
standardized reconstructions, with the previous layer before the penultimate layer, K before V,
and current K appended only for V. The innovation is rounded in 512 key or 768 value coordinates,
then clipped to ±32767. Interior coordinates with b / step below .02 carry the prediction.
The first and last four positions use quarter steps. Position zero has zero latent correction
and a separate physical int8 vector with BF16 scale per head, costing 74,880 bytes.

LI01 uses its own static Laplace rANS layout. Round 16 log₂(step / scale) to an integer
in [−200, 200], using the edge scale on the boundary. Each signed value from −127 to 127
and the escape symbol gets one slot before allocating the remaining 20-bit mass. The
mode gets the remainder. Send exact int16 escapes. The stream puts edge rows before
interior rows and interleaves 8,192 lanes without padding. Each final state costs seven
bytes. Each renormalization emits three bytes. Count the header, checksum and actual
torch.save overhead. This format has no byte compatibility claim with R4.

Try step multipliers 1, 1.0625, 1.125, 1.1875, 1.25, 1.375, 1.5, 1.75, 2, 2.5, 3, 4
in that order. Rebuild the feedback history for all edges and up to 256 evenly spaced
interior midpoints at each screening step. Scale only the interior cost by population.
Allow 2,048 bytes for serialization and choose the first estimate within 97% of
244 bytes per position, or the final rate. Encode in full from layer zero. If the
serialized packet overflows, retry once two grid entries coarser, bounded at 4.
Reject a second overflow. Question, task and generation scores never enter this choice.

From kvhack, run `python -m notes.learned_innovations.run dev "$ASSET"` with the frozen
research environment and the private read-only tensor file. The separate WikiText
unit-rate diagnostic can exceed the cap. It receives no panel score. The capped and
unit diagnostics each compare 72 states and the reconstructed BF16 cache in a fresh
process via `env -u AR_MODEL -u KVH_DATA python -m notes.learned_innovations.run replay "$ASSET"`.
The live #351 control uses separate assets of 103,114,362 bytes. Only complete public
4K skip-8 generation above P95 and 600× qualifies for the disjoint skip-13 test.

## Reinvest first-row savings

[Experiment #503](https://github.com/Smallfu666/compress-loop/issues/503) adds `--reinvest` to the
development and replay commands. LI02 quantizes the independent WikiText chat reference with
the same BF16 scales as LI01. It sends the shorter of the literal 74,880 bytes or the zlib
level-6 XOR against that reference, including the scales. Subtract stream lengths, checksum,
header and terminal states from the packet length to find the first-row length. Exactly
74,880 means literal. The decoder bounds inflation and requires one complete stream.
The reference adds 149,047 bytes for a total fixed cost of 102,754,321 bytes.

On the separate WikiText passage, first reproduce the archived LI01 packet, then reuse its
streams at exactly the same multiplier. Require smaller serialized size and matching head
bytes, integer innovations, all 72 feedback states and the full BF16 cache. Only then run
the new selector. It charges actual first-row bytes and scans 1 through 1.75 in steps of
1/32, then 2, 2.5, 3 and 4. The screening margin, overflow policy, learned tensors and
entropy model stay fixed. Only the selected LI02 rate gets a generation score. Confirmation
uses the frozen development reference file supplied as `AR_REFERENCE`.
