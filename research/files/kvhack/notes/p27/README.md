# P27 · document-only cache distillation (#126)

One compact memory is learned inside the encoder. Every update uses only source fragments. The model is frozen. The decoder only unpacks tensors. Never use rehearsal KL as a performance estimate.

## CPU feasibility

Run `python kvhack/notes/p27/smoke.py` with the local 0.6B revision c1899de289a04d12100db370d81485cdf75e47ca. Same 2304 tokens, 2016289 serialized bytes, 131.0532×. Both independent-process decodes and parameter checks passed.

- 30433a2. Changing 3-bit bins never improved KL (1.1964, 4.4450, 1.4182, 1.2144). Rejected before GPU.
- 45c06a1. Fixed integer bins and optimized existing scales. KL 1.1964, 1.1103, 1.0420, 0.9848. 7.61s on CPU. Advanced to paired generation only.

## Public screen

Run `bash kvhack/notes/p27/offline.sh` with the offline caches on a compatible GPU.

45c06a1d96964be5596b84ddc8537aa0638e2a0a (solution + screen), harness blob 28a587d. Qwen3-8B b968826d9c46dd6066d109eabc6255188de91218, KVH_AGNOSTIC=1 KVH_MASKMODE=normal, no other codec env. RULER public 24adceac/c32, seed kvh, skip 2 per task 2, indices [0,8,14,22] at each of 4096,8192,16384. SHA256 of newline-joined item hashes 655962620f272b310ce6ad543bd9e1fdbdaef6a3e4647c33faeb0554f748563f. Compare to cached same-hash c32 identity + c30_side. Arms initial / distill (3 scale updates, normalized initial step .012), same payload size, identical integer symbols. No tuning on official items.

H200 1023443, 84s, both rc 0. All 24 generations complete, 12 IDs match full reference and cached control. Torch 2.11.0+cu128 / transformers 4.57.6. Full 12/12, cached c30_side 10/12. Both initial and distill scored 4/12, P33.333 at 128.9300× (16,074,473,472 / 124,675,980 bytes). In actual 4k–16k lengths both 3/8, P37.5. Three shorter samples 1/3, one longer 0/1. Max total 4.638 → 4.397s, max codec 0.180 → 0.627s, peak 21.28 GiB. Mean training KL 2.43034 → 1.78559, lower on 12/12. Changed 5 predictions, +0/−0 on scores. This version fails the held quality and improvement gates. Suspected cause: the source-fragment loss rewards local continuations that need not recover omitted associations.

The timing includes only this local public harness. This is a bounded adaptation of the [Cartridges](https://arxiv.org/abs/2506.06266) idea. Their offline training regime and serving-memory metric are different.
