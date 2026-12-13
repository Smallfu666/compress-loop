# P28 · interpolate a whole cache per document (#127)

Choose actual document positions by diversity in a fixed subsample of channels. Encode four exact anchors followed by 3-bit rows with fp16 scales. Center the quantized representatives and estimate one mixture per target position across all layers, separately testing signed ridge regression and nonnegative nearest-four weights. Both store int8 coefficients and fp16 row scales. Reapply the original rotary phases and restore the sampled positions. The control uses its coordinate budget for extra positions and drops everything else. The decoder has no model, token sequence or assets.

## Diagnostic

Run `python -m pytest -q kvhack/notes/p28/test_codec.py`. Both tests passed, including independent-process decoding. The optional CPU loop is `python kvhack/notes/p28/loop.py <new-jsonl>`. The first attempt stopped due to memory contention, rc 143, zero completed documents. No small-model quality conclusion.

## Direct public test

Reproduce with `bash kvhack/notes/p28/offline.sh` on an offline GPU with the cached model and data. Two disjoint panels have fixed identity digests and cached full scores. The second is automatically skipped if neither candidate qualifies.

26adda9da1c31c74d6eb398a06aabc85a7948d49, solution a3f311a, harness blob 28a587d. Qwen3-8B b968826d9c46dd6066d109eabc6255188de91218, KVH_AGNOSTIC=1 KVH_MASKMODE=normal, no other codec env. RULER public 24adceac/c32, seed kvh, skip 2 per task 2, indices [0,8,14,22] at each of 4096,8192,16384. SHA256 of newline-joined item hashes 655962620f272b310ce6ad543bd9e1fdbdaef6a3e4647c33faeb0554f748563f. Compare to cached same-hash c32 identity + c30_side. Arms drop / affine / local. Only if >120×, P>=95, faster than 60s per item and score strictly above drop, confirm passing arms vs drop on the disjoint indices [1,9,15,23], same splits, digest 9eadd5c6660eb83e593b2364352ab90d00c3e103c57696e19917f0462a87ea81. Cached full scores are 12/12 then 11/12. No hidden data or submission.

H200 job 1023574 completed 36/36 primary generations, both rc 0, marker 124s. Torch 2.11.0+cu128, transformers 4.57.6. Independently rechecked all hashes, containment, protocols and byte totals. Full reference 12/12, c30_side 10/12. Direct samples 1/12, P8.33 at 128.3485×; affine 1/12 P8.33 and nearest-four 0/12 P0 at 128.3076×. Original 16,074,473,472 bytes, direct 125,240,796, fills 125,280,764. Worst total seconds 3.912 / 5.010 / 5.029, peak 20.77 GiB. All 9 retrieval tasks scored 0 in all arms. Actual 4k–16k subset 1/8, 1/8, 0/8; all 4 outside that range failed. Neither reconstruction passed, confirmation panel automatically unused. Suspected cause: too little independent retrieval information survives a single set of positions and shared coefficients across layers.

This implementation is retired. No official submission.
