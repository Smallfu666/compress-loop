# Qwen3-8B KV-cache contest survey

**First test v2 at 20× with three equal-byte settings.** At 4,096 tokens, keeping 19% at 4 bits, 25% at 3 bits, or 37% at 2 bits produced **20.27×, 20.33×, and 20.20×** respectively. These are CPU `torch.save` measurements on synthetic tensors. Which setting preserves answers is the open question. At 20–40× the entire archive gets **0.8–0.4 bits per original scalar**. Even dense 1-bit K and V need another source of savings.

## What transfers from the papers

Paired scores below give compressed/full unless labeled otherwise. LB means LongBench. Each comparison uses the paper’s own model, task subset and scoring.

| Method | Reported result and contest fit |
|---|---|
| SnapKV, Ada-KV [1,2] | SnapKV pools end-window attention. With 1,024 slots, LongChat LB GovReport fell to 23.45/30.89 while HotpotQA held at 34.15/33.05. Redistributing slots across heads raised question-agnostic Llama-3.1-8B RULER from 44.02 to 53.29 at 20% retention. v1 already implements the central allocation idea. |
| PyramidKV, HeadKV, CAKE [3–5] | PyramidKV gives earlier layers more slots and reports comparable LB at 12% retention. HeadKV calibrates retrieval/reasoning head importance and gets 32.00/32.90 on six Llama-3-8B LB QA tasks with 128 slots on average. CAKE uses layer attention entropy and temporal variation, scoring 43.39/49.06 on Llama-3.1-8B LB at 128 slots/layer. All three budgets fit variable-length layers. Estimate statistics on sampled queries. |
| KVzip [6] | Reconstructing context identifies tokens that later questions may need. Fig. 17 specifically reports Qwen3-8B RULER holding near baseline at 25% retained. Compression scoring costs about two prefills. Allowed during compression, expensive within 60 s. |
| KIVI, KVQuant [7,8] | KIVI uses channelwise K, tokenwise V and a high-precision recent tail. Two-bit Llama-3-8B scored 44.37/45.21 on LB. KVQuant adds pre-RoPE K, calibrated levels and sparse outliers. Llama-2-7B-32K RULER scored 53.65/56.40 at 3.33 effective bits but only 36.54 at 2.33. Count outlier indices and retain positions if sparse keys need RoPE on reconstruction. |
| QJL, TurboQuant [9,12] | QJL stores signs of random projections of K and its norms. Its 3-bit LongChat KV system scored 35.62/33.05 on LB HotpotQA. The scaled transpose projection materializes equivalent keys. TurboQuant rotates, scalar-quantizes, and optionally sketches residuals for unbiased inner products. Llama-3.1-8B LB scored 50.06/50.06 at 3.5 bits and 49.44 at 2.5. Both permit one-time dense reconstruction. |
| Two PolarQuant papers [10,11] | Han et al. recursively encode angles after random rotation. At 3.875 bits/coordinate, LB scored 48.11/48.63. Wu et al. encode radii/angles of RoPE pairs. With SnapKV’s 1,024 slots their eight-task LB average was 47.80/49.39. Both have explicit inverses. Trigonometry adds runtime. |
| Coupled quantization, CommVQ [13,14] | Joint channel codewords exploit dependence that scalar Lloyd–Max misses. At 1 bit/channel CQ raised LLaMA-7B WikiText perplexity to 8.09 from 5.68. CommVQ’s additive RoPE-compatible codebook gave LB 47.98/48.05 at 2 bits and 44.94 at 1.03. Lookup fits decompression. Train generic tables on own calibration text, budget encoder search and the 100 MiB asset cap. Scalar centroids and vector codebook design minimize reconstruction MSE [26–28]. |
| MiKV, ZipCache [15,16] | MiKV retains low-priority rows at low precision. Mistral-7B MMLU scored 60.9/61.0 at 25% size. ZipCache normalizes saliency for causal exposure and assigns 4/2 bits. Mistral GSM8K scored 41.24/41.62 at 4.98×. Both motivate a cheap second tier. |
| MiniKV, quantized pruning [17,18] | MiniKV combines layer-dependent eviction and 2-bit storage, reporting 86% size reduction and 34.65/35.19 on Llama-2-7B-chat LB with its pyramid variant. At a fixed nominal 16× budget, PyramidKV-based pruning on Llama-3-8B RULER-8k scored 67.5 with 512×16-bit slots versus 82.2 with 2,048×4-bit. Directly testable here. |
| Palu, Eigen Attention, ShadowKV [19–21] | Palu factorizes model projections. At 7.59× Mistral LB scored 40.77/42.54. Eigen Attention changes attention coordinates (OPT-30B, 60% cache, mean accuracy .59/.61). Both need adaptation to activation-derived bases and dense output. ShadowKV’s low-rank K and CPU-resident V gave 83.57/85.53 on Llama-3.1-8B RULER-128k at 1.56% active budget. All offloaded bytes count here and decode cannot fetch dynamically. |
| xKV [22] | Jointly factorizes four layers’ pre-RoPE K and V separately. Table 9’s 4-bit factors gave **25.70×, 87.64/92.09 (95.17% relative)** on ten Llama-3.1-8B RULER tasks at 64k. At 32.12× relative performance fell to 91.91%. Both factors must travel. Short prompts amortize them less well. |
| KVTC, AATC, SPECTRA [23–25] | KVTC’s calibrated PCA, variable bits and DEFLATE fit this storage interface. At 18–20×, Llama-3.1-8B RULER CWE scored 92.4/94.7 and FWE 89.0/92.1 (Table 20). AATC weights transformed coordinates by attention distortion (Qwen2.5-7B RULER-16k .721/.718 at 5.82×). SPECTRA spends bits on high-variance components (Llama-3.1-8B LB 54.00/53.24 at 7.66×). Adapt its weight factorization by estimating a basis directly on calibration KV. |

## Where water-filling breaks

For one query, first-order output error is Σₜ aₜ[Δvₜ + (vₜ−o)(qᵀΔkₜ/√128)]. K distortion depends on the query direction and value contrast. V distortion depends directly on value error. Squaring introduces cross-token and K/V covariances. Even with independent noise the weight involves **E[a²]**. Squaring attention averaged over 64 queries and four query heads hides rare retrieval spikes. Max-pooling seven positions also duplicates one peak. AATC explicitly assumes white noise [24].

For an evicted set S with attention mass m<1, the exact output change is Σₜ∈S aₜ(o−vₜ)/(1−m). This couples eviction decisions. A two-bit row still competes in softmax. Continuous water-filling ignores that discontinuity, scale bytes, correlated errors and greedy token flips. A fixed Hadamard rotation also gives no guarantee of Gaussian coordinates at 1–2 bits. Fit discrete rate–distortion curves by replaying held-back queries, then rank upgrades by output-error reduction per serialized byte. CWE/FWE need distributed evidence and multiplicity. VT needs intermediate links that the final question may barely attend to.

## v1/v2 audit

At 4k the default archives measured **15.19×/15.40×** (v1/v2). CPU PyTorch 2.11 round-tripped one synthetic layer and serialized 36 independent copies. All 1–8-bit pack/unpack checks passed. A retained K/V pair costs `32b+8` bytes in v1, `32b+4` in v2’s Lloyd tiers. Byte-sized log-RMS scales would save 2 B/pair (2.9% at 2 bits). v2 writes 144 KiB of means even with centering disabled. With centering enabled, restore K means because new keys are unshifted. Two tiers’ int32 counts total 2,304 B and fit int16. Archive overhead was 133 kB in default v2. Width 128 gives zero bit padding. Head padding and masks appear only after loading and cost decode time. [v1](../solutions/v1.py) · [v2](../solutions/v2.py)

`scores()` ties every slot at infinity when the harness supplies all queries (`query_window=0`). At 16k its float logits alone would occupy 32 GiB. Separate sampled scoring queries from the protected tail. Both compressors rotate evicted rows too. Gather first. Decoder tier widths/rotation come from process configuration, so freeze the submission settings. [Harness](../harness.py)

## Ranked experiments

| Rank | Change and expected benefit | Main risk | Build |
|---|---|---|---|
| 1 | Compare the three 20× settings above on identical items. Then try 3% at 4 bits + 19% at 2 bits (**29.94× measured**), or 12.5% at 3 bits (**40.36×**). More retained occurrences should help counting [18]. | Two-bit key errors reorder matches. | 0.2 h |
| 2 | Replace mean attention with RMS over causal queries and grouped heads. Try pooling width 3. At fixed bytes, expect better multiquery/VT recall from preserving rare peaks. | One noisy head can monopolize slots. | 0.5 h |
| 3 | Reserve 10% of retained historical slots for coverage, selecting the best row per equal-length block. Preserving distant occurrences should improve CWE/FWE at fixed bytes. | Fewer slots for clustered needles. | 0.5 h |
| 4 | Compare K4/V2, K3/V3 and K2/V4 at 25% retention. Same packed rate, about 20×. Select by greedy scores and held-back query output error. | Value-sensitive QA can reverse the winner. | 0.7 h |
| 5 | Give the first 18 layers 1.25× and the last 18 layers 0.75× the unprotected budget. Expect higher QA recall at the same ratio [3]. | Qwen’s critical layers may differ. | 0.4 h |
| 6 | Try dense per-head PCA on pre-RoPE K and V, calibrated on own text. Two bf16 basis sets cost 18 MiB. Keeping 32 of 128 coefficients at 3 bits gives 21.3× before metadata. Try stdlib zlib on contiguous streams, retaining the smaller representation. KVTC averaged 1.23× extra from DEFLATE [23]. | Rank loss, CPU transfers and codec time. | 2–4 h |
| 7 | Try dense four-layer xKV with packed 4-bit factors. For illustrative ranks K256/V384, factor payload gives 25.6× at 4k and 41.0× at 16k. Invert/reapply RoPE using dense original positions. | Prompt SVD cost and VT accuracy. | 2–4 h |

Screen each change on identical dev items spanning multiquery, VT, CWE, FWE and QA. Keep a uniform-bit control at matched bytes. Confirm the winner on all 13 tasks at all three lengths using the untouched split in `notes/log.md`. Compute ratios from sums, inspect per-task losses, and require P≥95 and worst-item time ≤60 s. Contest accuracy and RTX latency remain unmeasured.

## References


Years refer to first arXiv posting. Links pin the versions checked. The three foundational papers predate arXiv.

1. Yuhong Li, Yingbing Huang, Bowen Yang, Bharat Venkitesh, Acyr Locatelli, Hanchen Ye, Tianle Cai, Patrick Lewis, Deming Chen (2024). *SnapKV: LLM Knows What You are Looking for Before Generation*. [arXiv:2404.14469v2](https://arxiv.org/abs/2404.14469v2)
2. Yuan Feng, Junlin Lv, Yukun Cao, Xike Xie, S. Kevin Zhou (2024). *Ada-KV: Optimizing KV Cache Eviction by Adaptive Budget Allocation for Efficient LLM Inference*. [arXiv:2407.11550v5](https://arxiv.org/abs/2407.11550v5)
3. Zefan Cai, Yichi Zhang, Bofei Gao, Yuliang Liu, Yucheng Li, Tianyu Liu, Keming Lu, Wayne Xiong, Yue Dong, Junjie Hu, Wen Xiao (2024). *PyramidKV: Dynamic KV Cache Compression based on Pyramidal Information Funneling*. [arXiv:2406.02069v4](https://arxiv.org/abs/2406.02069v4)
4. Yu Fu, Zefan Cai, Abedelkadir Asi, Wayne Xiong, Yue Dong, Wen Xiao (2024). *Not All Heads Matter: A Head-Level KV Cache Compression Method with Integrated Retrieval and Reasoning*. [arXiv:2410.19258v4](https://arxiv.org/abs/2410.19258v4)
5. Ziran Qin, Yuchen Cao, Mingbao Lin, Wen Hu, Shixuan Fan, Ke Cheng, Weiyao Lin, Jianguo Li (2025). *CAKE: Cascading and Adaptive KV Cache Eviction with Layer Preferences*. [arXiv:2503.12491v2](https://arxiv.org/abs/2503.12491v2)
6. Jang-Hyun Kim, Jinuk Kim, Sangwoo Kwon, Jae W. Lee, Sangdoo Yun, Hyun Oh Song (2025). *KVzip: Query-Agnostic KV Cache Compression with Context Reconstruction*. [arXiv:2505.23416v2](https://arxiv.org/abs/2505.23416v2)
7. Zirui Liu, Jiayi Yuan, Hongye Jin, Shaochen Zhong, Zhaozhuo Xu, Vladimir Braverman, Beidi Chen, Xia Hu (2024). *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache*. [arXiv:2402.02750v2](https://arxiv.org/abs/2402.02750v2)
8. Coleman Hooper, Sehoon Kim, Hiva Mohammadzadeh, Michael W. Mahoney, Yakun Sophia Shao, Kurt Keutzer, Amir Gholami (2024). *KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization*. [arXiv:2401.18079v6](https://arxiv.org/abs/2401.18079v6)
9. Amir Zandieh, Majid Daliri, Insu Han (2024). *QJL: 1-Bit Quantized JL Transform for KV Cache Quantization with Zero Overhead*. [arXiv:2406.03482v2](https://arxiv.org/abs/2406.03482v2)
10. Insu Han, Praneeth Kacham, Amin Karbasi, Vahab Mirrokni, Amir Zandieh (2025). *PolarQuant: Quantizing KV Caches with Polar Transformation*. [arXiv:2502.02617v1](https://arxiv.org/abs/2502.02617v1)
11. Songhao Wu, Ang Lv, Xiao Feng, Yufei Zhang, Xun Zhang, Guojun Yin, Wei Lin, Rui Yan (2025). *PolarQuant: Leveraging Polar Transformation for Efficient Key Cache Quantization and Decoding Acceleration*. [arXiv:2502.00527v2](https://arxiv.org/abs/2502.00527v2)
12. Amir Zandieh, Majid Daliri, Majid Hadian, Vahab Mirrokni (2025). *TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate*. [arXiv:2504.19874v1](https://arxiv.org/abs/2504.19874v1)
13. Tianyi Zhang, Jonah Yi, Zhaozhuo Xu, Anshumali Shrivastava (2024). *KV Cache is 1 Bit Per Channel: Efficient Large Language Model Inference with Coupled Quantization*. [arXiv:2405.03917v1](https://arxiv.org/abs/2405.03917v1)
14. Junyan Li, Yang Zhang, Muhammad Yusuf Hassan, Talha Chafekar, Tianle Cai, Zhile Ren, Pengsheng Guo, Foroozan Karimzadeh, Colorado Reed, Chong Wang, Chuang Gan (2025). *CommVQ: Commutative Vector Quantization for KV Cache Compression*. [arXiv:2506.18879v1](https://arxiv.org/abs/2506.18879v1)
15. June Yong Yang, Byeongwook Kim, Jeongin Bae, Beomseok Kwon, Gunho Park, Eunho Yang, Se Jung Kwon, Dongsoo Lee (2024). *No Token Left Behind: Reliable KV Cache Compression via Importance-Aware Mixed Precision Quantization*. [arXiv:2402.18096v1](https://arxiv.org/abs/2402.18096v1)
16. Yefei He, Luoming Zhang, Weijia Wu, Jing Liu, Hong Zhou, Bohan Zhuang (2024). *ZipCache: Accurate and Efficient KV Cache Quantization with Salient Token Identification*. [arXiv:2405.14256v1](https://arxiv.org/abs/2405.14256v1)
17. Akshat Sharma, Hangliang Ding, Jianping Li, Neel Dani, Minjia Zhang (2024). *MiniKV: Pushing the Limits of LLM Inference via 2-Bit Layer-Discriminative KV Cache*. [arXiv:2411.18077v3](https://arxiv.org/abs/2411.18077v3)
18. Jiebin Zhang, Dawei Zhu, Yifan Song, Wenhao Wu, Chuqiao Kuang, Xiaoguang Li, Lifeng Shang, Qun Liu, Sujian Li (2024). *More Tokens, Lower Precision: Towards the Optimal Token-Precision Trade-off in KV Cache Compression*. [arXiv:2412.12706v2](https://arxiv.org/abs/2412.12706v2)
19. Chi-Chih Chang, Wei-Cheng Lin, Chien-Yu Lin, Chong-Yan Chen, Yu-Fang Hu, Pei-Shuo Wang, Ning-Chi Huang, Luis Ceze, Mohamed S. Abdelfattah, Kai-Chiang Wu (2024). *Palu: Compressing KV-Cache with Low-Rank Projection*. [arXiv:2407.21118v2](https://arxiv.org/abs/2407.21118v2)
20. Utkarsh Saxena, Gobinda Saha, Sakshi Choudhary, Kaushik Roy (2024). *Eigen Attention: Attention in Low-Rank Space for KV Cache Compression*. [arXiv:2408.05646v2](https://arxiv.org/abs/2408.05646v2)
21. Hanshi Sun, Li-Wen Chang, Wenlei Bao, Size Zheng, Ningxin Zheng, Xin Liu, Harry Dong, Yuejie Chi, Beidi Chen (2024). *ShadowKV: KV Cache in Shadows for High-Throughput Long-Context LLM Inference*. [arXiv:2410.21465v3](https://arxiv.org/abs/2410.21465v3)
22. Chi-Chih Chang, Wei-Cheng Lin, Chien-Yu Lin, Hung-Yueh Chiang, Yash Akhauri, Xilai Dai, Huiqiang Jiang, Yucheng Li, Luis Ceze, Kai-Chiang Wu, Mohamed S. Abdelfattah (2025). *xKV: Cross-Layer KV-Cache Compression via Aligned Singular Vector Extraction*. [arXiv:2503.18893v2](https://arxiv.org/abs/2503.18893v2)
23. Konrad Staniszewski, Adrian Łańcucki (2025). *KV Cache Transform Coding for Compact Storage in LLM Inference*. [arXiv:2511.01815v2](https://arxiv.org/abs/2511.01815v2)
24. Hannah Laus, Claudio Mayrink Verdun, Hao Wang, Flavio du Pin Calmon, Felix Krahmer (2026). *KV Cache Compression Through the Lens of Transform Coding*. [arXiv:2608.14191v1](https://arxiv.org/abs/2608.14191v1)
25. Jiamu Zhang, Liang Wu, Kelly Wan, Hanjie Chen, Liangjie Hong (2026). *SPECTRA: Pushing the KV Cache Beyond the 2-Bit Cliff via Spectral Transform Coding*. [arXiv:2608.07915v1](https://arxiv.org/abs/2608.07915v1)
26. J. Max (1960). *Quantizing for minimum distortion*. [DOI 10.1109/TIT.1960.1057548](https://doi.org/10.1109/TIT.1960.1057548)
27. S. Lloyd (1982). *Least squares quantization in PCM*. [DOI 10.1109/TIT.1982.1056489](https://doi.org/10.1109/TIT.1982.1056489)
28. Y. Linde, A. Buzo, R. Gray (1980). *An Algorithm for Vector Quantizer Design*. [DOI 10.1109/TCOM.1980.1094577](https://doi.org/10.1109/TCOM.1980.1094577)
