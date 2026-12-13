# P40　保留完整原文片段的 KV

[實驗 #142](https://github.com/Smallfu666/compress-loop/issues/142) · [既有 eviction 與量化文獻比較](https://github.com/Smallfu666/compress-loop/blob/2ba771b/kvhack/notes/p33/SURVEY.md)

研究問題是以原文預測難度選擇整段記憶，能否保住跨段查找所需的關聯。[P26](https://github.com/Smallfu666/compress-loop/issues/122) 以很少的 token 重寫前綴，多鍵查找失敗。[P32](https://github.com/Smallfu666/compress-loop/issues/133) 刪掉完全相同的片語後再建立快取，只有少數原文變短。P40 直接複製原始 prefill 產生的 KV，包括已套用原始位置旋轉的 K。生成從原始長度接續。這能保留已選位置的原始上下文，但不能取回被刪除的位置。

## 可驗證的機制

- 壓縮時用凍結的 Qwen3-8B 對完整原文再做一次前向，分批投影到詞彙表。計算每個觀察到的 token 在給定前文時的負對數機率。這與整個預測分布的熵不同。模型沒有看到真正的使用者問句或答案，沒有留下 hook。
- 保護最前 64 與最後 128 個位置。中間切成 32 個 token 的不重疊片段，末端不足一段的部分保留。取各段內最大的四個負對數機率相加，選最高的 30% 完整片段，仍依原始順序儲存。以完整快取和等數量、等 bytes 的等距片段對照。
- 預先指定 RULER 三種長度，kvh、skip 10、各任務 2 題，索引 7、9、11、13、15、17、23、25。只留下實際聊天前綴為 4096–16384 tokens 的題目。核對與原本 skip 2 資料的身分不同。先以 BF16 完整封裝和生成評估，所有判定在 NCHC4 執行。
- 未達 P95、沒有勝過等距、倍率未達 2.5×、失分題數多於一、峰值高於 29 GiB 或單題達 60 秒，均停止。若通過，仍須重新量測後續選列與量化後的真實總 bytes 和品質。兩階段刪除的位置會重疊，不可直接把兩次倍率相乘。

## 為何選這條路

以下依官方論文頁及會議摘要篩選，分開標明主會、Findings 與 workshop。本文沒有重現這些論文的訓練、資料和模型。

| 來源 | 借用的觀察與限制 |
|---|---|
| [Selective Context，EMNLP 2023](https://aclanthology.org/2023.emnlp-main.391/) · [LLMLingua，同屆](https://aclanthology.org/2023.emnlp-main.825/) | 利用可預測性辨識冗餘，或分層分配壓縮預算。P40 只計算一次原文難度，保留原始向量。 |
| [LLMLingua-2，Findings ACL 2024](https://aclanthology.org/2024.findings-acl.57/) · [DAC，ACL 2025](https://aclanthology.org/2025.acl-long.952/) | 分別以蒸餾分類器與動態熵、注意力做任務未知的選擇。額外分類器要計入固定參數，多輪重算也要計入時間。 |
| [500xCompressor，ACL 2025](https://aclanthology.org/2025.acl-long.1219/) · [Gist token 研究，同屆](https://aclanthology.org/2025.acl-long.241/) | 前者的 500× 指提示長度，該設定下保留相對 F1 的 70–74%。後者指出合成回想、邊界和意外資訊會失真。P40 刻意包含多鍵、多值與多問句。 |
| [EHPC，NeurIPS 2025](https://neurips.cc/virtual/2025/poster/115147) · [Speculative Prefill，ICML 2025](https://proceedings.mlr.press/v267/liu25g.html) · [跨模型版本，ICLR 2026 workshop](https://iclr.cc/virtual/2026/10018734) | 以評估頭或小模型預選區塊。壓縮時只有原文，通用評估頭的效果需另驗。最後一篇為 workshop，沒有列成主會論文。 |
| [資訊保留研究，Findings EMNLP 2025](https://aclanthology.org/2025.findings-emnlp.949/) · [Perception Compressor，Findings NAACL 2025](https://aclanthology.org/2025.findings-naacl.229/) | 檢查壓縮內容是否仍支持回答。引導問題只能由來源構造，無法使用未來的題目。 |
| [SAC，ICLR 2026](https://iclr.cc/virtual/2026/poster/10011199) · [COMI，同屆](https://iclr.cc/virtual/2026/poster/10009801) | 原文錨點和分組的概念值得比較。SAC 引入可學習嵌入與雙向注意力，COMI 的邊際收益涉及真實查詢，都不能直接沿用。 |
| [GMSA，ACL 2026](https://aclanthology.org/2026.acl-long.1324/) · [以強化學習縮小記憶與使用差距，同屆](https://aclanthology.org/2026.acl-long.682/) | 群組合併和生成時展開需要預訓練、微調或生成端配合。這裡只有固定的通用權重與原本的生成核心。 |
| [AMR 概念熵，Findings ACL 2026](https://aclanthology.org/2026.findings-acl.590/) · [BRIEF-Pro，同屆](https://aclanthology.org/2026.findings-acl.696/) | 語意單位可減少片段破碎，但建圖與針對查詢的摘要都需要額外條件。 |
