# KV cache 競賽的頂會方法比較

更新於 2026 年 12 月 13 日。以文獻頁連回原始出版或官方議程。這是依賽制篩選的研究清單，尚未窮盡所有年份、會議、別名和附錄。下表的實作建議是本隊要測的變體。各論文的資料、模型、記憶體或準確率定義不同。不能把保留 10% 直接當成最後檔案小十倍，也不能把 LongBench 原始分數寫成競賽 P。

## 必須一起滿足的條件

1. 一次壓縮，不能依賴未來問句、解碼中途再挑下一批列或把原始快取留在外面。
2. 只交付序列化後的物件，允許一般性固定參數。動態矩陣、遮罩、索引、殘差、虛擬向量和碼表全都計費。100 MiB 的固定檔已使用約 96.1 MiB，換大型碼本時要先替換舊資產。
3. 還原時沒有模型權重。輸出為正常 BF16 KV 和可選的每頭遮罩。不能改動生成核心。單題從 prefill 到回答都要在 60 秒內。H100 和 H200 的速度不能當成 RTX 5090 的保證。
4. 先同題對照，再用互斥測試複驗。分開報整批、實際 4096–16384 tokens 子集和各任務。基線為零時不計相對 P，另外看多輪對話的序列相似度和長文的 token F1。

## Eviction 的問題在於如何預估未來的需要

| 文獻與來源 | 決策依據 | 適用性與下一步 |
|---|---|---|
| [H₂O，NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/6ceefa7b15572587b78ecfcebb2827f8-Abstract-Conference.html) · [Scissorhands，同屆](https://proceedings.neurips.cc/paper_files/paper/2023/hash/a452a7c6c463e4ae8fbdc614c6e983e6-Abstract-Conference.html) | 累積注意力或過去高重要性，保留近期位置 | 可做來源查詢的靜態對照。無法跟著每個新解碼 token 更新。長文前段可見較多次，要控制年齡偏差。 |
| [SnapKV，NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/28ab418242603e0f7323e54185d19bde-Abstract-Conference.html) | 末端觀察視窗，依群聚找關鍵位置 | 末端是原文尾端，沒有保證含使用者查詢。與均勻來源重播、模擬查詢並列比較。 |
| [DuoAttention，ICLR 2025](https://openreview.net/forum?id=cFu7ze7xUm) · [RazorAttention，同屆](https://openreview.net/forum?id=tkiZQlL04w) | 區分檢索頭與近端頭 | 只可借用離線分類。整個頭全面保留昂貴。已試過跨層替代失效，需按頭而非整層檢驗。 |
| [CAKE，ICLR 2025](https://openreview.net/forum?id=EQgEMAD4kv) · [SqueezeAttention，同屆](https://openreview.net/forum?id=9HK2rHNAhd) | 跨層配置容量 | 可用，但應以同總 bytes 比較，不能只對齊總列數。既有 P23 單看重播注意力分層未過。 |
| [Ada-KV，NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/a40ff56daab9f4808b1e18350c8a11ce-Abstract-Conference.html) | 每頭非均勻保留量 | 原有每頭 mask 可承載。P33 先固定每頭列數，以免分配和評分同時改變。 |
| [KVzip，NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/f4eaa4b8f2d08edb3f0af990d56134ea-Abstract-Conference.html) | 以重建原文時的注意力選列 | 與未知問句的需求吻合。既有 #71 做過重播與 KVzap 的比較，下一次應換評分目標，並測全長成本。 |
| [KeyDiff，NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/0907335ecf28faf15be54485dbcbe70e-Abstract-Conference.html) · [ManifoldKV，ICML 2026](https://icml.cc/virtual/2026/poster/62526) | K 之間的差異、偏離中心的距離 | 可當無需問句的幾何基線。ManifoldKV 摘要的 RULER 結果是壓掉 20%，與只保留 20% 有很大差別。 |
| [ChunkKV，NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/2987f911151b39cd3a1761e212319e8e-Abstract-Conference.html) · [ClusterAttn，ACL 2025](https://aclanthology.org/2025.acl-long.703/) | 保留連續語意片段或關注的群集 | 有機會保留鍵與值的鄰近關係。應和同列數的分散保留比較。P32 在重做 prefill 前精簡原文，另有不同成本。 |
| [GraphKV，EMNLP 2025](https://aclanthology.org/2025.emnlp-main.1112/) · [R-KV，NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/57e0358aed314784cad14a26e1eba642-Abstract-Conference.html) | 相似度傳播或冗餘感知 | 密集相似圖在 16k 太大。可測有限的鄰居與分段去冗餘，並區分推理生成和來源壓縮。 |
| [Lookahead Q-Cache，EMNLP 2025](https://aclanthology.org/2025.emnlp-main.1732/) · [LookaheadKV，ICLR 2026](https://iclr.cc/virtual/2026/poster/10009483) | 模擬未來查詢或學習預測器 | 可由凍結編碼器產生多種一般用途讀取需求。需另外學習的預測器不能直接移植，不能用真實問題。 |
| [AnDPro，NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/0f29157c7613e137834a607075c55e17-Abstract-Conference.html) | V 投影到原始輸出的方向 | 文中 LongBench 用 3.44% 的容量保留 96.07% 相對表現。模型、查詢和指標不能直接外推。P33 改以目前尚缺的輸出方向計分。 |
| [ReST-KV，ICLR 2026](https://iclr.cc/virtual/2026/poster/10009650) · [CriticalKV，ICML 2026](https://icml.cc/virtual/2026/poster/60913) | 最小化輸出變化，考慮刪除後注意力重新分配及 V 的影響 | P33 直接計算恢復一列後誤差改變，固定核心和每頭預算。尚未套用完整的跨時空平滑及輸出投影。 |
| [DefensiveKV，ICLR 2026](https://iclr.cc/virtual/2026/poster/10007483) | 限制不穩定查詢的最差風險 | 未知問句下光靠平均可能忽略一次性檢索。P33 比較總和與單筆最大改善。 |
| [CapKV，ICML 2026](https://icml.cc/virtual/2026/poster/66558) | 近似對數行列式，利用統計槓桿分數衡量獨立資訊 | 適合測與語意重要性不同的表示覆蓋率。線性高斯假設需要實際生成驗證。 |
| [LU-KV，ICML 2026](https://icml.cc/virtual/2026/poster/65241) · [EntroKV，同屆](https://icml.cc/virtual/2026/poster/60679) | 長期效用和各頭的熵 | 可用來源資料估算變化趨勢，未來查詢效用仍是未知數。另做等位元預算對照。 |
| [REAL，ACL 2026](https://aclanthology.org/2026.acl-long.1811/) · [The Pitfalls of KV Cache Compression，同屆](https://aclanthology.org/2026.acl-long.1926/) | 檢索與推理表現分開分析，多條指令可能受到不均勻的損害 | 優先補多輪資料與多指令的獨立測量。單一平均值不能保證沒有局部損失。 |

## 表示、量化與跨層結構

| 文獻與來源 | 可以借用的機制 | 競賽中的限制 |
|---|---|---|
| [KIVI，ICML 2024](https://proceedings.mlr.press/v235/liu24bz.html) · [KVQuant，NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/028fcbcf85435d39a40c4d61b42c99a4-Abstract-Conference.html) | 分開考慮 K 通道和 V 列，反轉 RoPE 和處理離群值 | 需要同時計入比例尺、極值與尾端高精度。單純 2 bit 對 BF16 的理想倍率為 8×。 |
| [ZipCache，NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/7e57131fdeb815764434b65162c88895-Abstract-Conference.html) · [KVTuner，ICML 2025](https://proceedings.mlr.press/v267/li25dd.html) | 分配不同的列或層精度 | P22 只靠重播權重分級沒過，後續應計算每個增量位元帶來的真實輸出改善。 |
| [CQ，NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/05d6b5b6901fb57d2c287e1d3ce6d63c-Abstract-Conference.html) · [CommVQ，ICML 2025](https://proceedings.mlr.press/v267/li25du.html) | 群組通道和可加性向量碼本 | 有固定碼本容量與建置成本。不要把一個索引的大小當成整個封裝。 |
| [KVTC，ICLR 2026](https://iclr.cc/virtual/2026/poster/10008708) · [TurboQuant，同屆](https://iclr.cc/virtual/2026/poster/10006985) | PCA 配合自適應量化及熵編碼，或旋轉後做座標量化 | 前者與現有技術重疊。後者若需查詢端的偏差校正，只能測可還原為普通 K 的版本。 |
| [GSRQ，ICML 2026](https://icml.cc/virtual/2026/poster/65012) · [NSNQuant，NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3d8ee933c215fbb7b4d1948ff4906299-Abstract-Conference.html) | 將方向與長度分開，分階段編碼殘差及正規化 | 需要把方向碼、長度、分組和尾端一起計費。可測跳過後段殘差時的 K 角度改變。 |
| [MiniCache，NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/fd0705710bf01b88a60a3d479ea341d9-Abstract-Conference.html) · [AQUA-KV，ICML 2025](https://proceedings.mlr.press/v267/shutova25a.html) | 跨層共享方向或預測殘差 | 每頭保留的位置不同，需要處理缺列。既有預測器已利用部分層間資訊，應比實際新增收益。 |
| [Palu，ICLR 2025](https://iclr.cc/virtual/2025/poster/29993) · [ThinK，同屆](https://iclr.cc/virtual/2025/poster/28435) · [xKV，ICML 2026](https://icml.cc/virtual/2026/poster/63436) | 低秩投影、通道裁剪、跨層奇異向量 | 還原時不能依賴原模型投影權重，可用獨立通用基底。動態係數或基底全要計費。 |
| [Lexico，ICML 2025](https://proceedings.mlr.press/v267/kim25ae.html) · [Value-Guided CUR，NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/721b0b930cae88656b0f71a8f6097ee4-Abstract-Conference.html) | 稀疏字典，或以真實行列作分解 | P24、P25、P28 的全長近似沒有守住檢索，若再測應先檢查位置間的相對注意力。 |
| [AsymKV，NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/750b0f9fccafad88e0da366315e03d1a-Abstract-Conference.html) | 相鄰 K 可能得到相近的注意力，V 卻不同 | 分開 K、V 的重建。可測每段多個 V 共用近似 K 的方向，但要保留注意力總量。 |
| [RocketKV，ICML 2025](https://proceedings.mlr.press/v267/behnam25a.html) · [ShadowKV，同屆](https://proceedings.mlr.press/v267/sun25b.html) · [TokenSelect，EMNLP 2025](https://aclanthology.org/2025.emnlp-main.1079/) | 多階段選列或依查詢動態讀回 | 可借預篩與低秩部分，不能在還原後查外部快取、改動解碼或使用未來查詢。 |
| [More Tokens, Lower Precision，Findings EMNLP 2025](https://aclanthology.org/2025.findings-emnlp.429/) · [HqeKV，Findings ACL 2026](https://aclanthology.org/2026.findings-acl.201/) | 聯合選擇保留、量化與精度 | 建議比較保留相同 bytes 時更多低精度列與較少高精度列。須把可變精度的索引成本納入。 |

## 近期實驗順序

- P30 比較修復前後的同一組保留位，P31 直接近似被捨棄的注意力總量。兩者分開做完整量化和生成。
- P32 先移除精確重複的片語，再建立較短的完整前綴。來源不重複時自動略過。僅在有重複的資料上省空間。
- P33 把新研究帶到 eviction 決策。先測 7% 和 11% 保留率，在 64 個來源位置計算每一列能挽回的輸出誤差，於最後 32 個未參與擬合的位置檢查。重要性、整體復原誤差和實際回答分數必須分開。
