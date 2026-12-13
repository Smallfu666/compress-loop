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

## 補查 eviction、語意保留與系統會議

12 月 13 日加查。下列判斷依據會議論文集或官方議程摘要。部分完整方法要求持續更新、訓練模型或存放額外資料，因此表中列出的可測變體與原論文分開。沒有核實完整論文的實驗細節時，不採用其倍率來估算競賽分數。

| 研究 | 論文的機制 | 本賽制下的用途或限制 |
|---|---|---|
| [EpiCache，ICML 2026](https://icml.cc/virtual/2026/poster/65405) · [ShotKV，同屆](https://icml.cc/virtual/2026/poster/66656) | 按話題分段，或成組保留範例的語意結構 | [P37](https://github.com/Smallfu666/compress-loop/issues/139) 比較固定分段與按語意切分，先保障每段最低列數。沒有假設原文自帶範例標記或已知未來問題。 |
| [ProtoKV，ICLR 2026](https://iclr.cc/virtual/2026/poster/10007780) | 區分受位置影響的鍵與局部偏離的語意錨點，建立原型後分群 | P37 改看相鄰區塊的表徵變化，只決定邊界，避免讓替代向量抹去數字和名字的差異。 |
| [BeaconKV，ICML 2026](https://icml.cc/virtual/2026/poster/62942) · [InfiniPot，EMNLP 2024](https://aclanthology.org/2024.emnlp-main.897/) | 用代表性查詢估計重新讀取，或在持續壓縮下辨識有用的新資訊 | 只從原文建立短提示，與完整重播、只看末尾及純 KVzap 同題比較。要另留沒有用來構造提示的段落測試。 |
| [NACL，ACL 2024](https://aclanthology.org/2024.acl-long.428/) | 代理 token 與隨機保留，降低單一注意力統計的偏差 | 可當分段保障的等量隨機對照。要固定種子，並報不同種子的結果。 |
| [HeadKV，ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/f649556471416b35e60ae0de7c1e3619-Abstract-Conference.html) · [RLKV，ICML 2026](https://icml.cc/virtual/2026/poster/62599) | 由檢索、推理或生成結果測每個頭的重要性 | 可用獨立的公開校準文字訓練輕量配額表。生成控制頭和檢索頭可能不同，不能只校準單鍵查找。 |
| [LAVa，Findings EMNLP 2025](https://aclanthology.org/2025.findings-emnlp.737/) · [OBCache，ICML 2026](https://icml.cc/virtual/2026/poster/62607) | 以注意力輸出的影響來配置預算，或估計單獨剪 K、V 與成對剪枝的擾動 | 先區分 #71 已用的投影 V、#135 從稀疏核心補回一列和從完整模型去掉一列。多列一起移除時各自的收益不一定可相加。 |
| [Tactic，ICLR 2026](https://iclr.cc/virtual/2026/poster/10006989) · [HARD-KV，ICML 2026](https://icml.cc/virtual/2026/poster/64774) | 以總注意力覆蓋率決定數量，校準不同頭的分數尺度 | 可在壓縮時一次性估計，若跨頭重分配需加入固定總量對照。還原後不能針對新查詢升降級。 |
| [鍵的 L2 範數，EMNLP 2024](https://aclanthology.org/2024.emnlp-main.1027/) | 在所測模型上，小範數鍵有較高注意力的傾向 | Qwen3 使用 QK normalization。應先檢查其分辨能力，直接按範數選列的外推風險高。 |
| [TRIM-KV，ICLR 2026](https://iclr.cc/virtual/2026/poster/10007269) · [ForesightKV，ICML 2026](https://icml.cc/virtual/2026/poster/60486) | 學習每個頭的記憶衰減，或蒸餾未來注意力並以生成損失改善決策 | 只能在獨立資料訓練，線上不能見到未來。#136 是單份文件的遮罩梯度，五份資料只改善三份，峰值 30.78 GiB，不能當成這兩篇論文的驗證。 |
| [CaM，ICML 2024](https://proceedings.mlr.press/v235/zhang24n.html) · [D₂O，ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/d862f7f5445255090de13b825b880d59-Abstract-Conference.html) · [KeepKV，AAAI 2026](https://ojs.aaai.org/index.php/AAAI/article/view/40611) | 將被丟棄的資訊合併進存活列，或記錄合併次數以補償注意力 | #134 已有相似列合併。無法新增 attention bias 介面。#132 把重數寫入封裝並展開等價副本，第二組 P94.44，未達標。 |
| [IndexMem，ICML 2026](https://icml.cc/virtual/2026/poster/63943) · [RESA，ICLR 2026](https://iclr.cc/virtual/2026/poster/10007738) | 將捨棄列的資訊保存在可更新的記憶，或把低秩先驗融入稀疏輸出 | 這裡必須將補償寫成一般 K、V。不能在解碼步驟額外呼叫記憶模組。 |
| [FreqKV，ICLR 2026](https://iclr.cc/virtual/2026/poster/10006748) · [Layer-Condensed KV，ACL 2024](https://aclanthology.org/2024.acl-long.602/) | 頻域壓縮或只產生部分層的快取 | 頻域近似可能丟掉短暫的關鍵字，需看多鍵檢索。直接改各層的讀取架構不符合還原介面。 |
| [PatternKV，ICML 2026](https://icml.cc/virtual/2026/poster/61551) · [DecoQuant，ACL 2024](https://aclanthology.org/2024.acl-long.133/) · [Kitty，MLSys 2026](https://proceedings.mlsys.org/paper_files/paper/2026/hash/e4d8d1b5120be349d3fff8878650cf45-Abstract-Conference.html) | 對齊原型再量化殘差、分離小張量離群值或動態增加敏感通道精度 | 若只編少量保留列，每個頭的動態表或高精度通道索引可能太貴。應連表格一起比較實際 bytes，另計離群通道的誤差。 |
| [FlexiCache，MLSys 2026](https://proceedings.mlsys.org/paper_files/paper/2026/hash/94bcb01789fccf15afe2764d8fe0f40e-Abstract-Conference.html) · [RaBitQCache，ICML 2026](https://icml.cc/virtual/2026/poster/60504) | 按時間穩定性辨別各頭，或用旋轉二元量化做快速檢索 | 可移植穩定性量測或低成本估分。後續依查詢載入完整 KV 的部分不能使用。 |
| [IceCache，ICLR 2026](https://iclr.cc/virtual/2026/poster/10006569) · [OPKV，MLSys 2026](https://proceedings.mlsys.org/paper_files/paper/2026/hash/71381211d0abef73ed1887b83c4547b1-Abstract-Conference.html) · [ECHO，OSDI 2026](https://www.usenix.org/conference/osdi26/presentation/liu-guangda) · [DirectKV，同屆](https://www.usenix.org/conference/osdi26/presentation/luo) | 主機記憶體卸載、分頁、重新讀入和預取 | 比賽將壓縮程序關閉後再還原。外部完整資料不能留存，節省的 GPU 記憶體不能當作序列化倍率。 |
| [CacheSlide，FAST 2026](https://www.usenix.org/conference/fast26/presentation/liu-yang) · [DroidSpeak，NSDI 2026](https://www.usenix.org/conference/nsdi26/presentation/liu-yuhan) | 跨位置或跨微調模型的快取重用 | 本賽制不能跨題共用文件資訊。#133 的單文件完全重複刪除也只有少數題目受益。 |
| [長文壓縮比較，Findings EMNLP 2024](https://aclanthology.org/2024.findings-emnlp.266/) · [系統效率比較，MLSys 2025](https://proceedings.mlsys.org/paper_files/paper/2025/hash/26289c647c6828e862e271ca3c490486-Abstract-Conference.html) | 跨任務評量及實際服務成本 | #138 單獨揭露完整模型分母、失分題數和輔助分數。正式 P 與本地代理測試分列，單件最慢時間和記憶體也要回報。 |

### 目前證據的限制

兩輪公開測試裡，完整模型在多輪和長文分組的標準子字串得分均為零。第一輪高 P 不足以支持新候選，例子是 [#131](https://github.com/Smallfu666/compress-loop/issues/131) 保留 17% 的修復版，兩組 P109.09、P100，正式 #1110 為 83.13×、P89.76。下一輪優先補上這些分組，另看所有候選是否保住原本已答對的題目。上列會議清單沒有涵蓋所有年份及 workshop，系統會議按相關題名與摘要篩選。
