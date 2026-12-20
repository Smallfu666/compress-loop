# C7｜全位置跨層 PCA

[回到成果首頁](../../README.md) · [官方成績與交叉驗證](../../RESULTS.md) · [編解碼器](../solutions/v17_pca_allpos.py)

團隊的榜上版本 **#1434** 達到 **120.2740×、P 97.5163**，平均保留比例為 1.0000。版本對應依據為[團隊交接紀錄](https://github.com/Smallfu666/compress-loop/issues/16#issuecomment-7675273510)及 [C7 檔案紀錄](../../out/p1_pca145_c7/README.md)。官方紀錄提供評分，未提供上傳檔的雜湊。

## 從快取到封包

![每組 18 層分別壓縮 K、V，再量化與熵編碼。](figures/c7.svg)

對單一位置，原始 BF16 用量為 `36 層 × 8 個 KV 頭 × 128 維 × 2（K、V）× 2 bytes = 147,456 bytes`。首位是注意力容易集中的位置（attention sink），用原始 BF16 保存。其餘位置走相同流程，沒有選點、遮罩或淘汰。

1. **分塊與對齊。** 將第 0–17 和第 18–35 層分開處理。先對 K 移除旋轉位置編碼，V 維持原狀。每個區塊將同一位置的 18 層、8 個頭、128 個維度串成 18,432 維的向量，K、V 分別處理。
2. **投影。** 以各層、各頭的固定偏移與均方根尺度標準化，再扣除擬合均值。將兩個向量分別投影到 K 的 1,280 個主成分與 V 的 1,024 個主成分。每個位置共留下 `2 × (1,280 + 1,024) = 4,608` 個係數。
3. **量化與編碼。** C7 預設的 K、V 步長都是 2.2204。係數除以步長後四捨五入。全零欄只需記錄模式，絕對值超過 127 的欄拆成高位和 6-bit 低位，整數串流用 rANS 編碼。封包包含序列長度、步長、欄模式、熵編碼資料和首位 KV。
4. **解碼。** 從封包還原整數，乘回步長，使用同一份基底反投影，再還原尺度與偏移。各位置的 K 重新套用 RoPE，和 V 一起轉回 BF16。最後將首位放回，輸出全長 36 層 KV。

以標準化後的一列向量 `z`、基底矩陣 `U` 與量化步長 `f` 表示，核心運算是 `q = round((z U) / f)` 和 `ẑ = (f q) Uᵀ`。降維和量化都有損失，rANS 則能無損還原量化後的整數。這也解釋了為什麼保留全部位置，P 仍可能低於 100。

### 基底如何取得

[擬合程式](../tools/p1_fit.py)從 WikiText-103 訓練集、FineWeb-Edu 和 UltraChat 200K 取公開文字，未使用 RULER、LongBench 或 MRCR。離線累積每個區塊的共變異矩陣，做特徵分解並取前幾個主成分。基底以 INT8 儲存，每個主成分另存一個 FP32 縮放值。

[同一組 13 題 16K 測試](../../out/p1_pca145_c4/README.md)說明了維度與量化步長的取捨。K 固定 1,280 維、步長固定 1.7764 時，把 V 從 768 維提高到 1,024 維，倍率從 123.00× 降至 111.17×，P 從 91.54 提升至 99.23。C7 沿用較寬的 V 基底，再把步長調到 2.2204。

## 比賽期間的其他對照

以下為公開樣本上的本地實驗。分帶版本給不同位置不同精度，與全位置均勻量化的 C7 分開記錄。每個長度各取 13 題 RULER，`skip=8`，完整模型得 13 分。

| 名義長度 | 設定 | 得分 | 封包倍率 |
|---|---|---:|---:|
| 4K | 均勻步長 3.1036 | 12.00 / 13 | 148.04× |
| 8K | 高精度 25%，其餘 K/V 秩 512/256，步長 3.0 | 10.22 / 13 | 224.70× |
| 16K | 高精度 25%，其餘 K/V 秩 128/64，步長 6.0 | 10.00 / 13 | 382.98× |
| 16K | 全位置均勻量化 C8，步長 2.5362 | 11.90 / 13 | 138.51× |
| 16K | [S4 全秩 1,280/1,024，低精度區步長 8.0](r4s4-tier-fullrank-lowstep.md) | 11.80 / 13 | 286.6× |

- **按層淘汰位置。** 早期 ref20 在每層保留 20% 時，各層選中位置的聯集涵蓋 83.9% 至 100% 的 token。若要求每層共用同一份保留清單，能整個刪掉的位置很少。
- **調整秩或步長。** 在約 205–213× 的 16K 對照中，截低秩得 9.15 分，加粗步長得 10.80 分。保留完整秩並加粗步長，能讓小係數變成零，同時保留分散在不同維度的大係數。
- **按上下文選擇編碼器。** [路由版](../solutions/v18_route.py)在長度超過 12,000 且包含較多 UUID 或長數字時使用均勻量化，其他長文走分帶量化。79 題本地測得 216.15×，未送件。該批題目缺少 8K 和 MRCR，詳見[交接說明](https://github.com/Smallfu666/compress-loop/issues/16#issuecomment-7675273510)。

最後兩筆官方紀錄 #1490 與 #1491 都是 286.8305×、P 71.5848。即使倍率與 S4 的 16K 對照相近，也無法據此認定送件版本或兩次使用同一檔案。詳見[正式紀錄](../../RESULTS.md)、[早期送件](submissions.md)與[歷史成績對照](p108/README.md#官方歷史對照)。

[原始研究筆記](https://github.com/Smallfu666/compress-loop/blob/95d43ec48c3170c18fa1db5ab0f61ab2a4e669f7/kvhack/notes/final-method.md)保留當時的參數搜尋與判斷。舊表曾把部分 P 值列在倍率欄，引用成績請以核對過的正式紀錄為準。

## 基底與版本核對

| 用途 | 檔案與辨識方式 |
|---|---|
| C7 編解碼器 | [v17_pca_allpos.py](../solutions/v17_pca_allpos.py) 與[歷史 C7 程式](https://github.com/Smallfu666/compress-loop/blob/c446b216efba59892471cffa7590ba42b59859a2/out/p1_pca145_c7/compress.py)逐位元組相同。雜湊見 [C7 清單](../../out/p1_pca145_c7/SHA256SUMS)。 |
| C7 的固定參數 | [C7 文件](../../out/p1_pca145_c7/README.md)指定沿用 [C4 基底](../../out/p1_pca145_c4/SHA256SUMS)，85,845,737 bytes，SHA-256 開頭為 `49b9dc11`。未隨 Git 收錄。 |
| 其他實驗的擴充參數 | [P1-H 發行檔](https://github.com/Smallfu666/compress-loop/releases/tag/p1-h-assets-20261213)包含 C4 基底及 KVzap 評分器，90,565,941 bytes，SHA-256 開頭為 `f1ced1ca`。部分賽後研究指定使用此檔。 |

從完整 clone 的根目錄可直接比對程式，無需模型或 GPU。兩行輸出應具有相同的 SHA-256。

```sh
shasum -a 256 kvhack/solutions/v17_pca_allpos.py
cat out/p1_pca145_c7/SHA256SUMS
```

### 重新擬合同規格基底

目前的 `main` 保留了擬合程式，但它匯入的 `p1_pca.py` 和 `tcoder.py` 在歷史版本中。以下從同一個[完整快照](https://github.com/Smallfu666/compress-loop/tree/c446b216efba59892471cffa7590ba42b59859a2)取出三個檔案，不用切換目前的分支。需先準備[相容的 GPU 環境](../README.md)、模型和公開語料，並確保 GPU 至少有 22 GiB 可用顯存。

```sh
src=c446b216efba59892471cffa7590ba42b59859a2
fit_dir=$(mktemp -d)
git archive "$src" kvhack/tools/p1_fit.py kvhack/solutions/p1_pca.py kvhack/solutions/tcoder.py | tar -x -C "$fit_dir"
python "$fit_dir/kvhack/tools/p1_fit.py" fit --rk 1280 --rv 1024 --assets "$fit_dir/assets.pt"
```

重新擬合可取得相同維度的基底。擬合環境、張量與序列化結果均可能不同，無法據此宣稱逐位元組重現官方送件。若要在本地對照，指定 `KVH_PCA_ASSETS` 指向基底，依[評測說明](../README.md)在相同模型版本、資料和題序下比較 `identity.py` 和 `v17_pca_allpos.py`。
