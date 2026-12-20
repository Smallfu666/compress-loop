# Qwen3-8B｜KV Cache 壓縮黑客松

**官方榜上成績為 120.2740×，P 97.5163。** 我們保留全部 token 位置，回答總分達到未壓縮模型的 97.52%。賽後以團隊的 P82 編碼器研究上下文差分與殘差修正，在 39 題已用過的公開題目上測得 **307.31×、P 99.44**。這項結果未送件。

模型讀完長文後，會為每個位置留下鍵（K）和值（V），供回答問題時查找。Qwen3-8B 每個位置需要 **144 KiB**，一段 16,384 個 token 的上下文就要 **2.25 GiB**。在還不知道問題的時候，怎麼把快取壓小，又保留日後可能用到的線索？

[官方成績](RESULTS.md) · [比賽方法](kvhack/notes/final-method.md) · [賽後實驗](kvhack/notes/latent_residual/README.md) · [評測環境](kvhack/README.md) · [全隊封存](kvhack/notes/team-archive/README.md)

## 比賽方法｜保留位置，壓縮每個位置的表示

早期實驗讓每層各選 20% 的位置。把各層選中的位置合起來，仍涵蓋原文的 [83.9% 至 100%](kvhack/notes/final-method.md)。各層需要的線索不盡相同。最後上榜的 **C7** 因此保留每個位置，改用主成分分析（PCA）壓縮跨層重複的資訊。

![C7 將 36 層分成兩組，每組的 K、V 各從 18,432 維投影至 1,280、1,024 維。經量化與 rANS 編碼後，官方封包平均每個 token 約 1.20 KiB。](kvhack/notes/figures/c7.svg)

1. **對齊同一位置。** 將 36 層分成兩組，每組 18 層。先移除 K 的旋轉位置編碼（RoPE），再把同一位置跨層的 K、V 各自串接、標準化。
2. **投影到較少的維度。** 用公開文字離線學得的 PCA 基底，每組留下 1,280 個 K 係數和 1,024 個 V 係數。除獨立保存的首位外，每個位置合計 4,608 個係數。
3. **把係數寫進封包。** 以步長 2.2204 量化，再用 rANS 熵編碼，讓常見符號平均少占一些位元。首個位置保留原始 BF16 數值。解碼端做反投影、還原尺度，再把 RoPE 加回 K。

[官方紀錄 #1434](RESULTS.md) 的平均壓縮時間為 **1.042 秒／題**。圖中的 1.20 KiB 由 144 KiB 除以官方倍率換算。解碼後仍會展開完整 KV，推論時的顯存用量和速度不能由封包倍率推算。

[查看編碼器](kvhack/solutions/v17_pca_allpos.py#L332) · [查看解碼器](kvhack/solutions/v17_pca_allpos.py#L385) · [基底、參數與檔案核對](kvhack/notes/final-method.md#基底與版本核對)

## 賽後研究｜同一個 token 出現兩次，該存什麼？

同一個 token 在兩段文字裡可能扮演不同角色。只存一份平均向量會抹掉這些差異。在 [13 題字典實驗](https://github.com/Smallfu666/compress-loop/issues/247#issuecomment-7871508387)中，補回每次出現的差值，P 從 **24.62 提高到 75.00**，代價是封包倍率從 632.45× 降至 303.24×。

後來的 `p82tree` 把兩種差異分開處理。

- **位置之間的差異。** 將相同 token ID 的位置放在一起，按前文排序後兩兩配對。例如兩個位置的向量為 x、y，就改存 `(x + y) / √2` 和 `(x − y) / √2`。相似的部分集中在第一項，第二項保留差異。重複配對後，m 個位置會得到一個共用向量和 m−1 個差分。
- **還原後剩下的誤差。** 沿用團隊 P82 的方法，先量化 K，用解碼端也能取得的 K 預測 V。編碼端模擬還原，算出重建 KV 與原始 KV 的差距，再把量化後的修正量一起傳送。解碼端反轉配對、還原位置並加回修正量。

### 換一種分組，答案改善了多少？

三個版本在[同一批 39 題公開 RULER](https://github.com/Smallfu666/compress-loop/issues/257#issuecomment-7872883435)上使用相同的 P82 固定參數與評測流程。原版不做配對，`p82pair` 要求當前和前一個 token 都相同，`p82tree` 只要求當前 token 相同。

![39 題的 P 與封包倍率。原版 P82 為 91.11、311.24 倍，p82pair 為 94.17、307.23 倍，p82tree 為 99.44、307.31 倍。只有 p82tree 超過 P 95。](kvhack/notes/figures/p82.svg)

相較原版，`p82tree` 有 **4 題進步、34 題持平、1 題退步**。總分從 32.8 提高到 35.8，整批多傳 2,279,166 bytes，約增加 1.28%。排列索引和群組長度已算入封包。

| 同一套 `p82tree` 設定 | 壓縮版／完整模型總分 | P | 封包倍率 |
|---|---:|---:|---:|
| 4K、8K、16K 各 13 題，合計 39 題 | 35.8 / 36 | **99.44** | **307.31×** |
| 其中實際前綴長度在 4,096 至 16,384 的 24 題 | 22.8 / 23 | 99.13 | 306.49× |
| 另一組 4K 開發集 13 題 | 12 / 13 | 92.31 | 320.16× |

**賽後結果僅限用過的公開題目。** 24 題是上述 39 題的子集。另一組開發集低於 P 95，顯示結果會隨題目改變。這套方法未送件，沒有隱藏集成績。

[配對變換](kvhack/solutions/latent_residual.py#L39) · [P82 整合](kvhack/notes/latent_residual/conditional.py) · [逐輪比較與解碼檢查](kvhack/notes/latent_residual/README.md)

## 怎麼讀倍率與 P

依[比賽規則](kvhack/notes/official_rules.md)，先要求 **P ≥ 95**，再比封包倍率。兩者都先對整批加總，再相除。

| 指標 | 計算方式 | 以賽後 39 題為例 |
|---|---|---:|
| 相對表現 P | 100 × 壓縮版總分 ÷ 同題完整模型總分 | 100 × 35.8 ÷ 36 = **99.44** |
| 封包倍率 | 原始 BF16 KV 總 bytes ÷ `torch.save` 封包總 bytes | 55,442,276,352 ÷ 180,410,372 = **307.31×** |
| 整批另計一次固定參數 | 分母再加一份 86,716,109 bytes 的參數檔 | 55,442,276,352 ÷ 267,126,481 = **207.55×** |

P 衡量相對於完整模型的得分，完整模型零分的題目也保留。團隊用[本地評測程式](kvhack/harness.py)先壓縮上下文，還原後才輸入問題，與[未壓縮基準](kvhack/solutions/identity.py)逐題配對。官方和公開測試的題目不同，兩組 P 無法直接換算。

## 為什麼沒有選擇更高倍率？

我們也試過用前兩層預測下一層，再用低秩殘差補回誤差。以下實驗都能大幅縮減封包，但回答品質離門檻很遠。

| 賽後方法 | 公開題目 | 封包倍率 | P |
|---|---|---:|---:|
| [前兩層預測與 SVD 殘差](kvhack/notes/palu_ar2/README.md) | 4K，26 題 | 492.92× | 22.84 |
| [共用 KV 與前兩層預測](kvhack/notes/context_ar2/README.md) | 4K 至 16K，39 題 | 530.32× | 35.23 |
| [逐層還原與量化回授](kvhack/notes/closed_loop/README.md) | 4K 至 16K，39 題 | 461.59× | 5.83 |

第一組把封包大小固定在 492.92×，直接 SVD、前一層預測、前兩層預測分別得到 P 18.79、20.91、22.84。多看一層帶來的改善有限。後續研究轉向比較同一個 token 在不同上下文裡的差異。

## 查閱與重現

| 想查的內容 | 入口與所需資料 |
|---|---|
| 官方結果與交叉驗證 | [最後三筆官方紀錄](RESULTS.md) · [96 題對照](kvhack/notes/p108/README.md) · [評測互審](https://github.com/Smallfu666/compress-loop/issues/232) |
| C7 全位置 PCA | [演算法與基底重建](kvhack/notes/final-method.md) · [GPU 環境與資料格式](kvhack/README.md)。需另備 Qwen3-8B、評測資料與固定參數。 |
| `p82tree` 賽後實驗 | [指令與版本](kvhack/notes/latent_residual/README.md#重現通過門檻的設定) · [驅動程式](kvhack/notes/latent_residual/run.py)。另需未納入 Git 的 P82 309× 原版 `compress.py` 和 `assets.pt`，程式會檢查兩個檔案的 SHA-256。 |
| 全隊研究歷程 | [研究日誌](kvhack/notes/log.md) · [早期送件](kvhack/notes/submissions.md) · [Palu 四頭分組](kvhack/notes/palu_grouped/README.md) · [已結案實驗](https://github.com/Smallfu666/compress-loop/issues?q=is%3Aissue+is%3Aclosed) |
| 歷史版本 | [研究結案快照](https://github.com/Smallfu666/compress-loop/tree/archive/final-2026-12-20) · [156 個原始分支的索引與還原方式](kvhack/notes/team-archive/README.md) |

三人團隊於 2026 年 12 月 11 至 13 日參賽，12 月 20 日完成賽後研究。此處保留程式、方法與評測紀錄。

<details>
<summary>早期練習題與協作工具</summary>

根目錄的 CPU 環境和 `./x` 指令供[早期練習題](task/TASK.md)使用。黑客松的程式與評測都在 [kvhack/](kvhack/)。

[原始說明](https://github.com/Smallfu666/compress-loop/blob/2d50ba3aa00216b6bf54a562a64dea98a82902c5/README.md) · [團隊分工](kvhack/SHARING.md) · [協作規則](AGENTS.md) · [技能索引](.agents/skills/INDEX.json) · [GPU 工具](.agents/skills/nano4/SKILL.md)

</details>
