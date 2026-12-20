# compress-loop

三人團隊的 Qwen3-8B KV cache 壓縮研究。比賽於 2026 年 12 月 13 日結束，賽後研究於 12 月 20 日結案。此處保留程式、評測方法和實驗紀錄。

## 結果

| 評測範圍 | 版本 | 壓縮倍率 | P |
|---|---|---:|---:|
| **官方榜上成績** | [#1434 全位置 PCA](kvhack/notes/final-method.md) | **120.2740×** | **97.5163** |
| 公開 RULER 39 題，4K、8K、16K 各 13 題 | [`p82tree` 上下文殘差](kvhack/notes/latent_residual/README.md) | 307.31× | 99.44 |
| 上述 39 題中，實際長度為 4,096 至 16,384 的 24 題 | 同一設定 | 306.49× | 99.13 |
| 另組 13 題開發集 | 同一設定 | 320.16× | 92.31 |

**只有第一列是官方成績。** 賽後實驗使用先前看過的公開題目，未送件，也未在隱藏集驗證。P 為候選總分除以同題完整模型總分再乘 100。封包倍率按整批原始 BF16 KV 與序列化封包的總位元組數計算。若將 86,716,109 bytes 的固定參數計入一次，39 題的倍率為 **207.55×**。

## 從哪裡開始

- **官方版本**　[#1434 程式](kvhack/solutions/v17_pca_allpos.py)以 PCA 壓縮每個位置，保留全部 token。[成績紀錄](RESULTS.md)列出最後三次送件與交叉驗證。[路由版](kvhack/solutions/v18_route.py)只做過本地評測。
- **賽後版本**　[`p82tree` 的方法與重現步驟](kvhack/notes/latent_residual/README.md)說明如何配對同一 token 的不同上下文、用量化後的 K 預測 V，再補回殘差。[程式](kvhack/notes/latent_residual/conditional.py)需要另備 P82 309× 的 `compress.py` 和 `assets.pt`，兩者均未收錄在 Git。
- **歷史版本**　[全隊分支索引與還原方式](kvhack/notes/team-archive/README.md)記錄 156 個原始分支的提交 ID。[研究日誌](kvhack/notes/log.md)、[歷次送件](kvhack/notes/submissions.md)與[已結案的實驗](https://github.com/Smallfu666/compress-loop/issues?q=is%3Aissue+is%3Aclosed)保留各輪判斷依據。

## 其他賽後實驗

| 方法 | 公開樣本 | 封包倍率 | P |
|---|---|---:|---:|
| [兩層預測與 SVD 殘差](kvhack/notes/palu_ar2/README.md) | 26 題，4K | 492.92× | 22.84 |
| [共用 KV 與兩層預測](kvhack/notes/context_ar2/README.md) | 39 題，4K 至 16K | 530.32× | 35.23 |
| [逐層還原與量化回授](kvhack/notes/closed_loop/README.md) | 同上 | 461.59× | 5.83 |

這三組均未達 P 95。另有 [Palu 四頭分組實作](kvhack/notes/palu_grouped/README.md)及[殘差編碼各輪比較](kvhack/notes/latent_residual/README.md)。

## 重現與工具

[GPU 環境說明](kvhack/README.md)涵蓋模型、資料及依賴。評估時先以 [identity](kvhack/solutions/identity.py) 取得完整模型基準，再以相同題目與 [harness](kvhack/harness.py) 測試[候選方案](kvhack/solutions/)。壓縮時只提供上下文，解碼後才輸入問題。

根目錄的 CPU 環境與 `./x` 指令僅供[早期練習題](task/TASK.md)使用。舊流程與工具見[原始說明](https://github.com/Smallfu666/compress-loop/blob/2d50ba3aa00216b6bf54a562a64dea98a82902c5/README.md)、[團隊分工](kvhack/SHARING.md)、[協作規則](AGENTS.md)、[技能索引](.agents/skills/INDEX.json)和 [GPU 工具](.agents/skills/nano4/SKILL.md)。
