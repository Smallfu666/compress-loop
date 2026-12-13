# KV 快取壓縮研究封存

2026 年 12 月 13 日賽後整理。固定版本為 `kvhack-2026-12-13-final`。先看[比賽結果](RESULTS.md)，需要重跑時再到[分支索引](BRANCHES.md)找對應版本。

| 要找的資料 | 入口 |
|---|---|
| 最後三筆官方紀錄、兩組計分差異、未能確認的項目 | [結果與限制](RESULTS.md) |
| C7 的固定程式、參數指紋與實驗條件 | [C7 交接文件](files/out/p1_pca145_c7/README.md) · [compress.py](files/out/p1_pca145_c7/compress.py) |
| P82、P101、P102、P103 比較 | [96 題紀錄](files/kvhack/notes/p108/README.md) · [雙計分驗證](files/kvhack/notes/p108/bridge.py) |
| 兩個舊版的校準對照 | [96 對分數檢查](files/kvhack/notes/p109/compare.py) · [#758 交接](files/kvhack/out/handover_758/README.md) |
| 壓縮路線與失敗紀錄 | [量化和碼率](files/kvhack/notes/codec_rd.md) · [分層量化](files/kvhack/notes/r4s4-tier-fullrank-lowstep.md) · [文獻整理](files/kvhack/notes/kvpress_survey.md) |
| 資料與評測條件 | [bench2](files/kvhack/notes/bench2.md) · [跨組討論](https://github.com/Smallfu666/compress-loop/issues/232) |
| 原始提交與特定檔案版本 | [分支索引](BRANCHES.md) · [版本清單](branches.tsv) · [檔案清單](files.tsv) · [來源對照](sources.tsv) |

## 目錄怎麼讀

封存涵蓋當時的 154 個遠端分支，含原本的 main。原始提交與父提交全部保存在 Git 歷史。主線的執行環境、評測程式和預設解法維持原樣。

- 與各分支共同起點以及原 main 比對後，共有 1,006 個新增或改動的檔案路徑，計 1,065 個路徑與版本組合。完整樹狀內容與刪除紀錄可由各提交還原。
- [files](files/) 放只有一種研究版本的程式與文件。[variants](variants/) 保存 34 個同名路徑下的不同版本，子目錄名稱是 Git blob ID 的前 12 位。內容依原始位元組保存。
- 982 份程式、說明與固定參數清單可直接瀏覽。測試模組附加 `.txt` 以免干擾正式測試探索。其他 83 份既有紀錄由原提交保存，對應的 `archive_path` 為 `-`。沒有從本機新增逐題輸出、權重、帳號或原始日誌。
- `files.tsv` 以原路徑和 Git blob ID 對應代表提交、檔案模式及封存位置。`sources.tsv` 列出每個版本所屬的全部研究分支。Git blob ID 和實驗文件中的 SHA-256 用途不同。
- 封存區供查閱。不同分支可能依賴各自的匯入路徑、工具與資料。重跑時應取出該分支的完整提交，搭配原本的資料版本與固定參數。

## 復原實驗

從完整的 Git 複本根目錄執行。以下範例取出 P82 交叉驗證的程式，不改動目前的工作區。

```bash
ref=zd/p108-bench
sha=$(awk -v ref="$ref" '$1 == ref {print $2}' research/branches.tsv)
test -n "$sha" && git cat-file -e "$sha^{commit}" && git worktree add --detach ../p108-review "$sha"
```

若只需要某一份檔案，從 `files.tsv` 找到 `source_commit` 與 `original_path`，再執行 `git show "$sha:$path"`。原始資料、模型與私有發行附件不在 Git 物件中，請依各版本的交接文件取得。在這份封存中沒有更改既有發行附件。
