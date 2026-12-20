# 全隊研究封存

[refs.tsv](refs.tsv) 是 2026 年 12 月 19 日整理分支前的快照，記錄當時全部 156 個分支和 3 個標籤的完整 Git 物件 ID。原本的 `main` 為 [3f39d4c](https://github.com/Smallfu666/compress-loop/commit/3f39d4c0beeeeb2d3f33f803ea28085b23c07923)。

12 月 20 日研究結案。最後一輪的[實驗程式](https://github.com/Smallfu666/compress-loop/tree/9f595ae936a1508a9a2bcfca744211c8540783e4)與[配對結果](../latent_residual/README.md)已整合至 `main`。12 月 19 日的封存標籤保留原有指向。重現最後一輪需要 Git 以外的 P82 固定檔案。

| 內容 | 入口 |
|---|---|
| 正式比賽與交叉驗證 | [RESULTS.md](../../../RESULTS.md) |
| 最終方法、量化和失敗紀錄 | [final-method.md](../final-method.md) |
| 研究與壓縮比較 | [#224](https://github.com/Smallfu666/compress-loop/issues/224) |
| 評測分組與計分差異 | [#232](https://github.com/Smallfu666/compress-loop/issues/232) |
| 先前兩輪審查與整合範圍 | [#236](https://github.com/Smallfu666/compress-loop/pull/236) |
| 賽後雙層預測實驗 | [#237](https://github.com/Smallfu666/compress-loop/issues/237) |
| 共用 KV、逐層回授與四頭分組 | [#239](../context_ar2/README.md) · [#241](../closed_loop/README.md) · [#245](../palu_grouped/README.md) |
| 上下文殘差與獨立解碼 | [#257](https://github.com/Smallfu666/compress-loop/issues/257) · [實驗紀錄](../latent_residual/README.md) |

原有分支共可達 728 個提交。原先的 `main` 已包含其中 692 個。其餘 36 個由 `search/ds-lead` 與 `search/ds-r1b` 兩個端點帶入。封存合併只接上這兩條歷史，保留 #236 已審查的工作樹。舊候選、重複的送件目錄和研究工具可以從各自版本讀取。實驗外部權重、已刪除的本機暫存、叢集資料及未提交的檔案不在 Git 備份範圍內。

## 查閱與還原

在完整 clone 的根目錄執行。此例只讀取舊版本。將分支名稱改成表中任何一個分支即可。

```sh
name=search/ds-r1b
oid=$(awk -F '\t' -v ref="refs/heads/$name" '$1 == ref {print $2}' kvhack/notes/team-archive/refs.tsv)
test -n "$oid" && git show --stat "$oid"
```

如需在本機繼續研究，可用 `git switch -c "restore/$name" "$oid"` 建立新分支。原始三個標籤保留，固定封存標籤為 `archive/team-2026-12-19`。以下檢查所有舊分支是否都可由封存標籤還原。

```sh
awk -F '\t' '$1 ~ /^refs\/heads\// {print $2}' kvhack/notes/team-archive/refs.tsv |
while read -r oid; do
    git merge-base --is-ancestor "$oid" archive/team-2026-12-19 || exit 1
done
```
