# compress-loop

三人團隊在 Qwen3-8B 上做的 KV cache 壓縮研究。正式題目以 [kvhack/](kvhack/) 為入口，舊的 CPU practice judge 已暫停使用。

## 最終結果（2026-12-13 比賽結束）

團隊最終榜上版本為 **#1434，120.2740×、P 97.5163**。使用全位置 PCA，保留每個 token。

- [最終方法與全部數字](kvhack/notes/final-method.md)
- [官方成績與交叉驗證](RESULTS.md)
- 程式：[`solutions/v17_pca_allpos.py`](kvhack/solutions/v17_pca_allpos.py)（#1434）、
  [`solutions/v18_route.py`](kvhack/solutions/v18_route.py)（整題路由，已量測未送出）

## 賽後研究與全隊封存

- [逐層還原後預測下一層 KV](kvhack/notes/closed_loop/README.md)在相同 39 題測得 **461.59×、P 5.83**。相較下列共用 KV 版本，傳輸量增加且得分下降。未送件。
- [重複上下文共用 KV 與兩層預測](kvhack/notes/context_ar2/README.md)在 39 題公開 RULER 4K、8K、16K 確認集測得 **530.32×、P 35.23**，計入一次固定參數後為 284.16×。未達 P 95，沒有送件。
- [兩層預測與 SVD 殘差實驗](kvhack/notes/palu_ar2/README.md)在 26 題公開 RULER 4K 測得 **492.92×、P 22.84**，未達 P 95，沒有送件。計入一次固定參數後，這批題目的倍率為 154.26×。
- [分支索引與還原方式](kvhack/notes/team-archive/README.md)涵蓋賽後實驗前全部 156 個分支的歷史，包含先前未合併的研究。可直接依提交 ID 查閱當時的原始檔。

## 重現研究

```bash
git clone https://github.com/Smallfu666/compress-loop.git
cd compress-loop
git switch -c research/<who>/<idea>
cd kvhack
```

使用自己的 GPU 環境；先看 [kvhack README](kvhack/README.md)。不要用根目錄的 CPU PyTorch lockfile 安裝正式題目的環境。

- 先讀既有實驗： [research log](kvhack/notes/log.md)、[submission history](kvhack/notes/submissions.md)。
- 先以 `solutions/identity.py` 取得同一模型的基準，再用同一份 harness 和完全相同的題目評估候選方案。
- 壓縮時尚未看到 question：harness 預設為 question-agnostic；舊模式僅供診斷。
- 做過的實驗不重做，成功和失敗都寫在 GitHub issue；做法見 [kvhack/SHARING.md](kvhack/SHARING.md)。
- 比賽已結束。歷史送件及其限制見 [SHARING.md](kvhack/SHARING.md)。

## 去哪裡看？

| 需求 | 入口 |
|---|---|
| 正式題目本地研究 | [kvhack/README.md](kvhack/README.md) |
| 誰在試什麼、已有結果 | GitHub issues（[怎麼用](kvhack/SHARING.md)） |
| 早期研究紀錄 | [kvhack/notes/](kvhack/notes/) |
| 評分器 | [kvhack/harness.py](kvhack/harness.py) |
| 壓縮實作 | [kvhack/solutions/](kvhack/solutions/) |
| Agent 規則 | [AGENTS.md](AGENTS.md) |
| 專業知識 | [Skills index](.agents/skills/INDEX.json)、`./x skills <keywords>` |
| nano4 資源設定 | [nano4 skill](.agents/skills/nano4/SKILL.md) |
| 舊練習題 | [task/TASK.md](task/TASK.md)、[原 Quickstart](https://github.com/Smallfu666/compress-loop/blob/2d50ba3aa00216b6bf54a562a64dea98a82902c5/README.md) |

## 協作

每人一個 clone；研究使用獨立 branch/worktree。日常探索不必每次開 PR。需要共享實作、重要發現或修改共用 harness、工具、依賴、規則時，開小 PR 供隊友 review。不要直接 push main、force-push 或改別人的 branch。

`./x eval` / `./x land` / `./x board` 仍是 **practice-only**；不要拿練習題分數當正式成績。GPU wrapper 與 skills 保留為工具箱。沒有新增 CI 或 Scheduler。
