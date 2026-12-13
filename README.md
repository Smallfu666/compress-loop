# compress-loop

三人自由探索同一個目標：Qwen3-8B KV cache compression。正式題目以 [kvhack/](kvhack/) 為研究入口，舊的 CPU practice judge 暫停使用。

## 最終結果（2026-12-13 比賽結束）

官方唯一過線的版本是 **#1434：120.2740×、P 97.5163**——全位置 PCA，不丟任何 token。

- [最終方法與全部數字](kvhack/notes/final-method.md)
- [官方成績與交叉驗證](RESULTS.md)
- 程式：[`solutions/v17_pca_allpos.py`](kvhack/solutions/v17_pca_allpos.py)（#1434）、
  [`solutions/v18_route.py`](kvhack/solutions/v18_route.py)（整題路由，已量測未送出）

## 開始研究

```bash
git clone https://github.com/Smallfu666/compress-loop.git
cd compress-loop
git switch -c research/<who>/<idea>
cd kvhack
```

使用自己的 GPU 環境；先看 [kvhack README](kvhack/README.md)。不要用根目錄的 CPU PyTorch lockfile 安裝正式題目的環境。

- 先讀既有實驗： [research log](kvhack/notes/log.md)、[submission history](kvhack/notes/submissions.md)。
- 從 `solutions/v5.py` 或其他已知候選方案開始，使用同一份 harness、相同的 dev items 與 identity baseline。
- 壓縮時尚未看到 question：harness 預設為 question-agnostic；舊模式僅供診斷。
- 做過的實驗不重做，成功和失敗都寫在 GitHub issue；做法見 [kvhack/SHARING.md](kvhack/SHARING.md)。
- 三個人都可以提交到榜上，Agent 不行；提交前先在「Leaderboard submissions」issue 留言。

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
