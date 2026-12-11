# compress-loop

三人自由探索同一個目標：Qwen3-8B KV cache compression。正式題目以 [kvhack/](kvhack/) 為研究入口，舊的 CPU practice judge 暫停使用。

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
- 共享成功與失敗證據：候選 commit/config、資料切分、P、ratio、max latency、GPU；每個實驗一份獨立 note。
- 正式提交由人協調；不要讓各 Agent 自動消耗共享提交額度。

## 去哪裡看？

| 需求 | 入口 |
|---|---|
| 正式題目本地研究 | [kvhack/README.md](kvhack/README.md) |
| 已有假說、實驗 | [kvhack/notes/](kvhack/notes/) |
| 評分器 | [kvhack/harness.py](kvhack/harness.py) |
| 壓縮實作 | [kvhack/solutions/](kvhack/solutions/) |
| Agent 規則 | [AGENTS.md](AGENTS.md) |
| 專業知識 | [Skills index](.agents/skills/INDEX.json)、`./x skills <keywords>` |
| nano4 資源設定 | [nano4 skill](.agents/skills/nano4/SKILL.md) |
| 舊練習題 | [task/TASK.md](task/TASK.md)、[原 Quickstart](https://github.com/Smallfu666/compress-loop/blob/2d50ba3aa00216b6bf54a562a64dea98a82902c5/README.md) |

## 協作

每人一個 clone；研究使用獨立 branch/worktree。日常探索不必每次開 PR。需要共享實作、重要發現或修改共用 harness、工具、依賴、規則時，開小 PR 供隊友 review。不要直接 push main、force-push 或改別人的 branch。

`./x eval` / `./x land` / `./x board` 仍是 **practice-only**；不要拿練習題分數當正式成績。GPU wrapper 與 skills 保留為工具箱。沒有新增 CI 或 Scheduler。
