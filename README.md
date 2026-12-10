# compress-loop

三人共用一個 repo，讓各自的 Agent 自由探索同一個優化目標。GitHub 共享實驗成果，不固定分工、不需要中央 Scheduler。

**先看 [題目與評分規則](task/TASK.md)。** 目前 repo 仍使用練習題；正式規則公布後由隊伍更新 task 與 baseline。

## Quick start

每人一個獨立 clone。需要 Git、Python 3.12/3.13、[uv](https://docs.astral.sh/uv/)。

```bash
git clone https://github.com/Smallfu666/compress-loop.git
cd compress-loop
./x setup --who alice
./x check
./x board
```

將 `alice` 換成自己的唯一短名（2–12 個小寫英文字母或數字）。Setup 會設定 repo 的 Git hooks 並依 lockfile 安裝依賴；首次安裝與測試需要網路及模型下載時間。

用 Claude Code、Codex 或其他 Agent 在自己的 clone 開工，給它 [AGENTS.md](AGENTS.md) 與 [loop skill](.agents/skills/loop/SKILL.md)。先確認 baseline 已登記在 board；沒有 baseline 時由隊伍處理，避免第一個有效候選解意外成為基準。

## Research loop

```mermaid
flowchart TD
    A[Member A + Agents] <--> B[Shared board]
    C[Member B + Agents] <--> B
    D[Member C + Agents] <--> B
    B --> E[Independent tries]
    E --> F[Dev evaluation]
    F --> G[Landing judge]
    G -->|Accepted| H[main: best solution]
    F -->|Abandon| I[Failure notes]
    G -->|Rejected| J[Revise or drop]
    J --> I
    H --> B
    I --> B
```

```bash
./x board
./x new quant-test "Test a lower-bit representation"
# cd 到上一步輸出的 worktree，再修改 solution/ 與 notes/
./x eval --one 0
./x eval
# commit 修改後的 solution/ 與 notes/
./x land
# 若放棄此想法：
# ./x drop "具體失敗原因與實驗發現"
```

- 每個想法一條 `try/<who>/<slug>` branch、一個 worktree；不要在 main 的 clone 裡做實驗。
- 開始新想法前看 board；只讀相關 notes 和 skills，不必重讀所有歷史。
- `land` 使用 main 的 evaluator 評估合併後的程式。有效且達到 `min_gain` 才接受（另有 repair 例外）；main 若先被別人更新，會重新判斷合併結果。
- `REJECTED` 不等於關閉 try：可以修改後重試，或用 `drop` 結束並分享失敗原因。Dev 中間結果仍在本機，重要發現寫入 notes。
- 研究只修改 `solution/`、`notes/`；不要手動寫 `results/`、讀 gate 資料或碰其他人的 worktree。

## 指令速查

| 指令 | 用途 |
|---|---|
| `./x board [-n 5]` | 最佳解、進行中的 tries、最近研究結果 |
| `./x new <slug> "<idea>"` | 宣告想法並建立 worktree |
| `./x eval [--one 0] [--items]` | Dev 評分；單筆 smoke / 逐筆資訊 |
| `./x eval --solution <dir>` | 測試其他 solution 目錄（local sweep） |
| `./x land` / `./x drop "<reason>"` | 驗證合併 / 結束並保留經驗 |
| `./x skills <keywords>` | 按需定位相關技能 |
| `./x check` | 完整測試、secrets scan、skills index 檢查 |
| `./x gpu --help` | nano4 執行與 resume |

## 要找什麼，去哪裡看？

| 想知道 | 入口 |
|---|---|
| 題目、評分與 validity | [task/TASK.md](task/TASK.md)、[task.json](task/task.json) |
| Agent 可以做什麼 | [AGENTS.md](AGENTS.md) |
| 如何做一輪研究 | [loop skill](.agents/skills/loop/SKILL.md) |
| 量化、壓縮、profiling 等知識 | [Skills index](.agents/skills/INDEX.json)、`./x skills` |
| 目前最佳實作 | [solution/](solution/) |
| 過去的研究與評分 | [notes/](notes/)、[results/](results/)、`./x board` |
| 如何更換正式題目 | [task-day skill](.agents/skills/task-day/SKILL.md) |
| GPU 使用、預算與排錯 | [nano4 skill](.agents/skills/nano4/SKILL.md) |

## Contribution

| 修改 | 整合方式 |
|---|---|
| Solution、研究筆記 | `./x land` / `./x drop` |
| Framework、tools、tests、skills、文件 | 獨立 branch → PR → tests / independent review |
| Task、evaluator、metric、依賴 | PR + owner 核准 |

不要直接 push 基礎設施修改到 main，不要 force-push。研究仍使用既有 judge，不需要每個實驗都開 PR。最終提交、GPU 預算、MFA 登入與撤銷 landing 由人負責。

## GPU（選用）

在自己的 Linux 主機或 WSL 設定 nano4。原生 macOS 的 BSD 工具不支援目前 GPU wrapper。

```bash
mkdir -p ~/.config/compress-loop
cp -n tools/nano4/nano4.env.example ~/.config/compress-loop/nano4.env
chmod 600 ~/.config/compress-loop/nano4.env
```

先填自己的 account、SU caps、期間與 job prefix；可設定 `MAX_JOBS`。不要提交設定檔或分享登入資訊。先完成自己的 MFA，再依 nano4 skill 做 dry-run 與小型 smoke test。

```bash
./x gpu --dry-run --gpus 1 --time 00:10:00 -- true
./x gpu --gpus 1 --time 00:10:00 -- nvidia-smi
# 評分可選：X_EVAL_ON=nano4 ./x eval
# 等待逾時：./x gpu --resume <jobid>
```

GPU job 使用已 commit 的 HEAD；超過預算會拒絕提交。GPU evaluator 仍需符合 task 的 device 設定。多 GPU、resume 與遠端 landing 不應視為已在真實叢集完整驗證；sandbox 也不是不可信程式的安全邊界。
