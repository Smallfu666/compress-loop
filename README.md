# compress-loop

三個人、各自的 agent，在同一個 repo 裡試壓縮想法。一個想法一條 branch；`./x land` 用 **main 自己的 evaluator** 評分
「合併後的結果」，只有比現在最好的還高 `min_gain` 才真的合併。現在放的是練習題（KV cache 壓縮），12/11 公告真題
那天由人換掉（skill `task-day`）。

## 從 plain clone 開始

需要 `uv`（`uv --version` 要有輸出）。版本由 commit 進 repo 的 `uv.lock` 決定，不要自己升 dependency；第一次
`./x setup` 會照 lock 下載 torch 等 dependency（幾百 MB），要網路。

1. 一個人建共用 repo（bare repo 或 private GitHub repo 都行），把 `main` 推上去。`./x` 需要一個叫 `origin` 的
   remote；沒有它 `./x board`、`eval`、`land` 都會失敗。
2. 每個人 `git clone` 下來，然後：
   ```bash
   ./x setup --who <你的短名>   # 2-12 個小寫字母或數字：設 git hooks、uv sync 建環境
   ./x check                    # tests + secrets scan，要全綠才開始
   ```

## 每天會用的指令

| 指令 | 做什麼 |
|---|---|
| `./x board` | 現在最好幾分、誰在做什麼、最近的結果與死路（`-n` 調數量） |
| `./x new <slug> "<一句話想法>"` | 佔一個想法：push `try/<你>/<slug>`、產生 worktree |
| `./x eval` | 在 dev split 打分，不限次數（`--items` 逐篇、`--one <篇>` 只判一篇、`--solution <dir>` 判別的目錄）|
| `./x land` | 先在合併後的樹上跑 `solution` 的 tests，再用 main 的 evaluator 判 dev + gate，更好才合併 |
| `./x drop "<為什麼失敗>"` | 關掉這個 try：原因進 `results/`，`notes/` 一起進 main |
| `./x gpu -- <cmd>` | 用你自己的帳號在 nano4 上跑一個 job（`./x gpu --help`）|
| `./x gpu --resume <jobid>` | 等一個還沒結束的 job，然後收結果 |
| `X_EVAL_ON=nano4 ./x eval` | 在 nano4 上跑 evaluator |

`./x land` 被拒是 exit 4；evaluator 自己壞掉是 exit 3（那不是分數）。同一個 commit 被拒過不能原樣再判，要先 commit
真正的改動。如果 main 自己沒過 `solution` 的 tests 而你的 try 過了，那是一次**修復**：valid 而且 gate 不比最好低超過
`min_gain` 就可以合併，result 裡寫 `repair`。

## 三個人怎麼不互相踩

- 一個 try = 一條 `try/<誰>/<slug>` + 一個 worktree，`./x new` 會建好；slug 全隊唯一。
- `./x board` 列出 open tries，閒置超過 6 小時標 STALE，可以用新 slug 接手。
- `land` 判的是「合併進 main 之後」的樹，所以兩個人同時 land 不會互相蓋掉：一個先上，另一個在新 main 上重判。
- `results/` 只由 script 寫，不要手動 commit；`solution/`、`notes/` 以外的路徑 `land` 一律拒絕。
- 不要在 main 的 clone 裡改東西（那是 judge 的樹），不要碰別人的 branch 或 worktree。

## nano4：自己的帳號、自己的上限

```bash
mkdir -p ~/.config/compress-loop
cp tools/nano4/nano4.env.example ~/.config/compress-loop/nano4.env
chmod 600 ~/.config/compress-loop/nano4.env
```

填自己的 `NANO4_ACCOUNT`、`CAP_SU` / `PER_DAY_SU` / `PER_JOB_SU` / `PERIOD_START`（從什麼時候開始算）、
`NAME_PREFIX`。這個檔永遠不進 repo。`./x gpu` 先用 worst case 算 SU，超過你自己的 cap 就 exit 9、不會 submit。
要 MFA 的登入由人自己做，只試一次。

## 讓 Claude 跑整晚

- 在自己的 clone 裡開 Claude Code；它會讀 `CLAUDE.md`（指向 `AGENTS.md`）和 `.claude/skills/`。
- 一句話就夠：「讀 skill `loop`，一個想法接一個做到明早 08:00，每個都要 `land` 或 `drop`，最後給我摘要」。記得給停止
  時間；要用 nano4 就順便給 SU 上限。
- 睡前先看它做完一輪，確認不會停在權限詢問。要免問就自己在 `.claude/settings.local.json` 放行 `Bash(./x:*)`，這也包含
  `./x gpu`，所以 nano4 的 cap 要先設好。改 `task/`、`tools/`、`x` 一律會問人，這是故意的。
- 早上先看 `./x board`（landed / rejected / dropped 與理由）再看 `notes/`。

## 只有人做的事

- nano4 登入（MFA）、自己的帳號與預算。
- 換題目或改 metric（`task/`、`min_gain`）：照 skill `task-day`，push 時要 `X_HUMAN=1`。
- 加 dependency、加預算、對外發佈、最後的 submission。
- 撤銷一次 landing：`git revert -m 1 <landing commit>`，再 `X_HUMAN=1 git push origin main`。

## 老實話

- `tools/nano4/gpu.sh` 在真的 nano4 上跑過兩次（12/07，1 張 H200，55 秒與 45 秒）；第二次是 `X_EVAL_ON=nano4 ./x eval`，
  分數和 CPU 上的一樣。還沒在真的機器上試過：`--resume`、多張 GPU、自己建的 venv、用 nano4 評分的 `land`。你自己的帳號
  第一次用，先 `--dry-run`，再跑一個 1 GPU、10 分鐘內的小 job。
- 它要 Linux 的 GNU 工具（`sha256sum`、`base64 -w0`、`split`、`timeout`、`awk`、`tar`、`gzip`）；macOS 的 BSD
  版本不行，Windows 請用 WSL。
- `solution/` 的 encode / decode 是兩個獨立 process，各有自己的 `solution/` 副本、空的 HOME、沒有 socket、不能開
  新 process。這擋得住順手亂讀的 agent，**不是**安全邊界：native code 想繞還是繞得過。
- dev 和 gate 的差跟品質上限差不多大（練習時五次 landing 的平均 dNLL 差 −0.003 到 +0.008，上限 0.01），所以 dev 貼著
  上限的 try 在 gate 上可能就不過。dev 抓上限的一半，`./x eval --items` 看最差的那一篇。
