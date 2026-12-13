# Official rules (TA site, copied 2026-12-11)

Verbatim copy of the participant readme served by the contest site, followed by the starter `compress.py` and the judge environment from the site's info API. The rules are the source of truth; our notes only interpret them.

---

# KV Cache 壓縮黑客松：參賽者說明

## 0. 檔案下載

請在網站的「參賽說明」頁下載 `compress.py`，這是最基本的模板（不壓縮，壓縮率 1.0×），請在其中實作你的方法。

比賽時間、及格門檻、繳交次數重置時間等即時資訊，請見網站上方與「繳交」頁。

## 1. 題目

在 **Qwen3-8B** 進行長文本推論時，盡可能壓縮 **KV cache**，同時保持回答正確。

所有測資（包含隱藏測資）的輸入長度都在 **4k–16k tokens** 之間。即時排行榜目前使用 **30 題**測資。

評分流程（每一筆測資獨立進行）：

```
【壓縮程序】 prompt ──prefill──▶ 完整 KV cache (bf16)
                    │
                    ▼
       compressor.compress(kv, queries, info)  ──▶  壓縮後物件
                    │
                    ▼
              序列化（torch.save）              ──▶  bytes          ← 量測其大小
                    │  （只有這份 bytes 會被送到下一個程序）
                    ▼
【還原程序】 compressor.decompress(compressed)  ──▶  用於生成的 KV cache (bf16)
                    │
                    ▼
                greedy decode 生成答案          ──▶  與標準答案比對
```

`compress()` 與 `decompress()` 在**兩個不同的程序**中執行：所有測資的 `compress()` 都在「壓縮程序」完成後，這個程序會被結束，再由新的「還原程序」逐筆執行 `decompress()` 與生成。
因此 `decompress()` 能拿到的資訊只有：序列化後的壓縮物件，以及 `__init__` 建立的固定參數。

## 2. 繳交格式

每次繳交包含**一個必要檔案**，可再加**一個選擇性檔案**（檔案數量不對、檔名不同，或出現其他檔案，都會繳交失敗；上傳失敗**不扣繳交次數**）：

| 檔案 | 必要 | 內容 |
|---|---|---|
| `compress.py` | ✔ | 必須定義 `class KVCompressor`（介面如下）；UTF-8 文字檔，上限 1 MiB |
| `assets.pt` | 選擇性 | 預先算好的**固定參數**（codebook、投影矩陣、小型網路權重等），上限 100 MiB |

### 2.1 `compress.py` 介面

```python
class KVCompressor:
    query_window = 64          # 選擇性：compress() 收到的 query 數量；<= 0 表示全部 prompt token

    def __init__(self, model, tokenizer):
        """模型載入後呼叫一次。model 為 transformers 的 Qwen3ForCausalLM (bf16, cuda)。
        若有附 assets.pt，請在這裡讀取：
            path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets.pt")
            self.params = torch.load(path, map_location="cuda")
        """

    def observe_prefill(self, layer_idx, hidden_states, queries, keys, values):   # 選擇性
        """
        若有定義，prefill 時每一層 attention 算完後會呼叫一次（layer_idx = 0..35）：
          hidden_states [1, seq_len, 4096]       該層 attention 的輸入（已過 input layernorm）
          queries       [1, 32, seq_len, 128]    該層全部 token 的 query（已套 RoPE）
          keys, values  [1, 8, seq_len, 128]     該層的 K / V
        用來累積完整 attention 統計等資訊（例如 H2O），不必自己重跑 prefill。
        傳入的都是複本，修改它們不會影響模型。
        """

    def compress(self, kv, queries, info):
        """
        kv      : 長度 36（每層一個）的 list，元素為 (key, value)
                  key/value shape [1, 8, seq_len, 128]，dtype bfloat16，位於 cuda；key 已套用 RoPE。
        queries : 長度 36 的 list，元素 shape [1, 32, W, 128] (bf16)：
                  prompt 最後 W = min(query_window, seq_len) 個 token 套用 RoPE 後的 query states，
                  可用來估計 token 重要度（如 SnapKV）。
        info    : dict，包含 input_ids [1, seq_len]、context_length (int)、query_window (int)
        return  : 存放壓縮表示的 Python 物件（tensor、list / dict / tuple、數值、bytes、
                  compress.py 中定義的 class ...），必須能用 torch.save 序列化
                  （不可包含 lambda、檔案、模型或 self 本身）
        """

    def decompress(self, compressed):
        """
        接收 compress() 回傳物件經序列化、再還原後的複本（tensor 會在原本的裝置上，例如 cuda），
        必須回傳長度 36 的 list，每層一個元素：
            (key, value)          或
            (key, value, mask)
        - key / value：shape [1, 8, L, 128]，dtype 會自動轉為 bfloat16
        - 每層的 L 可以不同（例如 PyramidKV），但須 1 ≤ L ≤ seq_len
        - mask（選擇性）：bool tensor [1, 8, L]，True 表示該 head 可以看到這個位置。
          讓每個 head 保留不同數量的 token（例如 Ada-KV）：各 head 補齊到同一長度 L，
          補上的位置設為 False。
        之後生成的 token 會接在每層的 L 個位置之後（新生成的 token 不壓縮、所有 head 都看得到），
        位置編碼沿用原本的位置繼續往下編號。
        注意：decompress() 中不得執行模型或使用模型權重運算（見第 5 節規則）。
        """
```

### 2.2 可使用的套件

評分環境**不提供安裝額外套件**（不需要、也不接受 `requirements.txt`）。`compress.py` 只能 import **Python 標準函式庫**與下列套件：

| 套件 | 版本 |
|---|---|
| Python | 3.13.5 |
| `torch` | 2.11.0+cu128（CUDA 12.8） |
| `triton` | 3.6.0 |
| `transformers` | 4.57.6 |
| `tokenizers` | 0.22.2 |
| `safetensors` | 0.8.0 |
| `accelerate` | 1.16.0 |
| `huggingface_hub` | 0.36.2 |
| `numpy` | 2.5.5 |

- 上傳時系統會檢查 `compress.py` 的 import，使用其他套件、相對 import 或動態 import（`__import__`、`importlib.import_module`）會直接繳交失敗（不扣繳交次數）。
- 上述套件的相依套件（例如 `sympy`、`jinja2`）雖然存在於環境中，但**不得直接使用**。
- 可以使用 Triton 或 `torch.compile` 撰寫自訂 GPU kernel。

## 3. 評分方式

### 評分步驟

評分佇列一次只執行一份繳交（先繳先評），進度可在「我的繳交紀錄」查看。

1. **上傳檢查（不計次）**：檢查檔案數量、檔名、大小、編碼、是否定義 `KVCompressor`，以及 import 是否只用允許的套件（見 2.2）。
2. **計入次數**：通過上傳檢查即計入繳交次數，接著檢查 `compress.py` 語法；語法錯誤直接判定失敗（已計次）。
3. **壓縮程序**：從這一步開始以離線模式執行。以 bf16 在 GPU 上載入 Qwen3-8B，呼叫 `KVCompressor(model, tokenizer)`，接著每筆依序 prefill → `compress()` → 序列化並量測大小。全部完成後結束這個程序。
4. **還原程序**：重新載入模型並再呼叫一次 `KVCompressor(model, tokenizer)`，接著每筆依序 `decompress()` → greedy decode 生成答案（見第 1 節流程圖）。
   每次 `__init__`、`compress()`、`decompress()` 結束後都會檢查第 5 節的規則。
5. **計分**：在另一個獨立的 process 中進行。你的程式只會拿到題目，標準答案只存在於計分程式中。
6. **更新排行榜**。

### 壓縮率

```
壓縮率 = Σ 原始 KV cache bytes (bf16) / Σ compress() 回傳物件序列化後的 bytes
```
（對所有測資加總後再相除）

- 壓縮後大小 = 用 `torch.save` 將 `compress()` 回傳物件序列化後的**位元組數**。
  - tensor 以 `numel × element_size` 儲存，另有少量格式資訊（每個 tensor 約數百 bytes，相對於 KV cache 可忽略）。
  - 因此 bit packing 需自行處理：例如兩個 4-bit 數值存進一個 `uint8` 算 1 byte，但 `bool` tensor 每個元素算 1 byte。
  - 回傳大 tensor 的切片（view）時，系統會先複製成獨立的 tensor 再序列化，只計算切片本身的大小。
  - 序列化後超過原始 KV cache 2 倍的物件會直接判定評分失敗。
- **固定參數不計入**：`__init__` 中建立的資料（例如讀進來的 `assets.pt`）在兩個程序中各自建立，不計入大小。
  `__init__` 必須是**確定性**的（兩個程序會用相同的亂數種子呼叫），建議把需要計算的固定參數事先存進 `assets.pt`。
- `compress()` 或 `observe_prefill()` 存在 `self` 中的資料**不會**被帶到還原程序，`decompress()` 用不到它們。
- Qwen3 模型本身的權重不計入。
- `decompress()` 回傳的 `mask` 不計入大小（它應由壓縮物件中的資訊還原而來）。

### Performance

每題將模型生成的答案與標準答案做不分大小寫的字串比對，得到 0–1 的分數。

Performance 是**相對於未壓縮 KV cache 的分數**：

```
Performance = 100 × Σ 使用你的壓縮方法的各題分數 / Σ 使用未壓縮 KV cache 的各題分數
```

- 「未壓縮 KV cache」的結果由評分系統以相同的模型、題目與生成設定事先算好。
- 100 代表與未壓縮時表現相同；若壓縮後碰巧答對更多題，分數可能超過 100。

模型使用 chat template（`enable_thinking=False`）與 greedy decoding，參賽者無法更改 prompt 或生成設定。

### 排名

1. performance **低於及格門檻（95）**的繳交不列入排名
2. 及格的繳交中：**壓縮率高者優先**（比較到小數第 2 位）
3. 壓縮率相同時，**performance 高者優先**
4. 每隊以其**最佳的及格繳交**排名；從未及格的隊伍顯示於灰線下方，顯示其最近一次繳交結果。

即時排行榜使用公開的部分測資，**最終成績**會包含隱藏測資評測，請避免針對排行榜題目過度調整。

> **隱藏測資注意事項：** 隱藏測資的題目不公開，評分方式與即時排行榜相同（壓縮率 + 相對於未壓縮 KV cache 的 performance），輸入長度同樣在 4k–16k tokens 之間。**隱藏測資的 performance 若低於 60，會有額外的扣分懲罰。** 請確保方法在不同題目上都能穩定保留回答能力，而不只是在排行榜題目上表現良好。

## 4. 限制

| 項目 | 限制 |
|---|---|
| 繳交次數 | 比賽開始後，**每 8 小時 3 次**；所有隊伍從比賽開始時間起統一每 8 小時重置，未用完的次數不累積 |
| `assets.pt` 大小 | 100 MiB |
| 單筆測資時間（prefill + observe_prefill + compress + 序列化 + decompress + decode；不含兩次載入模型與 `__init__`） | 60 秒 |
| 評分總時間 | 題數 × 60 秒（即時排行榜 30 題 = 30 分鐘；含兩次載入模型與 `__init__`） |
| 網路 | 評分以離線模式執行，不得使用網路（違者視同違規） |
| GPU | NVIDIA RTX 5090 (32 GB)，模型約佔 16.4 GB |

> **避免超時：可以自寫 kernel。** 時間限制包含 `compress()` 與 `decompress()` 的執行時間，若方法中有大量逐 token、逐 head 的 Python 迴圈，容易超過單筆時限。建議改用 tensor 批次運算，或使用 **Triton** / `torch.compile` 自行撰寫 GPU kernel 加速（評分環境已提供 Triton，伺服器可正常編譯）。

繳交失敗時是否計次：

| 情況 | 是否計次 |
|---|---|
| 上傳檢查未通過（檔案數量、檔名、大小、編碼、不允許的套件、缺少 `KVCompressor`） | 不計次 |
| `compress.py` 語法錯誤 | 計次 |
| 程式執行錯誤、形狀不符、殘留 hook、在 `decompress()` 中執行模型、壓縮物件無法序列化或超過原始大小 2 倍、超時 | 計次 |
| 評分系統本身的錯誤 | 不計次 |
可在網站「我的繳交紀錄」查看排隊順位、分數與失敗原因（為避免測資外洩，不提供程式輸出與錯誤訊息全文，只顯示錯誤類型、發生階段與 compress.py 的行號）。

## 5. 規則（違反者取消資格）

- `compress()` / `decompress()` 不得修改模型權重
- 可以在 `compress()` 中**暫時**於模型上註冊 hook、執行模型（例如用來取得中間層資料），但 hook 必須在函式結束前全部移除；`__init__`、`compress()`、`decompress()` 結束時模型上若殘留 hook（包含全域 hook），該次評分即失敗（系統會自動檢查）
- **`decompress()` 不得執行模型或使用模型權重運算**（例如用 token ids 重新 prefill 來重建 KV cache）。`decompress()` 執行期間，系統會暫時清空模型權重，並在模型或其任何子模組被呼叫時判定評分失敗（即使程式自行攔截了錯誤也一樣）
- 不得在 `self` 中保存模型權重的參照（例如 `weight.data`、權重的 view），需要時請保存模組本身或使用 `self.model`；系統會在 `__init__` 後自動檢查
- 不得將 KV 資訊藏在量測範圍之外（全域變數、檔案、GPU、其他 process 等）；`decompress()` 只能使用 `compress()` 回傳的物件，以及 `__init__` 中設定的固定參數
- `assets.pt` 只能包含與測資無關的通用參數（例如用自己的校準文字訓練出的 codebook、投影矩陣），不得包含針對特定測資的資訊
- 不得讀取測資或標準答案，也不得寫死答案

## 6. 測試

- 比賽開始前可以自由繳交測試，**不限次數、不計次**，可用來確認程式能在評分環境正確執行。
- 每次繳交的狀態、分數與失敗原因都可在「我的繳交紀錄」查看。


---

## Starter compress.py (download from the site)

```python
class KVCompressor:
    def __init__(self, model, tokenizer):
        pass

    def compress(self, kv, queries, info):
        return [(k.clone(), v.clone()) for k, v in kv]

    def decompress(self, compressed):
        return compressed
```

## Judge environment (site info API)

```json
{
 "environment": {
  "python": "3.13.5",
  "packages": [
   {
    "name": "torch",
    "version": "2.11.0+cu128"
   },
   {
    "name": "triton",
    "version": "3.6.0"
   },
   {
    "name": "transformers",
    "version": "4.57.6"
   },
   {
    "name": "tokenizers",
    "version": "0.22.2"
   },
   {
    "name": "safetensors",
    "version": "0.8.0"
   },
   {
    "name": "accelerate",
    "version": "1.16.0"
   },
   {
    "name": "huggingface_hub",
    "version": "0.36.2"
   },
   {
    "name": "numpy",
    "version": "2.5.5"
   }
  ]
 },
 "eval_timeout": 1800,
 "sample_timeout": 60,
 "max_assets_mb": 100,
 "window_hours": 8,
 "submissions_per_window": 3,
 "pass_threshold": 95.0
}
```
