# P39　非線性重要性預測

[團隊研究議題](https://github.com/Smallfu666/compress-loop/issues/141)　只做問題未知的壓縮。線性和兩層網路讀取相同的 prefill hidden states，解碼器不執行網路。暫時移除舊的無損熵預測器，兩組都保留相同的每頭 KLT、量化、索引、起始和尾端保護。比較兩組時把碼率變動一併列出。

## 固定參數的來源

- [Jégou 與 Jeblick，KVzap](https://arxiv.org/abs/2601.07891) 和 [公開模型卡](https://huggingface.co/nvidia/KVzap-mlp-Qwen3-8B/tree/bd5c5917846617da4311539859c137a262a6348b)，Apache-2.0。作者使用與本賽事無關的 Nemotron 語料建構重要性模型。
- [上游網路定義](https://github.com/NVIDIA/kvpress/blob/main/kvpress/presses/kvzap_press.py)，核對時檔案 Git blob 為 f187f95f27dd8238b2efc135ff3bf3d8e7ba7a1e。各層輸入 4096，隱藏寬度 512，GELU，輸出 8。壓縮器不需要 kvpress 套件。
- model.safetensors 上游 LFS SHA-256 為 08691ae125f73c8d55bbe904210e592452b32b2707ae53286142933e2e6179b7，大小為 302667192 bytes。只在 NCHC 端核對，權重不放在 repo。第一層按列對稱量化為 int8，其他參數使用 FP16。在 prefill 依 hidden 的 dtype 運算。
- 既有線性基線的來源是 nvidia/KVzap-linear-Qwen3-8B。兩項均屬固定的重要性預測參數。成品不得攜帶 Qwen 權重或任何題目資料。

## 初步檢查

在 NCHC 的 kvhack 工作目錄，將既有驗證過的對照包準備在 control/，執行下列指令，並把引數換成叢集上的公開權重路徑。

    python notes/p39/probe.py /path/to/model.safetensors

比較三種分數在保留 5.5% 和 11% 時實際選到的自由位置，從交集與分母同時移除四個起始和 128 個尾端強制位置。每一份文件每一個保留率均須至少保住原始兩層模型所選位置的 90%，整份資產小於等於 100 MiB，峰值不超過 29 GiB。只要其中一組未達標就不推進這版量化。通過仍須做獨立的完整生成測試。這一步不產生競賽倍率或 P。
