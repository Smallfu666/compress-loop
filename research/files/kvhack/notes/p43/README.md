# P43　以少數原文詞定位該保留的關聯

[實驗 #158](https://github.com/Smallfu666/compress-loop/issues/158) · [KV² 論文](https://arxiv.org/abs/2610.03198v3) · [作者實作](https://github.com/JohannesWesch/KVsquared/blob/main/kvpress/presses/kvsquared_press.py) · [KeyDiff](https://proceedings.neurips.cc/paper_files/paper/2025/hash/0907335ecf28faf15be54485dbcbe70e-Abstract-Conference.html)

P42 的兩點近似讓每個位置都參與統計，卻失去檢索細節。P43 改為保留真實位置。每段在旋轉後的鍵空間比較方向與平均方向的距離。diff 直接依此排優先順序。selective 把各頭各層分數先平均，只取每段分數最高的 5.5% 詞作為探測詞，按原順序接續原始完整快取。用注意力讀取整份文件，但每段分開評分，分母含前四個位置、原段和因果可見的探測詞。取同組查詢頭和查詢位置的最大注意力，在整個快取上競爭保留名額。兩版都保護前 4 及末 16 個位置。不含使用者的未來問題。

這裡借用本隊既有的投影、熵編碼、因果分母和最大值運算。以等長分段避免獨立短尾段偏高，省略重播指令，直接使用選出的詞。KV² 仍屬重建法，與 KVzip 有共用機制。這項測試不使用 KVzap 的分數，資產為了與對照共用驗證流程，仍包含未使用的線性權重。原文的相對提升無法代替賽制所需的 P95。

在 NCHC5 從鎖定的對照產生兩個候選，執行 python notes/p43/build.py 和 python notes/p36/transfer.py ruler diff selective。完整模型、20% 對照、兩個相同保留率候選逐題比較。先看 P36 的實際有效長度，實測總倍率須 >200、P 至少 95、高於 diff、峰值至多 29 GiB、單題小於 60 秒。通過才複驗不同檢索和語言資料，禁止以正式題目選參數。
