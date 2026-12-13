# P47　把實測切換成本計入最終封裝

[實驗 #165](https://github.com/Smallfu666/compress-loop/issues/165)，只做一組預先指定的結合。主要新架構另見 [P46](https://github.com/Smallfu666/compress-loop/issues/163)。

在 [#152](https://github.com/Smallfu666/compress-loop/issues/152#issuecomment-7668880466) 與 [#154](https://github.com/Smallfu666/compress-loop/issues/154#issuecomment-7668880891) 的九題複查，完整編碼讓 7.8% 的實際倍率從 156.56× 提升到 179.51×，解出的 K、V、遮罩與生成相同。普通編碼時，兩份文件切換到 4.5% 後倍率為 174.33×。這兩個數字來自不同的流程，當時尚未實作單一封裝，並缺少切換成本。

本版以原文前綴計算兩個真實封裝和還原結果，分別為 20% 線性對照、4.5% GQA 平均重播。用 16 個互不相連的預測視窗評估這些快取。每個視窗取原文的 16 個提示和 24 個目標，重設生成位置，每層將解出的有效位置遮罩和視窗內因果遮罩合併。各目標 token 的負對數機率差限制到 0 到 4，先算視窗內平均，再算最差四段平均。低於 0.20 就傳 4.5% 的封裝，否則重用評分後以 7.5% 重新封裝。這個預算和 #154 的 7.8% 不同，必須重做驗證。壓縮端多次計算的成本全計入時間，還原端只還原收到的封裝。

第一批使用 P36 的公開 RULER，後續複驗需使用不同文件及來源。腳本先產生與 190b6691… 相同的資產，再執行 python notes/p47/build.py 和 python notes/p36/transfer.py ruler route，最後執行 python notes/p47/audit.py。只有實際 P≥95、總倍率超過 200、峰值 ≤29 GiB、最慢一題小於 60 秒且路徑檢查無誤才進一步驗證。
