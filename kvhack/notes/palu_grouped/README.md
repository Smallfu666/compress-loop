# 四頭分組的 KV 低秩壓縮

[實驗進度與結果 #245](https://github.com/Smallfu666/compress-loop/issues/245) · [編解碼器](../../solutions/palu_grouped.py) · [評測](run.py)

[Palu](https://arxiv.org/abs/2407.21118) 分解模型的投影權重。這裡借用四頭分組和旋轉量化的做法，從 WikiText-2 的 KV 學習基底。每層分開處理移除 RoPE 的 K 和原始 V，按累積能量選秩，向上取到 32 的倍數。首位保留 BF16，其餘位置每 32 維一起旋轉、量化。解碼只需固定參數和封包。

沿用[原評測程式](../../harness.py)，只壓縮聊天前綴和上下文，再輸入問題並貪婪解碼。公開 RULER 的 4K、8K、16K 各取 13 個任務各 1 題（種子 `kvh`、skip 13），每題重跑完整模型。這批題目在先前研究已使用過。

分別統計全部 39 題和實際前綴長度介於 4,096 至 16,384（含兩端）的題目，保留完整模型零分題。P ＝ 100 × 候選總分 ÷ 完整模型總分。倍率 ＝ 原始 BF16 KV 總位元組 ÷ `torch.save` 封包總位元組。目標是兩組未四捨五入的 P 都大於 95、封包小於原始 KV、固定參數不超過 100 MiB，且獨立解碼一致。

## 重現

沿用 [#239 的 GPU 環境與資料目錄](../context_ar2/README.md#重現)，無須下載 v17 固定參數。PyTorch 種子為 245。WikiText-2 訓練集開頭 8 段各 2,048 個 token，前 7 段扣除首位後擬合，最後一段的 2,047 列加上合成首位供獨立解碼檢查。

| 公開來源 | 固定版本 |
|---|---|
| Qwen/Qwen3-8B | `b968826d9c46dd6066d109eabc6255188de91218` |
| simonjegou/ruler | `24adceac8a0e6532936e8d721cd9e9084d2e4686` |
| Salesforce/wikitext | `b08601e04326c79dfdd32d625aee71d232d685c3` |

從儲存庫根目錄執行，每輪指定新的 `AR_OUT`。

```sh
export AR_MODEL="$PWD/../model" KVH_DATA="$PWD/../data" AR_OUT="$PWD/../palu245"
export PYTHONPATH=kvhack KVH_AGNOSTIC=1 KVH_MASKMODE=normal HF_HUB_OFFLINE=1
unset KVH_SDPA
run=kvhack/notes/palu_grouped/run.py
python -u "$run" --bits 4 --energy 0.999
env -u AR_MODEL -u KVH_DATA python "$run" --decode --bits 4
```

主評測應有 78 筆 `item` 和最後的 `complete`。第二個程序從 `AR_OUT` 讀取 `assets.pt`，將 `wire.pt` 載入 CPU 後解碼。核對全部重建 BF16 KV 的 SHA-256 是否與第一個程序 `diagnostic` 的 `expected` 相同。
