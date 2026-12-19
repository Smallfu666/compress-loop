# 同一個 token 在不同位置的 KV 差異

[實驗 #247 與逐輪結果](https://github.com/Smallfu666/compress-loop/issues/247) · [壓縮程式](../../solutions/latent_residual.py)

沿用 v17 的兩個跨層區塊，對移除 RoPE 的 K 和原始 V 各自作標準化與 PCA 投影。第一個 token 精確保存 BF16。其餘位置依本次前綴的 token ID 分組，將各組平均向量以步長 2.45 量化成字典。每個位置傳組索引，單次出現的 token 也有自己的字典列。解碼時不需要原文、模型或問題。

同一 token 的各次出現有不同上下文。實驗比較只傳字典與另傳每次出現的殘差。殘差是原始投影減去**量化後還原的字典列**。兩個整數矩陣分開用 rANS 編碼，鄰近八維共用一張頻率表。索引、頻率表、精度標記、首位與所有殘差都算進封包大小。沒有丟棄位置。

## 配對殘差

[#249](https://github.com/Smallfu666/compress-loop/issues/249) 在同一 ID 內按前面最多七個 token 由近到遠排序。兩個大小分別為 p、q 的子群，將其向量 x、y 變成 (ax + by, bx − ay)，其中 a = √(p/(p+q))，b = √(q/(p+q))。單獨剩下的子群直接移到下一層。每組 m 個位置最後只存一列總和除以 √m，以及 m−1 列差分。根的量化步長仍是 2.45，差分可以分別設定 K 和 V 步長。解碼按相反層序做同一變換。封包連同排列和各組大小一起計費。

## 重現

依 [#239 的固定版本與資料配置](../context_ar2/README.md#重現) 設定 `AR_MODEL`、`KVH_DATA`、`KVH_PCA_ASSETS`。每次使用新的 `AR_OUT` 目錄。下列三個數字依序為殘差量化步長、優先位置的精度倍數、是否傳輸殘差。倍數大於一時，按前綴隱藏狀態的預測分數挑出重複位置中最高的 20%，將其步長除以該倍數。所有題目共用同一規則。

```sh
export PYTHONPATH=kvhack KVH_AGNOSTIC=1 KVH_MASKMODE=normal HF_HUB_OFFLINE=1
unset KVH_SDPA
export AR_OUT="$PWD/../residual-dev"
run=kvhack/notes/latent_residual/run.py
python -u "$run" --arms 6:1:0,6:1:1,7:2.5:1,9:3.5:1 --lengths 4096 --skip 8
env -u AR_MODEL -u KVH_DATA python "$run" --decode
```

測試配對殘差時另設新的 `AR_OUT`，將 `--arms` 換成 `5:1:h,4:1.5:h,6:0.75:h,3.6:1:h`。格式為 K 步長、V 與 K 步長的比值、模式 h。

核對解碼程序印出的 SHA-256 和第一個程序的 `diagnostic.expected`。開發集用 13 題，完整比較用 `--lengths 4096,8192,16384 --skip 13`，兩者都是曾用過的公開 RULER 題。每輪重跑同題的原始模型。P 是兩邊總分之比乘 100，壓縮倍率用 BF16 原始位元組總和除以實測序列化位元組總和。另列實際前綴在 4,096–16,384 之間的子集，以及整批計入一次固定參數的倍率。目標是兩組 P 均大於 95，快取倍率至少 300×。
