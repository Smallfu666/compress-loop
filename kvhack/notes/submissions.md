# Submissions

| id | time (TW) | window | file md5 | config | dev P / ratio | test P | leaderboard |
|---|---|---|---|---|---|---|---|
| 112 | 12-11 03:2x | 0 (ends 08:00) | 22032148 | v2 keep 20 % 4-bit Lloyd-Max, pool 31, layer scope, W 64 | 96.55 / 19.34 (78) | 95.93 (39) | **P 24.97**, ratio 19.34 (question-agnostic judge, see log) |
| 123 | 12-11 03:20 | 0 (ends 08:00) | 000ce485 | v4 keep 20 % K3/V2 Lloyd-Max, pool 31, lookahead 64, zlib | v3 dev 98.20 / v4 31.6× (78); dev2 95.4 (27 partial) | — | **P 17.93**, ratio 31.78 |
| 265 | 12-11 13:16 | 1 (ends 16:00) | sha256 54399edc | v5 keep all, K3/V2, zlib (`out/sub3`) | agnostic 100.0 / 6.40 (78) | — | **P 97.25**, ratio 6.38, 5.488 s per item |
| 283 | 12-11 14:00 | 1 (ends 16:00) | sha256 c483aae4 | v7 keep 25 %, K3/V2, pool 1, layer scope (`out/sub4`) | agnostic dev 98.7 (v5, 71), dev2 95.3 (78) / 25.5 | — | P 93.71, ratio 25.45, 4.219 s per item |
