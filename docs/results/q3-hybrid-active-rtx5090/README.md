# Q3 混合版本加上 OMP_WAIT_POLICY=active：RTX 5090 + Core Ultra 7 265K

2026-12-14 22:38–22:40 執行，緊接在 [Q3 完整實驗](../q3-full-rtx5090/README.md) 之後，同一個分支、同一個執行檔。設定檔 `experiments/q3-hybrid-active.json` 是 `q3-full.json` 裡所有混合版本（`--build lock --threads 16`）的組合，唯一的差別是 `environment` 多了 `OMP_WAIT_POLICY=active`：132 次執行（錯誤驗證 12 次、計時 24 組 × 5 次重複），沒有 ncu。

## 為什麼要跑

混合版本每一步是：CPU 以 16 執行緒建樹 → CPU 循序計算質心（`com_seq`）→ GPU 計算受力。循序質心計算與 GPU 受力計算時，其他 15 個 OpenMP 執行緒閒置，核心進入省電狀態，下一步建樹要重新喚醒。這和 Q1 的情況相同：Q1 的 lock 16 執行緒建樹在 EPP 為 `balance_performance` 時從 5.0 毫秒變成 10.7 毫秒，加上 `OMP_WAIT_POLICY=active` 後恢復（見分支 `feat/q1-q4-com-5090-results` 的 `docs/results/q1-full/analysis.md`）。

## 結果（N = 10⁶，毫秒，預設 → active）

三種分布的範圍：

| `--force` | CPU 建樹 | CPU 質心計算 | GPU 受力計算 | 整步 |
|---|---|---|---|---|
| `seq` | 10.9–11.6 → 4.5–5.2 | 36.0–46.1 → 37.7–46.6 | 不變 | 105.9–163.5 → 100.4–159.5 |
| `sort` | 6.3–7.4 → 2.3–2.8 | 16.5–16.6 → 17.0–17.2 | 不變 | 41.8–61.9 → 38.4–58.8 |
| `warp` | 10.9–11.5 → 4.4–5.3 | 36.1–45.8 → 37.7–46.6 | 不變 | 106.7–123.2 → 102.7–117.5 |
| `sort+warp` | 5.9–6.3 → 2.2–2.7 | 16.5–16.7 → 17.0–17.2 | 不變 | 31.9–36.4 → 29.0–33.2 |

`sort+warp` 隨 N 的整步時間（毫秒，預設 → active）：

| N | plummer | uniform |
|---|---|---|
| 10⁴ | 1.72 → 1.43 | 1.27 → 1.07 |
| 3×10⁴ | 2.74 → 2.29 | 2.12 → 1.67 |
| 10⁵ | 4.88 → 4.21 | 4.43 → 3.49 |
| 3×10⁵ | 11.30 → 10.59 | 10.01 → 8.99 |
| 10⁶ | 36.37 → 33.17 | 31.93 → 28.99 |
| 3×10⁶ | 102.2 → 99.1 | 92.1 → 90.2 |
| 10⁷ | 334.6 → 341.8 | 297.0 → 302.6 |

CPU 建樹與質心計算是 `parts.csv` 的 `build: cpu tree build` 與 `com: cpu centre of mass`，整步與受力計算是 `steps.csv`，都是每次執行的中位數再取 5 次重複的中位數。

- **CPU 建樹快 2.2 到 2.7 倍**。沒有 `sort` 時 11.6 → 5.2 毫秒（plummer），和 Q1 的 lock 16 執行緒（10.7 → 5.0 毫秒）一致；有 `sort` 時粒子已在 GPU 上依 Morton 順序排好，建樹更快。
- **循序質心計算慢 1% 到 5%**：其他核心持續運作，壓低了單一核心的加速頻率。
- **整步**：N ≤ 10⁵ 快 14% 到 21%，N = 10⁶ 快 2% 到 9%（`sort+warp` 為 8% 到 9%）；N = 10⁷ 慢 2%，因為建樹只快 9% 到 15%（31.0 → 28.2、26.8 → 22.7 毫秒），而質心計算（約 170 毫秒）慢了 3% 到 4%。
- **結論不變**：N = 10⁶、`sort+warp` 時全 GPU 比混合版本快 3.5–4.7 倍，加上 active 後是 3.2–4.3 倍。但預設設定下的混合版本 CPU 建樹時間被高估約 2.5 倍，報告混合版本的分段時間時要註明。
- 混合版本最大的部分是循序的 CPU 質心計算（N = 10⁶、有 `sort` 時約 16.5 毫秒，約占整步一半）。

## 穩定性與干擾

24 組計時設定，5 次重複的整步時間之變異係數中位數 0.7%；N ≥ 10⁵ 最大 1.5%。plummer、N = 3×10⁴ 有一次重複明顯偏慢（3.87 毫秒，其餘 2.15–2.44 毫秒），變異係數 28%。`load.log` 中沒有其他程式使用 GPU 或超過 10% CPU。

## 檔案

| 檔案 | 內容 |
|---|---|
| `steps.csv`、`parts.csv` | 132 次執行 |
| `gpu-monitor.csv`、`cpu-monitor.csv` | 每秒的 GPU／CPU 時脈、功耗、溫度（`scripts/monitor.sh`） |
| `load.log` | 每 30 秒的系統負載、最忙的 3 個程式與使用 GPU 的程式 |
| `meta.json` | `run_q3.py` 的 meta（`compiler` 欄同樣不正確，實際是 g++ 13.4.0） |
| `q3-hybrid-active-rtx5090.log` | 執行輸出 |

環境紀錄見 [`../q3-full-rtx5090/system.txt`](../q3-full-rtx5090/system.txt)。`python3 scripts/analyze_q3.py` 可以產生這組的 `switches.csv` 與分段時間表；它沒有 CPU 設定，N 掃描的表只有混合版本一欄。

## 重現

```bash
nohup scripts/monitor.sh results/q3-hybrid-active -- \
  python3 scripts/run_q3.py --config experiments/q3-hybrid-active.json --output results/q3-hybrid-active \
  > results/q3-hybrid-active.log 2>&1 &
```
