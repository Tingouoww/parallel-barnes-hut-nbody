# Q3 CPU 基準加上 OMP_WAIT_POLICY=active：Core Ultra 7 265K

2026-12-15 10:07–10:12 在 nol-5090 執行，用 [Q3 完整實驗](../q3-full-rtx5090/README.md) 同一個 commit（`d1c34c8`，分支 `exp/rtx5090-q3`）。只跑 `q3-full.json` 中 N 掃描的 CPU 16 執行緒基準（`--backend omp --build morton --com level --force guided --threads 16`，uniform 與 plummer，N = 10⁴ 到 3×10⁶），兩份設定檔：

| 資料夾 | 設定檔 | `environment` | 時間 |
|---|---|---|---|
| `q3-cpu-active-rtx5090/` | `experiments/q3-cpu-active.json` | 加上 `OMP_WAIT_POLICY=active` | 10:07:27–10:09:40 |
| [`q3-cpu-default-rtx5090/`](../q3-cpu-default-rtx5090/) | `experiments/q3-cpu-default.json` | 與 `q3-full` 相同（對照） | 10:09:41–10:12:03 |

兩份各 60 次執行（12 組 × 5 次重複），θ、步數、種子、重複次數與執行順序的種子都和 `q3-full.json` 相同。

## 為什麼要跑

[混合版本的對照](../q3-hybrid-active-rtx5090/README.md)只讓混合版本加上 `OMP_WAIT_POLICY=active`。CPU 基準每個階段（bbox、建樹、`com_level`、受力、積分）都是平行的，原本推測執行緒不會閒置到睡著、不受這個設定影響，這組實驗是用來驗證這個推測。結果推測不成立。

## 結果

整步時間（毫秒，每次執行取量測步的中位數，再取 5 次重複的中位數；變化是 active 對同一時段的預設）：

| N | plummer：`q3-full` / 預設 / active | 變化 | uniform：`q3-full` / 預設 / active | 變化 |
|---|---|---|---|---|
| 10⁴ | 3.80 / 3.80 / 3.22 | −15% | 2.04 / 2.16 / 2.09 | −3% |
| 3×10⁴ | 12.12 / 12.06 / 10.67 | −12% | 5.89 / 5.98 / 5.33 | −11% |
| 10⁵ | 47.44 / 48.84 / 40.23 | −18% | 23.63 / 23.00 / 18.40 | −20% |
| 3×10⁵ | 135.7 / 134.4 / 136.3 | +1% | 70.07 / 76.39 / 62.41 | −18% |
| 10⁶ | 600.6 / 604.1 / 532.6 | −12% | 285.2 / 283.2 / 241.2 | −15% |
| 3×10⁶ | 2393 / 2392 / 2190 | −8% | 1044 / 1037 / 946.9 | −9% |

受力計算階段（毫秒，預設 → active）：

| N | plummer | uniform |
|---|---|---|
| 10⁶ | 588 → 520（−12%） | 269 → 233（−13%） |
| 3×10⁶ | 2341 → 2148（−8%） | 994 → 898（−10%） |

- **對照組重現了 `q3-full`**：12 組中 10 組差距在 ±3% 以內，uniform N = 3×10⁵ 差 +9%、10⁴ 差 +6%（這兩組的預設執行本身不穩定，見下節）。所以和 `q3-full` 的差異來自 `OMP_WAIT_POLICY`，不是不同天執行。
- **加上 active 後整步快 8% 到 20%**（N ≥ 3×10⁴），例外是 plummer N = 3×10⁵ 前後都是約 135 毫秒，5 次重複都很穩定（133–137 對 135–140 毫秒），原因不明。
- **受力計算本身也快 8% 到 13%**，所以至少在這個設定下，「受力階段所有執行緒都在工作、不受閒置核心影響」不成立（Q4 的設定不受影響，見下節）。受力計算占整步 78% 到 98%（N ≥ 10⁶ 為 95% 以上），整步的改善主要來自這裡。原因還不清楚：`cpu-monitor.csv` 每秒取樣一次，太粗，看不出階段內的時脈變化。只能看到預設執行中，有 15% 的取樣至少一個使用中核心低於 2 GHz，active 是 5%。
- **GPU 對 CPU 的倍數**（全 GPU `sort+warp` 用 `q3-full`）：

  | N | GPU `sort+warp` 對 CPU 16 執行緒：`q3-full` → active | 混合 `sort+warp`（active）對 CPU active |
  |---|---|---|
  | 10⁶ | 42–57 → 36–51 倍 | 8.3–16.1 倍 |
  | 3×10⁶ | 52–79 → 47–72 倍 | 10.5–22.1 倍 |

  結論不變，但報告中 GPU 對 CPU 的倍數應該用 active 的基準。循序版本只用一個執行緒，全 GPU（`--build gpu`）不使用 OpenMP 多執行緒，兩者都不受這個設定影響，沿用 `q3-full`。
- Q2、Q4 的 CPU 受力時間也是在預設等待策略下量的。Q4 另外實測過不受影響（下節）；Q2 沒有驗證，報告要寫成限制。

## Q4 的設定不受影響

Q4（#24 的 [`q4-full`](../q4-full/analysis.md)）同樣沒有加 `OMP_WAIT_POLICY=active`，但它的設定是 `--build lock --com level --force dynamic --force-order morton --chunk 256`，和這裡的 CPU 基準（`--build morton --force guided`）不同。2026-12-15 13:43 在 nol-5090 另外手動比較（機器閒置，load average 0.34）：plummer、N = 10⁶、θ = 0.5 與 1.0、1／8／16 執行緒，`--steps 4 --warmup 1`，每組預設與 active 交錯各跑 3 次，用同一份原始碼以 g++ 13.4.0 編譯。原始紀錄在 `q4-wait-policy-check.csv`（受力階段每步時間的中位數，秒）。

| θ | 執行緒 | 受力（毫秒，預設 → active） | 平行效率 |
|---|---|---|---|
| 0.5 | 8 | 965 → 966（+0.1%） | 97% → 96% |
| 0.5 | 16 | 584 → 578（−1.1%） | 80% → 80% |
| 1.0 | 8 | 166 → 165（−0.8%） | 95% → 95% |
| 1.0 | 16 | 104 → 105（+1.0%） | 76% → 75% |

差距都在 ±1% 以內，16 執行緒的效率也和 `q4-full` 一致（θ = 0.5 為 80–83%、θ = 1.0 為 75–77%），所以 Q4 不需要重跑。等待策略的影響和設定有關，原因還不清楚：這裡的 CPU 基準用 morton 建樹與 guided 受力，Q4 用 lock 與 dynamic。Q2 也有 guided，是否受影響沒有驗證。

## 穩定性與干擾

5 次重複的整步時間之變異係數中位數：預設 5.2%，active 1.4%。最大的都是 plummer N = 10⁴（55.7% 與 33.0%），這組每步約 3 毫秒，容易受干擾。加上 active 後各次重複明顯一致，例如 uniform N = 3×10⁵ 從 69.6–79.2 毫秒變成 61.3–63.4 毫秒。

執行前確認機器閒置（10:03 load average 0.39，最忙的程式 CPU 使用率 3.9%），開始時的 load average 1.09 來自前一分鐘的編譯。這次沒有記錄 `load.log`。兩份是先後跑的，不是交錯執行；對照組和前一天的 `q3-full` 一致，表示這段時間沒有明顯的漂移。執行時 EPP 為 `balance_performance`、governor 為 `powersave`。

## 檔案

每個資料夾：

| 檔案 | 內容 |
|---|---|
| `steps.csv`、`parts.csv` | 60 次執行 |
| `gpu-monitor.csv`、`cpu-monitor.csv` | 每秒的 GPU／CPU 時脈、功耗、溫度（`scripts/monitor.sh`） |
| `meta.json` | `run_q3.py` 的 meta。`compiler` 欄記成 g++ 11.4.0，原因同 #14：`d1c34c8` 讀的是系統預設的 `g++ --version`，實際執行檔是 g++ 13.4.0 編的（`readelf -p .comment bh`：`GCC: (Ubuntu 13.4.0-6ubuntu1~22~ppa2) 13.4.0`）。`git_dirty` 為 true 只是因為這兩份設定檔當時還沒有加入版本控制，原始碼和 `d1c34c8` 相同 |
| `q3-cpu-*-rtx5090.log` | 執行輸出 |

`q4-wait-policy-check.csv` 只在這個資料夾：Q4 設定的等待策略對照（見上節），36 次手動執行。

環境紀錄見 [`../q3-full-rtx5090/system.txt`](../q3-full-rtx5090/system.txt)。`python3 scripts/analyze_q3.py docs/results/q3-cpu-active-rtx5090` 可以產生這組的 `scaling.csv`；它只有 CPU 設定，加速比欄位只有對自己的 1.0，上面的倍數是另外和 `q3-full`、`q3-hybrid-active` 的 `scaling.csv` 相除得到。

## 重現

在分支 `exp/rtx5090-q3`（`d1c34c8`）：

```bash
export PATH=/usr/local/cuda/bin:$PATH
make -B CUDA=1 CXX=g++-13 NVCC="nvcc -ccbin g++-13"
mkdir -p results
for v in active default; do
  scripts/monitor.sh results/q3-cpu-$v -- \
    python3 scripts/run_q3.py --config experiments/q3-cpu-$v.json --output results/q3-cpu-$v \
    > results/q3-cpu-$v.log 2>&1
done
```
