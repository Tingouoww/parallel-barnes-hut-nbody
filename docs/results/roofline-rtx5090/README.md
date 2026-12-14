# Roofline：RTX 5090 上的 CUDA kernel（#18）

2026-12-14 在 nol-5090 執行，commit 2f0b8b9（`feat/q1-q4-rerun-config`，程式碼與 main 相同），g++ 13.4.0 加 CUDA 12.9，Nsight Compute 2025.2.1，單精度，θ = 0.5，`--build gpu`。

```bash
make -B CUDA=1 CXX=g++-13 NVCC="nvcc -ccbin g++-13"
python3 scripts/run_roofline.py --output results/roofline          # 約 32 分鐘
python3 scripts/run_roofline.py --output results/roofline --plot   # 只重畫圖表
```

量第 2 步的 kernel：受力 kernel 量四種 `--force` × 三種分布 × N = 10⁶、10⁷；建樹與排序 kernel 只在 `sort+warp` 那次量。ncu 把時脈鎖在基準頻率（SM 約 2.01 GHz），峰值也取自同一份報告：FP32 87.5 TFLOP/s、DRAM 1.76 TB/s、L2 5.58 TB/s、L1 43.8 TB/s。

## 檔案

- `roofline.csv`：每次執行、每個 kernel 一列的原始計數；`summary.md`：換算後的使用率與 arithmetic intensity
- `roofline-<分布>-n<N>.png`：受力 kernel 的 roofline
- `stalls/*.json`：受力 kernel 的 warp stall 分布（WarpStateStats）
- `.ncu-rep` 共約 30 MB，沒有放進 repo，在 nol-5090 的 `~/mizu/pp-bh-5090/results/roofline/ncu/`

## 結果（plummer，N = 10⁷）

| `--force` | 時間 ms | FP32 | DRAM | L2 | L1 | 指令發出率 | 每個指令的 warp 延遲（cycle） | 其中 long scoreboard |
|---|---|---|---|---|---|---|---|---|
| `seq` | 1769.6 | 0.5% | 18.9% | 43.7% | 13.2% | 7.2% | 131.9 | 115.7 |
| `sort` | 433.2 | 2.0% | 0.2% | 47.0% | 16.1% | 15.6% | 56.1 | 49.6 |
| `warp` | 1262.9 | 9.1% | 19.1% | 27.6% | 15.7% | 49.3% | 19.7 | 12.9 |
| `sort+warp` | 120.5 | 10.2% | 0.4% | 24.8% | 17.9% | 55.9% | 15.9 | 8.8 |

百分比都是相對於峰值。三種分布與兩個 N 的趨勢相同。

- **四種受力 kernel 都沒有碰到 roofline 的任何一條線**：FP32 最高約 10%，DRAM 頻寬最高 28%，L2 頻寬最高 48%。所以「未排序是 DRAM 頻寬瓶頸」與「`sort+warp` 變成 compute bound」都不成立。
- **主要在等記憶體載入**：long scoreboard（等 L1／L2／DRAM 的載入）占 `seq` 每個指令延遲的 88%、`sort+warp` 的 55%。瓶頸是不規則走訪的延遲，不是頻寬。
- **sort 在 N = 10⁶ 也快約 3 倍，但那時 DRAM 使用率四種都低於 1%**，所以好處不只是少讀 DRAM；等待時間由 98.8 降到 51.9 cycle。
- **建樹與排序的 kernel 不是同一種瓶頸**（N = 10⁷）：`gather_kernel`、`count_nodes` 的 DRAM 頻寬約 80%，是 memory bound；`scatter` 約 47%。radix sort 最花時間的 `digit_ranks`（10.6 ms）DRAM 只有 4%，不是 memory bound。

## 限制

- FLOP 只算 FADD、FMUL、FFMA，平方根與倒數（MUFU）不計，所以 FP32 使用率略為低估。
- 樹走訪有大量整數與比較指令，FP32 的峰值本來就達不到，指令發出率是較好的參考。
