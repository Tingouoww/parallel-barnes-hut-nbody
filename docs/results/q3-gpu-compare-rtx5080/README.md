# Q3 GPU 比較：RTX 5080 + Core Ultra 7 265K

2026-12-08 執行，設定檔 `experiments/q3-gpu-compare.json`（從 Q3 抽出代表性案例，供與 RTX 5090 + 265K 比較）。
commit 2d4516c，另加 `run_q3.py` 對 Blackwell DRAM 指標名稱的修正與兩支記錄腳本（尚未提交）。

## 檔案

| 檔案 | 內容 |
|---|---|
| `steps.csv`、`parts.csv` | 156 次執行（錯誤驗證 16 次、計時 28 組 × 5 次重複） |
| `ncu.csv`、`ncu/*.ncu-rep` | 8 個 Nsight Compute profile（另外補跑，見下方） |
| `summary.md`、`switches.csv`、`scaling.csv`、`ncu-summary.csv` | `analyze_q3.py` 的輸出（本機沒裝 matplotlib，沒有圖） |
| `system.txt` | 完整環境紀錄（`scripts/system_info.sh`） |
| `gpu-monitor.csv`、`cpu-monitor.csv` | 實驗期間每秒的 GPU／CPU 時脈、功耗、溫度（`scripts/monitor.sh`） |
| `meta.json`、`meta-ncu.json` | 計時階段與 ncu 階段各自的 meta |

## 環境

| 項目 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 5080，16 GB（GB203，sm_120），VBIOS 98.03.3B.C0.3E |
| GPU 功耗上限 | 360 W（預設；可調 250–400 W） |
| GPU 時脈上限 | SM 3090 MHz，記憶體 15001 MHz；persistence mode 關閉 |
| PCIe | Gen5 x16（目前連線 Gen5 x16） |
| CPU | Intel Core Ultra 7 265K（8P + 12E，20 執行緒，無 HT），cpufreq 回報 P 核最高 4.9／5.0 GHz、E 核 4.6 GHz |
| CPU 調速 | intel_pstate，governor `powersave`、EPP `balance_performance`、turbo 開啟 |
| 主機板／BIOS | ASUS ROG STRIX Z890-F GAMING WIFI，BIOS 0703 |
| RAM | 64 GB DDR5，2 × 32 GB Kingston KF560C30-32（雙 rank），雙通道（ChannelA-DIMM1、ChannelB-DIMM1），**實際運作 4800 MT/s、1.1 V**；這組記憶體標示 DDR5-6000 CL30，XMP／EXPO 沒有開啟 |
| OS | Ubuntu 24.04.5 LTS，kernel 6.8.0-151-generic |
| 驅動 | NVIDIA 580.196.07（CUDA 13.0 runtime 能力） |
| 編譯 | CUDA Toolkit 12.9（V12.9.86），`-arch=sm_120 -O3`；g++ 13.3.0 `-O3 -fopenmp`；單精度 |
| Nsight Compute | 2025.2.1.0 |
| OpenMP | `OMP_PLACES=cores`、`OMP_PROC_BIND=close`，16 執行緒 |

## 實驗期間的時脈

- GPU（使用率 ≥ 50% 的 134 個取樣）：SM 時脈中位數 2850 MHz（最低 2287、最高 2857），記憶體固定 14801 MHz；功耗中位數 252 W、最高 317 W；溫度中位數 59 °C、最高 72 °C。
- 降頻原因：127 個取樣為 0（無），7 個為 0x4（SW power cap）；沒有溫度降頻。
- CPU：P 核最高 5465 MHz、E 核最高 4665 MHz（大部分時間 GPU 在算，CPU 閒置，中位數沒有意義）。
- 計時階段 12:18:56–12:22:52，約 4 分鐘。
- 背景程式：Xorg、gnome-shell（GPU 同時接顯示器）、RustDesk（遠端連線）、VS Code；實驗前 CPU 與 GPU 使用率約 1%。

## 穩定性

28 組計時設定，5 次重複的整步時間中位數之變異係數：中位數 0.7%。N = 10⁴（每步 1–3 ms）最大，12.5%；N ≥ 10⁵ 都在 3% 以內。

## ncu 補跑

第一次執行在 ncu 階段停下：Blackwell 沒有 `dram__bytes_read.sum`，名稱改為 `dram__bytes_op_read.sum`（GB202／RTX 5090 相同）。
修正 `run_q3.py` 後以只含 ncu 的設定（同一份設定、switches 與 scaling 的分布清空）另外輸出（`results/q3-gpu-compare-rtx5080-ncu/`，未提交），
再把 `ncu.csv` 與 `ncu/` 複製到這裡；兩次執行的輸出在 `q3-gpu-compare-rtx5080.log`、`q3-gpu-compare-rtx5080-ncu.log`。計時資料不受影響；`meta.json` 因中斷而沒有 `finished` 欄位。

## 在 RTX 5090 機器上重現

```bash
rm -f bh && make CUDA=1 && make test-cuda
scripts/system_info.sh results/system-rtx5090.txt
scripts/monitor.sh results/q3-gpu-compare-rtx5090 -- \
  python3 scripts/run_q3.py --config experiments/q3-gpu-compare.json --output results/q3-gpu-compare-rtx5090
python3 scripts/analyze_q3.py results/q3-gpu-compare-rtx5090
```

比較前確認兩台的驅動、CUDA Toolkit、GPU 功耗上限、CPU governor／EPP 與 RAM 設定一致，否則記錄差異。
RAM 速度（本機 4800 MT/s，未開 XMP）主要影響 CPU 端：混合版本的 CPU 建樹與質心計算、主機與裝置間的傳輸，以及 CPU 基準；
全 GPU 流程的時間幾乎不受影響。
