# Q3 GPU 比較：RTX 5090 + Core Ultra 7 265K

2026-12-09 執行，設定檔 `experiments/q3-gpu-compare.json`（與 [RTX 5080 的結果](../q3-gpu-compare-rtx5080/README.md) 相同的代表性案例）。
分支 `exp/rtx5090-q3`，從 `exp/rtx5080-q3`（commit 9e31d41）分出，程式與腳本未修改；`git_dirty` 只是因為工作目錄有尚未提交的 Q1、Q2 結果檔。

## 檔案

| 檔案 | 內容 |
|---|---|
| `steps.csv`、`parts.csv` | 156 次執行（錯誤驗證 16 次、計時 28 組 × 5 次重複） |
| `ncu.csv`、`ncu/*.ncu-rep` | 8 個 Nsight Compute profile（與計時同一次執行） |
| `summary.md`、`switches.csv`、`scaling.csv`、`ncu-summary.csv` | `analyze_q3.py` 的輸出 |
| `switches.png`、`scaling.png`、`ncu.png` | `analyze_q3.py` 的圖 |
| `system.txt` | 完整環境紀錄（`scripts/system_info.sh`），最後補上實際使用的編譯器與 `sudo dmidecode -t memory`（已刪除序號） |
| `gpu-monitor.csv`、`cpu-monitor.csv` | 實驗期間每秒的 GPU／CPU 時脈、功耗、溫度（`scripts/monitor.sh`），涵蓋計時與 ncu 兩個階段 |
| `meta.json` | `run_q3.py` 的 meta |
| `q3-gpu-compare-rtx5090.log` | 執行輸出 |

**`meta.json` 的 `compiler` 欄不正確**：它記錄的是系統預設的 `g++ --version`（11.4.0），實際的 `bh` 是用 g++ 13.4.0 編譯的（`readelf -p .comment bh` 為 `GCC: (Ubuntu 13.4.0-6ubuntu1~22~ppa2) 13.4.0`）。`system.txt` 的 software 段同理，以最後補上的「compiler actually used for Q3」為準。

## 環境

| 項目 | 值 | 與 5080 |
|---|---|---|
| GPU | NVIDIA GeForce RTX 5090，32 GB（GB202，sm_120），VBIOS 98.02.2E.80.8A | — |
| GPU 功耗上限 | 575 W（預設；最高 600 W） | 各為預設值 |
| GPU 時脈上限 | SM 3090 MHz，記憶體 14001 MHz；persistence mode 關閉 | — |
| PCIe | Gen5 x16 | 相同 |
| CPU | Intel Core Ultra 7 265K（8P + 12E，20 執行緒，無 HT），cpufreq 回報 P 核最高 4.9／5.0 GHz、E 核 4.6 GHz | 相同 |
| CPU 調速 | intel_pstate，governor `powersave`、EPP `balance_performance`、turbo 開啟 | 相同（EPP 原為 `performance`，實驗前改成一致） |
| 主機板／BIOS | ASUS ROG STRIX Z890-F GAMING WIFI，**BIOS 2302**（2025-12-09） | 主機板相同，BIOS 不同（5080 為 0703） |
| RAM | 64 GB DDR5，2 × 32 GB Kingston KF560C30-32（雙 rank），雙通道，**實際運作 4800 MT/s**；XMP／EXPO 沒有開啟 | 相同 |
| OS | **Ubuntu 22.04.5 LTS**，kernel 6.8.0-149-generic | 不同（5080 為 24.04.5，6.8.0-151） |
| 驅動 | NVIDIA 580.196.07（CUDA 13.0 runtime 能力） | 相同 |
| 編譯 | CUDA Toolkit 12.9（V12.9.86），`-arch=sm_120 -O3`；**g++ 13.4.0** `-O3 -fopenmp`（host 與 nvcc `-ccbin` 都是）；單精度 | g++ 不同（5080 為 13.3.0） |
| Nsight Compute | 2025.2.1.0 | 相同 |
| ncu 權限 | `NVreg_RestrictProfilingToAdminUsers=0`（原本只限 root） | — |
| OpenMP | `OMP_PLACES=cores`、`OMP_PROC_BIND=close`，16 執行緒 | 相同 |

編譯命令（系統預設 g++ 為 11.4.0，另外安裝 g++-13，`-B` 避免沿用以 g++ 11 編好的物件檔）：

```bash
make -B CUDA=1 CXX=g++-13 NVCC="nvcc -ccbin g++-13"
make -B CUDA=1 CXX=g++-13 NVCC="nvcc -ccbin g++-13" test-cuda
```

## 實驗期間的時脈

- 計時階段 17:11:44–17:14:35，約 3 分鐘；ncu 階段到 17:17:24。
- GPU，計時階段（使用率 ≥ 50% 的 63 個取樣）：SM 時脈中位數 2835 MHz（最低 2775、最高 2895），記憶體 13801–14001 MHz；功耗中位數 525 W、最高 549 W；溫度中位數 60 °C、最高 67 °C。
- 降頻原因：38 個取樣為 0x4（SW power cap），25 個為 0（無）；沒有溫度降頻。5090 在計時階段經常碰到功耗上限（5080 為 134 個中 7 個）。
- ncu 階段 SM 時脈多半固定在 2010 MHz：這是 ncu 預設把時脈鎖在基礎時脈（`--clock-control base`），不影響計時資料。
- CPU：P 核最高 5500 MHz、E 核最高 4749 MHz。
- 背景程式：Xorg、gnome-shell（GPU 同時接顯示器）、RustDesk、VS Code（Remote-SSH 伺服器端）、FortiClient 排程程式（`fctsched`）；AnyDesk 服務在實驗前停止。實驗前 CPU 使用率約 1%，GPU 為 0%（P8）。

## 穩定性

28 組計時設定，5 次重複的整步時間中位數之變異係數：中位數 0.5%。最大 3.2%（plummer、N = 10⁴、混合 `sort+warp`，每步約 2 ms）；其餘都在 3% 以內。

## 與 RTX 5080 的對照

16 組開關比較的 p99 誤差與每粒子交互作用次數和 5080 完全相同，兩台計算的是同一個問題。整步時間（毫秒，5 次重複的中位數）：

| 設定 | N | 5080 | 5090 | 5080／5090 |
|---|---|---|---|---|
| 全 GPU `seq` | 10⁶ | 173.14 | 110.00 | 1.57x |
| 全 GPU `sort+warp` | 10⁶ | 20.52 | 10.59 | 1.94x |
| 混合 `sort+warp` | 10⁶ | 47.81 | 36.34 | 1.32x |
| CPU 16 執行緒 | 10⁶ | 623.68 | 600.21 | 1.04x |
| 全 GPU `seq` | 10⁷ | 2818.90 | 1353.89 | 2.08x |
| 全 GPU `sort+warp` | 10⁷ | 208.46 | 104.13 | 2.00x |
| 混合 `sort+warp` | 10⁷ | 457.40 | 335.82 | 1.36x |
| 全 GPU `sort+warp` | 10⁴ | 1.24 | 1.24 | 1.00x |

- 受力計算在 N = 10⁶ 快 1.5–2.0 倍，`warp` 與 `sort+warp` 的差距最大；N = 10⁴ 兩台相同，時間主要是固定開銷。
- 混合版本的整步時間只快 1.25–1.5 倍：受力計算變快，但 CPU 上的建樹與質心計算不受 GPU 影響，占整步的比例變大。
- CPU 基準與混合版本的 CPU 質心計算在這台快 3–10%。兩台 CPU 與 RAM 設定相同，可能來自 g++ 13.4 對 13.3、OS 或 BIOS 版本，未進一步驗證。

## 在這台重現

```bash
git switch exp/rtx5090-q3
make -B CUDA=1 CXX=g++-13 NVCC="nvcc -ccbin g++-13" && make -B CUDA=1 CXX=g++-13 NVCC="nvcc -ccbin g++-13" test-cuda
scripts/system_info.sh results/system-rtx5090.txt
nohup scripts/monitor.sh results/q3-gpu-compare-rtx5090 -- \
  python3 scripts/run_q3.py --config experiments/q3-gpu-compare.json --output results/q3-gpu-compare-rtx5090 \
  > results/q3-gpu-compare-rtx5090.log 2>&1 &
python3 scripts/analyze_q3.py results/q3-gpu-compare-rtx5090
```
