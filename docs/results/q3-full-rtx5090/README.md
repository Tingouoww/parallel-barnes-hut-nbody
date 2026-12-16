# Q3 完整實驗：RTX 5090 + Core Ultra 7 265K

2026-12-14 執行，設定檔 `experiments/q3-full.json`（未修改）。分支 `exp/rtx5090-q3`（commit d1c34c8），程式與腳本未修改，`git_dirty` 為 false。機器與編譯方式和 [代表性案例的結果](../q3-gpu-compare-rtx5090/README.md)（PR #14）相同。

緊接著另外跑了一組對照：混合版本只多加 `OMP_WAIT_POLICY=active`，結果見 [q3-hybrid-active-rtx5090](../q3-hybrid-active-rtx5090/README.md)。

## 檔案

| 檔案 | 內容 |
|---|---|
| `steps.csv`、`parts.csv` | 434 次執行（錯誤驗證 24 次、計時 82 組 × 5 次重複） |
| `ncu.csv`、`ncu/*.ncu-rep` | 36 個 Nsight Compute profile（3 種分布 × N = 10⁵、10⁶、10⁷ × 4 種 `--force`） |
| `summary.md`、`switches.csv`、`scaling.csv`、`ncu-summary.csv` | `analyze_q3.py` 的輸出 |
| `switches.png`、`scaling.png`、`ncu.png` | `analyze_q3.py` 的圖 |
| `system.txt` | 完整環境紀錄（`scripts/system_info.sh`），最後補上實際使用的編譯器；沒有 sudo，所以沒有 dmidecode 的記憶體資訊 |
| `gpu-monitor.csv`、`cpu-monitor.csv` | 實驗期間每秒的 GPU／CPU 時脈、功耗、溫度（`scripts/monitor.sh`），涵蓋計時與 ncu 兩個階段 |
| `load.log` | 每 30 秒的系統負載、最忙的 3 個程式，以及正在使用 GPU 的程式 |
| `meta.json` | `run_q3.py` 的 meta |
| `q3-full-rtx5090.log` | 執行輸出 |

**`meta.json` 的 `compiler` 欄不正確**：它記錄的是系統預設的 `g++ --version`（11.4.0），實際的 `bh` 是用 g++ 13.4.0 編譯的（`system.txt` 最後的 `readelf -p .comment bh`）。

## 環境

與 PR #14 相同：RTX 5090（驅動 580.196.07）、CUDA 12.9、Nsight Compute 2025.2.1.0、g++ 13.4.0、EPP `balance_performance`、`OMP_PLACES=cores`、`OMP_PROC_BIND=close`，CPU 設定用 16 執行緒。執行前確認機器閒置（負載 0.00、沒有其他 GPU 程式）。

```bash
export PATH=/usr/local/cuda/bin:$PATH
make CUDA=1 CXX=g++-13 NVCC="nvcc -ccbin g++-13" test-cuda      # 189 passed
make -B -j CUDA=1 CXX=g++-13 NVCC="nvcc -ccbin g++-13"
make CUDA=1 CXX=g++-13 NVCC="nvcc -ccbin g++-13" test           # 393 passed
```

## 實驗期間的時脈與干擾

- 計時階段 22:08:44–22:30:34，約 22 分鐘；ncu 階段到 22:38:23。
- GPU，計時階段（使用率 ≥ 50% 的 141 個取樣）：SM 時脈中位數 2880 MHz（最低 2295、最高 2895），記憶體 13801–14001 MHz；功耗中位數 427 W、最高 568 W；溫度中位數 56 °C、最高 65 °C。
- 降頻原因：58 個取樣為 0x4（SW power cap），83 個為 0（無）；沒有溫度降頻。
- ncu 階段 SM 時脈多半固定在 2010 MHz，是 ncu 預設把時脈鎖在基礎時脈，不影響計時資料。
- CPU：cpu0–7 最高 5.4–5.5 GHz（P 核），cpu8–19 最高 4.6–4.7 GHz（E 核）。`OMP_PLACES=cores`、`OMP_PROC_BIND=close` 時前 8 個執行緒在 P 核。
- 背景程式：Xorg、gnome-shell、Chrome、VS Code 伺服器端，各不到 5% CPU。22:21 有人開啟 RustDesk 遠端桌面，那一次取樣占 70% CPU 並使用 GPU；前後的取樣都沒有它。其餘時間沒有其他程式使用 GPU 或超過 10% CPU（`ncu` 是實驗本身）。

## 穩定性

82 組計時設定，5 次重複的整步時間之變異係數：中位數 0.5%。N ≥ 10⁵ 時最大 7.6%（uniform、N = 10⁶、CPU 16 執行緒）；全部最大 11.7%（plummer、N = 3×10⁴、CPU 16 執行緒，每步約 13 毫秒）。

## 與 PR #14 的對照

共同的 16 組開關比較（4 個階段）與 15 組 N 掃描，差距都在 ±6% 以內，受力計算在 −1% 到 +3%。整步時間（plummer，毫秒）：

| 設定 | N | PR #14 | 這次 |
|---|---|---|---|
| 全 GPU `seq` | 10⁶ | 110.00 | 112.16 |
| 全 GPU `sort+warp` | 10⁶ | 10.59 | 10.50 |
| 混合 `sort+warp` | 10⁶ | 36.34 | 36.37 |
| CPU 16 執行緒 | 10⁶ | 600.21 | 600.62 |
| 全 GPU `seq` | 10⁷ | 1353.89 | 1338.25 |
| 全 GPU `sort+warp` | 10⁷ | 104.13 | 105.19 |
| 混合 `sort+warp` | 10⁷ | 335.82 | 334.55 |
| 全 GPU `sort+warp` | 10⁴ | 1.24 | 1.24 |

## 主要結果

完整表格見 `summary.md`。

- **受力計算的開關（N = 10⁶，全 GPU）**：`sort` 快 3.2–3.6 倍；`warp` 單獨只有 0.95–1.73 倍，因為每粒子交互作用次數變成 10 到 21 倍；兩者合用快 9.8–12.6 倍，交互作用次數只多 1.4–1.9 倍。混合版本的受力計算時間與全 GPU 相近。
- **全 GPU 與混合版本（N = 10⁶，`sort+warp`）**：整步 6.7–10.5 毫秒對 32–36 毫秒，全 GPU 快 3.5–4.7 倍。混合版本的時間主要在 CPU：循序的質心計算約 16.5 毫秒、16 執行緒建樹約 6 毫秒（加上 `OMP_WAIT_POLICY=active` 後約 2.5 毫秒，見對照組）。
- **GPU 對 CPU**：全 GPU `sort+warp` 在 N = 10⁶ 是 16 執行緒 CPU 的 42 倍（uniform）與 57 倍（plummer），N = 3×10⁶ 是 52 倍與 79 倍，是循序版本的約 1350 倍。N = 10⁷ 每步 70 與 105 毫秒。
- **Nsight Compute（N = 10⁷）**：`sort` 讓受力 kernel 從 DRAM 讀取的量從 300 到 540 GB 降到 1 GB 以下，L2 命中率從 79–93% 升到 99.8–99.9%；`warp` 的分支效率 99.98%、每次記憶體請求 1 個 sector，但指令數是 `seq` 的 4.5 到 7.4 倍，要和 `sort` 合用才有好處。

## 在這台重現

```bash
git switch exp/rtx5090-q3
export PATH=/usr/local/cuda/bin:$PATH
make -B CUDA=1 CXX=g++-13 NVCC="nvcc -ccbin g++-13"
scripts/system_info.sh results/system.txt
nohup scripts/monitor.sh results/q3-full -- \
  python3 scripts/run_q3.py --config experiments/q3-full.json --output results/q3-full \
  > results/q3-full.log 2>&1 &
python3 scripts/analyze_q3.py results/q3-full
```
