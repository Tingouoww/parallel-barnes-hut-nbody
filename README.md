# Parallel Barnes-Hut N-body

NYCU Parallel Programming (2026 Fall) 期末專題

我們以 OpenMP 與 CUDA 平行化三維 Barnes-Hut 模擬。百萬粒子時，Morton 建樹在 12 執行緒內最快，鎖插入法到 20 執行緒加速 11.4 倍；受力效率主要取決於是否用到效率核。GPU 排序加協同走訪使受力快 9.8 到 12.6 倍，百萬粒子整步比 16 執行緒 CPU 快 36 到 51 倍。

## 研究問題與結果

| 問題 | 比較內容 | 結果 |
|---|---|---|
| Q1 樹建構 | CAS 鎖插入（`lock`）、Morton 排序建樹（`morton`）、Karras 二元基數樹（`karras`）、粒子重排（`--reorder`） | [q1-full](docs/results/q1-full/analysis.md)、質心計算 [com-full](docs/results/com-full/analysis.md) |
| Q2 受力計算排程 | `static`、`dynamic`、`guided`、`costzones` 的負載平衡 | [q2-full](docs/results/q2-full/analysis.md)、[q2-3080ti](docs/results/q2-3080ti/analysis.md)、本機 [q2-local](docs/results/q2-local/analysis.md) |
| Q3 GPU | 粒子 Morton 排序（`sort`）、warp 協同走訪（`warp`）、全 GPU 流程與 CPU/GPU 混合版本 | [q3-full-rtx5090](docs/results/q3-full-rtx5090/README.md)、[roofline](docs/results/roofline-rtx5090/README.md) |
| Q4 近似參數 θ | θ ∈ {0.3, 0.5, 0.7, 1.0} 的誤差、計算量與平行效率 | [q4-full](docs/results/q4-full/analysis.md) |

主要實驗機器：Intel Core Ultra 7 265K（8P + 12E）+ NVIDIA RTX 5090，單精度。各結果目錄內附原始資料、環境紀錄與圖表。

## 環境需求

- g++（C++17、OpenMP）與 make
- CUDA 後端：CUDA Toolkit（`nvcc`）與 NVIDIA GPU
- 實驗腳本：Python 3；繪圖需要 matplotlib（`pip install -r requirements-analysis.txt`）

## 編譯與測試

```bash
make                    # 產生 ./bh（CPU：循序與 OpenMP）
make CUDA=1             # ./bh 另外包含 --backend cuda（可加 CUDA_ARCH=sm_XX 指定架構）
make test               # 驗證測試（誤差、能量、樹結構、與循序版本逐位元比較）
make test-cuda          # GPU prefix sum / radix sort 單元測試與 cuda 後端驗證
```

## 執行

```bash
./bh --dist plummer --n 100000 --steps 10 --theta 0.5                                   # 循序
./bh --backend omp --build morton --com level --force guided --threads 16 --n 1000000 --steps 5   # OpenMP
./bh --backend cuda --build gpu --force sort+warp --n 1000000 --steps 6 --warmup 1      # 全 GPU
./bh --dist collision --n 20000 --steps 5 --validate-every 1 --check-tree               # 驗證正確性
```

| 選項 | 說明 |
|---|---|
| `--dist` | 粒子分布：`uniform`、`plummer`、`collision`（雙 Plummer 球對撞） |
| `--n`、`--steps`、`--theta` | 粒子數、時間步數、開啟準則 θ |
| `--backend` | `seq`、`omp`、`cuda` |
| `--build` | 建樹：`seq`、`lock`、`morton`、`karras`；`cuda` 後端另有 `gpu`（全 GPU 流程） |
| `--com` | 質心計算：`seq`、`level`（逐層平行） |
| `--force` | 受力計算：`omp` 為 `static`、`dynamic`、`guided`、`costzones`；`cuda` 為 `seq`、`sort`、`warp`、`sort+warp` |
| `--threads` | OpenMP 執行緒數 |
| `--validate-every K` | 每 K 步與 O(N²) 直接加總比較誤差（不計時） |
| `--csv FILE` | 每個時間步輸出各階段時間 |

完整選項見 `./bh --help` 與 [docs/design.md](docs/design.md#命令列選項)。

## 重現實驗

每個實驗由 `scripts/run_*.py` 依 `experiments/*.json` 執行，再以 `scripts/analyze_*.py` 產生表格與圖。`*-local.json` 是小規模設定，`*-full.json` 是正式實驗機器的設定。

```bash
python3 scripts/run_q1.py --config experiments/q1-full.json --output results/q1-full
python3 scripts/analyze_q1.py results/q1-full
```

| 實驗 | 設定檔 | 腳本 |
|---|---|---|
| Q1 樹建構 | `q1-full.json` | `run_q1.py`、`analyze_q1.py` |
| 質心計算 | `com-full.json`（需先 `make bench`） | `run_com.py`、`analyze_com.py` |
| Q2 受力排程 | `q2-full.json` | `run_q2.py`、`analyze_q2.py --input <dir> --output <dir>` |
| Q3 GPU | `q3-full.json`（需 `make CUDA=1` 與 Nsight Compute） | `run_q3.py`、`analyze_q3.py` |
| Q4 θ | `q4-full.json` | `run_q4.py`、`analyze_q4.py` |

各實驗的參數選擇與分析方法見 [docs/experiments.md](docs/experiments.md)。

## 目錄結構

```
include/bh/   共用介面：資料結構（SoA）、八元樹、Backend 介面、各階段宣告
src/          驅動器 main.cpp、工作負載產生器、驗證模組
  cpu/        循序與 OpenMP 實作
  cuda/       CUDA 後端（kernel、prefix sum、radix sort、GPU 建樹）
tests/        驗證與單元測試
bench/        質心計算與 radix sort 的單獨計時
scripts/      實驗執行與分析腳本
experiments/  實驗設定檔
docs/         設計說明、實驗說明與 results/（各實驗結果）
```

程式架構、各平行化方法的設計與驗證方式見 [docs/design.md](docs/design.md)。
