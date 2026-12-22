# 實驗重現方式

各研究問題的實驗腳本、設定檔與分析方式。所有指令都在 repo 根目錄執行；`results/` 不進版本控制，正式結果放在 `docs/results/`。

## Q2 實驗（受力計算排程）

~~~bash
make test
make test-cli                      # 需要 Python 3；也可設定 PYTHON=python
python3 -m pip install -r requirements-analysis.txt
python3 scripts/run_q2.py --config experiments/q2-local.json --output results/q2-local
python3 scripts/analyze_q2.py --input results/q2-local --output docs/results/q2-local
~~~

實驗會保存每次執行命令、環境、硬體、編譯器、原始資料與原始碼快照。
比較時同時檢查完整受力時間與 λ；λ 較低不一定代表整體較快。

本機已完成 609 次 Q2 實驗，原始資料、環境、圖表與結果分析見 [docs/results/q2-local/analysis.md](results/q2-local/analysis.md)。

實驗室 nol-3080ti-E（i9-10980XE，18 顆相同核心）上的 453 次實驗（設定 `experiments/q2-3080ti.json`，N = 10⁶）見 [docs/results/q2-3080ti/analysis.md](results/q2-3080ti/analysis.md)。

## Q1 實驗（樹建構）

比較 `--build lock`、`--build morton`、`--build karras` 與 `morton+reorder`（`--build morton --reorder`）在不同分布、N 與執行緒數下的建樹時間，以循序建樹為基準。

```bash
make
python3 scripts/run_q1.py --config experiments/q1-local.json --output results/q1-local
python3 scripts/analyze_q1.py results/q1-local
```

- **`run_q1.py`**（只用 Python 標準函式庫）：對每個分布與 N 跑一次循序後端，再跑每種建樹方法與每個執行緒數的組合；每個組合重複數次，執行順序打亂。輸出目錄必須是新的，裡面有 `steps.csv`（每個時間步一列，比 `--csv` 多一欄 `repeat`）與 `meta.json`（設定、commit、編譯器、CPU）。加上 `--dry-run` 只列出要跑的組合。
- **設定檔**：`q1-local.json` 是 N = 10⁵ 與 10⁶、重複 3 次，本機約 30 分鐘；`q1-full.json` 是 N = 10⁴ 到 10⁶、1 到 20 執行緒（1、2、4、8、12、16、20）、重複 5 次並綁定核心，給實驗機器用：實驗機器的 Core Ultra 7 265K 有 8 個 P 核與 12 個 E 核，12 與 20 執行緒用來看開始用到 E 核之後的變化。分布、N、執行緒數、建樹方法都直接改 JSON；`builds` 裡寫成 `名稱+選項`（例如 `morton+reorder`）會加上 `--選項`。重排的效果主要在之後的階段，`summary.csv` 的 `com_s` 可以比較 `morton` 與 `morton+reorder` 的質心計算時間。
- **θ 設為 1000**：建樹時間與 θ 無關，而 θ 很大時受力計算只走訪包含粒子自身的節點，N = 10⁶ 時每步從約 20 秒降到不到 1 秒，整組實驗才跑得完。這組資料因此只看樹建構與質心計算兩個階段。
- **`OMP_WAIT_POLICY=active`**：受力計算是循序的，N = 10⁶ 時每步約 0.4 秒只有一個核心在工作。其他核心閒置後會進入省電狀態，下一步建樹時要重新喚醒、重新加速。實驗機器在 EPP 為 balance_performance 時，lock 16 執行緒的建樹時間因此從 5.3 ms 變成 10.8 ms。`q1-full.json` 讓 OpenMP 執行緒在等待時持續運作、不進入睡眠，量到的才是建樹本身的時間。
- **`analyze_q1.py`**：輸出 `summary.csv`、`summary.md`（每個分布與 N 一張表）與 `build-n<N>.png`（需要 matplotlib，沒有安裝時只輸出表格）。每次執行取量測步的中位數，再取各次重複的中位數；加速比以相同分布與 N 的循序建樹為基準，`scaling` 欄則是同一種方法相對於自己 1 執行緒的倍數。

`results/` 不進版本控制。實驗機器（nol-5090）以 `q1-full.json` 跑的 1305 次結果與分析見 [docs/results/q1-full/analysis.md](results/q1-full/analysis.md)。

## 質心計算實驗（樹的深度與同步成本）

量測逐層質心計算（`--com level`）在每一層花的時間，把「計算」與「在 barrier 等待」分開。

```bash
make bench
python3 scripts/run_com.py --config experiments/com-local.json --output results/com-local
python3 scripts/analyze_com.py results/com-local
```

- **`bench/com_levels.cpp`**（`make bench` 編成 `build/float/com_levels`）：產生粒子、建一棵樹，在同一棵樹上重複執行 `com_level()` 與 `com_seq()`，每一層輸出一列 CSV。也可以單獨執行：`build/float/com_levels plummer 1e6 8`。
- **計時方式**：`com_level()` 的每個執行緒在做完自己那一段節點時、以及通過該層的 barrier 之後各讀一次時間。前一段是計算時間（busy），後一段是等待時間（wait）。等待時間在各執行緒間的最小值是最後到達的執行緒付出的，也就是 barrier 本身的成本；其餘是等其他執行緒做完。只有 `com_level_profile` 指向一個 `ComLevelProfile` 時才會記錄。
- **`analyze_com.py`**：輸出 `summary.csv`、`summary.md`、`levels-n<N>.png`（各層的計算與等待時間，預設看 8 執行緒，可在命令最後指定）與 `wait-share.png`（等待占整個階段的比例）。「其他」是整個階段扣掉各層計算與等待後剩下的時間，主要是依深度排序節點。
- 量測時沒有受力計算把快取洗掉，所以計算時間比實際模擬中略為樂觀；等待時間不受影響。`degenerate` 分布有大量幾乎重合的粒子，樹會長到最大深度，用來當深度的極端情況。
- **`com-full.json`**：給實驗機器用，執行緒數同 Q1（1 到 20），綁定核心並加上 `OMP_WAIT_POLICY=active`。`com_levels` 每一遍會先跑循序版本，這時其他核心閒置，理由同 Q1。結果與分析見 [docs/results/com-full/analysis.md](results/com-full/analysis.md)。

## Q4 實驗（近似參數 θ）

量測 θ ∈ {0.3, 0.5, 0.7, 1.0} 對精確度、計算量與平行效率的影響。

```bash
make
python3 scripts/run_q4.py --config experiments/q4-local.json --output results/q4-local
python3 scripts/analyze_q4.py results/q4-local
```

- **`run_q4.py`**（只用 Python 標準函式庫）：對每個分布與 θ 跑三種執行，`steps.csv` 以 `phase` 欄區分，執行順序打亂。加上 `--dry-run` 只列出要跑的組合。
  - `error`：每個 N 跑一步並開啟驗證，取得相對於直接加總的誤差與交互作用次數。
  - `energy`：在較小的 N（設定檔的 `energy`，N 不能超過 20000）跑較多步並定期驗證，取得能量漂移，以及粒子演化後的誤差。
  - `timing`：不開驗證，跑循序後端與各執行緒數的 OpenMP 後端，每個組合重複數次。
- **設定檔**：`force` 與 `force_args` 決定 OpenMP 後端的受力計算策略，`force_args` 會原樣接在 `bh` 的參數後面。`q4-local.json` 用循序受力計算、不掃執行緒數（`threads` 是空的），N = 10⁴ 與 10⁵，只看精確度與計算量；`q4-full.json` 是 N = 10⁴ 到 10⁶、1 到 20 執行緒（同 Q1），用 `--force dynamic --chunk 256 --force-order morton`。Q2 在實驗機器上 N = 10⁶、16 執行緒時，它在三種分布都是最快或與 guided 並列；θ = 0.3 時 guided 比它慢約 35%，時間也較不穩定。循序後端在 N = 10⁶、θ = 0.3 時每步要 36 到 62 秒，實驗機器上整組約 1 小時 40 分鐘，結果與分析見 [docs/results/q4-full/analysis.md](results/q4-full/analysis.md)。
- **`analyze_q4.py`**：輸出 `accuracy.csv`、`timing.csv`、`summary.md`、`tradeoff.png`（誤差對每粒子交互作用次數，需要 matplotlib）與 `efficiency-n<N>.png`（有掃執行緒數時才有）。
  - 誤差取各次驗證的中位數，能量漂移取絕對值最大的一次。
  - 時間是每次執行取量測步的中位數，再取各次重複的中位數。
  - 加速比（`*_speedup`）以相同分布、N、θ 的循序後端為基準。
  - 平行效率（`*_efficiency`）是同一種策略相對於自己 1 執行緒的加速比除以執行緒數，受力計算階段與整步各算一次。平行受力計算會依 Morton 順序走訪粒子，1 執行緒就比循序後端快，所以效率不以循序後端為基準。

## Q3 實驗（GPU）

量測兩個受力計算開關（`--force sort`、`warp`）的效果與分支發散、混合與全 GPU 流程的分段時間，以及 CPU 與 GPU 在不同 N 下的差距。

```bash
rm -f bh && make CUDA=1
python3 scripts/run_q3.py --config experiments/q3-local.json --output results/q3-local
python3 scripts/analyze_q3.py results/q3-local
```

- **`run_q3.py`**（只用 Python 標準函式庫）：`steps.csv` 以 `phase` 欄區分三種執行，`error` 與 `timing` 的執行順序打亂。加上 `--dry-run` 只列出要跑的組合。
  - `error`：開關比較的每個分布、N、`--build` 與 `--force` 跑一步並開啟驗證，取得誤差與交互作用次數。
  - `timing`：不開驗證，跑開關比較（`switches`：`--build` × `--force`）與 N 掃描（`scaling`：設定檔列出的 GPU 與 CPU 設定）的所有組合，相同組合只跑一次，每個重複數次。
  - `ncu`：以 Nsight Compute 量第 2 步的受力計算 kernel（分支效率、每個 warp 指令的平均執行緒數及其中 predicate 為真的部分、occupancy、DRAM 與快取流量），結果在 `ncu.csv`，報告在 `ncu/*.ncu-rep`，可以用 `ncu-ui` 開啟。
  - 混合版本的分段時間（位置傳回、CPU 建樹、樹傳到 GPU 等）只印在驅動器的輸出，另存在 `parts.csv`（每一列帶有 `phase`，分析只用 `timing`）。`meta.json` 另外記錄 GPU、驅動、nvcc 與 ncu 的版本。
- **設定檔**：`scaling.configs` 的每一項是一組 `bh` 參數，`max_n` 限制它跑到多大的 N。CPU 基準是本實驗採用的 16 執行緒基準 `--backend omp --build morton --com level --force guided --threads 16`。分析以完整設定（含 `--chunk`、`--force-order`、`--reorder`）區分各組，標籤會標出與預設不同的設定，兩組設定的標籤相同時分析會停下並報錯。`q3-local.json` 是 N = 10⁴ 到 10⁷、重複 3 次，循序後端只跑到 10⁵，共 180 次執行與 24 個 Nsight profile，本機約 24 分鐘；`q3-full.json` 是 N = 10⁴ 到 10⁷ 每半個數量級一點、重複 5 次並綁定核心，給實驗機器用。實驗機器（nol-5090）的完整結果見 [docs/results/q3-full-rtx5090](results/q3-full-rtx5090/README.md)；混合版本加上 `OMP_WAIT_POLICY=active` 的對照見 [docs/results/q3-hybrid-active-rtx5090](results/q3-hybrid-active-rtx5090/README.md)。CPU 16 執行緒基準加上 `OMP_WAIT_POLICY=active` 的對照見 [docs/results/q3-cpu-active-rtx5090](results/q3-cpu-active-rtx5090/README.md)。
- **`analyze_q3.py`**：輸出 `switches.csv`、`scaling.csv`、`ncu-summary.csv`、`summary.md`，以及（需要 matplotlib）`switches.png`、`scaling.png`、`ncu.png`。
  - 時間是每次執行取量測步的中位數，再取各次重複的中位數。
  - 開關的加速比以同一流程（`--build`）的 `--force seq` 為基準；N 掃描的加速比以各 CPU 設定為基準。
  - 誤差依 `--build` × `--force` 各自驗證；抽樣依粒子的原始編號，各設定比較的是同一批粒子。
  - 設定以 CSV 記錄的全部選項（後端、建樹、質心、受力、執行緒、`force_order`、`chunk`、`reorder`）區分；`omp` 與 cuda `--build lock` 的設定必須寫明 `--threads`。
  - 「每個 warp 指令的平均執行緒」（`smsp__thread_inst_executed_per_inst_executed`）包含 predicate 為 false 的 lane，接近 32 只表示 warp 沒有分歧；`pred_on` 那一欄才是真正做事的 lane 數。
  - ncu 會把 GPU 時脈鎖在基準頻率，`kernel_ms` 只能彼此比較，不能和 `timing` 的時間比。

