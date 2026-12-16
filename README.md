# Parallel Barnes-Hut N-body

NYCU Parallel Programming (2026 Fall) 期末專題：三維重力 Barnes-Hut N 體模擬中，樹建構與受力計算的平行化（OpenMP 與 CUDA）。

## 目前進度

| 部分 | 狀態 |
|---|---|
| 共用骨架（資料結構、後端介面、驅動器、Makefile） | 完成 |
| 循序 Barnes-Hut（五個階段） | 完成 |
| 工作負載產生器（uniform / plummer / collision） | 完成 |
| 驗證模組（直接加總誤差、能量漂移、樹結構檢查、與循序建樹逐節點比較） | 完成 |
| OpenMP：邊界框、積分 | 完成 |
| OpenMP：樹建構，以 CAS 鎖插入（`--build lock`） | 完成 |
| OpenMP：質心計算，逐層平行（`--com level`） | 完成 |
| OpenMP：樹建構，Morton 碼排序後建樹（`--build morton`） | 完成 |
| OpenMP：樹建構，經由 Karras 二元基數樹（`--build karras`） | 完成 |
| 粒子依 Morton 順序重排（`--reorder`） | 完成 |
| CPU 共用平行 prefix sum、穩定 radix sort | 完成 |
| OpenMP：受力計算 static / dynamic / guided / costzones | 完成 |
| Q2 負載量測、自動化實驗與繪圖 | 完成，實驗機器結果見 [docs/results/q2-full](docs/results/q2-full/analysis.md) |
| CUDA：邊界框（reduction）、積分、受力計算基本版（每個 thread 一個粒子）、SoA 配置 | 完成 |
| CUDA：混合版本（CPU 建樹與質心計算後傳到 GPU，分段計時） | 完成 |
| CUDA：prefix sum、radix sort（自行實作，含單元測試） | 完成 |
| CUDA：受力計算依 Morton 順序處理粒子（`--force sort`） | 完成 |
| CUDA：受力計算的 warp 協同走訪（`--force warp`），含 CPU 參考實作 | 完成 |
| CUDA：Morton 建樹與質心計算（`--build gpu`，全 GPU 流程） | 完成 |
| Q1 實驗腳本（建樹方法比較） | 完成，實驗機器結果見 [docs/results/q1-full](docs/results/q1-full/analysis.md) |
| Q4 實驗腳本（近似參數 θ） | 完成，實驗機器結果見 [docs/results/q4-full](docs/results/q4-full/analysis.md) |
| 質心計算實驗（每層的計算與等待） | 完成，實驗機器結果見 [docs/results/com-full](docs/results/com-full/analysis.md) |

## 編譯與執行

需要 g++（C++17、OpenMP）與 make；CUDA 後端另外需要 CUDA Toolkit（`nvcc`）與 NVIDIA GPU。

```bash
make                    # 產生 ./bh（單精度）
make PRECISION=double   # 產生 ./bh_double
make test               # 跑驗證測試

make CUDA=1             # ./bh 另外包含 --backend cuda（預設依 nvidia-smi 編給本機 GPU；要指定請加 CUDA_ARCH=sm_XX）
make test-cuda          # 以 CUDA_FMAD=false 編譯 ./bh_nofmad，測試 GPU prefix sum / radix sort，再對 cuda 後端跑驗證測試
```

```bash
./bh --dist plummer --n 100000 --steps 10 --theta 0.5
./bh --dist collision --n 20000 --steps 5 --validate-every 1 --check-tree
./bh --backend omp --build lock --com level --threads 8 --n 1000000 --steps 5 --warmup 1 --csv results.csv
./bh --backend omp --force costzones --threads 8 --n 100000 --steps 10 --warmup 2 --csv q2.csv
./bh --backend cuda --build gpu --force sort+warp --n 1000000 --steps 6 --warmup 1
```

`./bh --help` 列出所有選項。常用的：

| 選項 | 說明 | 預設 |
|---|---|---|
| `--dist` | `uniform`、`plummer`、`collision`（雙 Plummer 球對撞）、`degenerate`（測試用，含重疊粒子） | `plummer` |
| `--n`、`--seed` | 粒子數、亂數種子（相同參數在任何平台產生相同粒子） | 10000、42 |
| `--steps`、`--warmup` | 時間步數；前幾步不列入統計 | 10、0 |
| `--theta`、`--dt`、`--eps` | 開啟準則 θ、時間步長、軟化長度 | 0.5、0.01、0.01 |
| `--backend` | `seq`、`omp`、`cuda` | `seq` |
| `--build` | `omp` 後端的建樹策略：`seq`、`lock`、`morton`、`karras`。`cuda` 後端：`gpu`（在 GPU 上建樹與計算質心）、`seq` / `lock`（混合版本：在 CPU 上建樹後傳到 GPU） | `seq` |
| `--com` | `omp` 後端的質心計算策略：`seq`、`level` | `seq` |
| `--force` | `omp` 後端的受力計算策略：`seq`、`static`、`dynamic`、`guided`、`costzones`。`cuda` 後端：`seq`（依原始索引順序、各 thread 獨立走訪）、`sort`（每步先把粒子依 Morton 順序重排）、`warp`（warp 協同走訪），可用 `+` 組合，如 `sort+warp` | `seq` |
| `--force-order` | 受力資料排列：`morton`（排序並實際重排受力 SoA）、`original`；costzones 必須使用 Morton | `morton` |
| `--chunk` | 0 表示 static 連續平均分配、dynamic / guided 使用 chunk 1；正整數指定 chunk | 0 |
| `--threads` | `omp` 後端的執行緒數（`cuda` 後端搭配 `--build lock` 時是 CPU 建樹的執行緒數，CSV 的 `threads` 欄也記錄它）；CSV 額外記錄受力階段實際 team size | OpenMP 預設 |
| `--validate-every K` | 每 K 步與 O(N²) 直接加總比較（不計時） | 0（關閉） |
| `--reorder` | `omp` 後端：每步建樹前把粒子陣列依 Morton 順序重排，時間算在建樹階段；不能與 `--force-order original` 合用 | 關閉 |
| `--check-tree` | 驗證時一併檢查樹結構，並與循序建樹逐節點比較 | 關閉 |
| `--max-err`、`--max-drift` | p99 相對誤差或能量漂移超過門檻時以狀態碼 2 結束 | 不檢查 |
| `--csv FILE` | 每個時間步附加一列（設定、各階段秒數、節點數、交互作用次數、驗證結果） | 不輸出 |
| `--dump FILE` | 最後一步結束後，把每個粒子的位置、速度、加速度、質量與 cost 以原始陣列寫入檔案，供逐位元比對（`cmp`） | 不輸出 |

單位：G = 1、總質量 = 1、Plummer 尺度半徑 = 1。

Q2 的每執行緒工作量、負載不均 λ、排序／分割／走訪時間與暖機標記也會寫入 CSV。
新欄位和舊版 CSV 不相容時會拒絕附加，請使用新檔案。完整方法、共用 API、實驗與圖表命令見 [docs/q2.md](docs/q2.md)。

## 程式架構

```
include/bh/
  types.hpp         real、Params、Particles（SoA）、BBox
  octree.hpp        八元樹（SoA、無指標）與編碼方式
  backend.hpp       Backend 介面：五個階段 + load/store
  stages.hpp        CPU 各階段函式宣告
  force_kernel.hpp  單一粒子的樹走訪（所有 CPU 受力計算策略共用）
  forces.hpp        平行受力策略、costzones 分割與量測介面
  parallel.hpp      共用 CPU prefix sum、穩定 Morton radix sort
  generator.hpp     工作負載產生器
  validate.hpp      驗證模組
src/
  main.cpp          驅動器：時間步迴圈、各階段計時、CSV
  generator.cpp  validate.cpp
  cpu/              循序與 OpenMP 實作、cpu_backend.cpp（策略表）
  cuda/             CUDA 後端
    device.hpp          錯誤檢查、裝置記憶體（DeviceBuffer）
    kernels.hpp         GPU 各階段的介面（ParticleView / TreeView）
    regular_stages.cu   邊界框 reduction、積分
    forces.cu           受力計算 kernel
    primitives.hpp/.cu  prefix sum（Scan）、radix sort（RadixSort）
    reorder.cu          粒子的 Morton 碼、依排序結果重排粒子陣列
    tree_build.cu       由排序後的 Morton 碼建樹、逐層質心計算
    warp_reference.cu   warp 協同走訪在 CPU 上的參考實作（驗證用）
    cuda_backend.cu     Backend 實作（全 GPU 流程與混合版本）
tests/
  run_tests.sh      驗證測試（make test）
  test_cuda_primitives.cu  GPU prefix sum / radix sort 的單元測試（make test-cuda）
  stress_build.sh   平行建樹的壓力測試（約 4 分鐘）
  test_parallel.cpp 平行元件、分割覆蓋、多步受力逐位元一致與工作量、建樹逐節點比較、重排前後結果一致
  test_cli.py       CSV、CLI、實際 team size、分析公式整合測試
bench/
  com_levels.cpp    逐層質心計算的每層計時（make bench）
  radix_sort.cpp    Morton radix sort 單獨計時並核對結果（make bench-radix，見 docs/radix-sort.md）
scripts/
  run_q1.py         Q1 實驗：各建樹方法在不同分布、N、執行緒數下的建樹時間
  analyze_q1.py     彙整 Q1 結果成表格與圖
  run_q2.py         重複實驗、暖機排除、原始 CSV 與可重現環境紀錄
  analyze_q2.py     彙整 strong / weak scaling、λ、區域性與對撞時間序列圖
  run_com.py        質心計算實驗：對各分布、N、執行緒數執行 com_levels
  analyze_com.py    彙整質心計算實驗成表格與圖
  run_q4.py         Q4 實驗：各 θ 的誤差、交互作用次數與各執行緒數下的時間
  analyze_q4.py     彙整 Q4 結果成表格與圖
  run_q3.py         Q3 實驗：GPU 受力計算的開關、混合與全 GPU 流程、CPU 與 GPU 隨 N 的比較、Nsight Compute
  analyze_q3.py     彙整 Q3 結果成表格與圖
  experiment.py     run_*.py 共用（輸出目錄、環境變數、meta.json）
experiments/
  q1-local.json     Q1 本機設定
  q1-full.json      Q1 實驗機器設定
  q2-local.json     本機 Q2 實驗設定
  q2-full.json      Q2 實驗機器設定
  com-local.json    質心計算實驗設定
  com-full.json     質心計算實驗機器設定
  q4-local.json     Q4 本機設定（只用循序受力計算）
  q4-full.json      Q4 實驗機器設定（需要平行受力計算）
  q3-local.json     Q3 本機設定（需要 make CUDA=1 與 Nsight Compute）
  q3-full.json      Q3 實驗機器設定
  q3-hybrid-active.json  Q3 混合版本加上 OMP_WAIT_POLICY=active 的對照（實驗機器）
  q3-cpu-active.json     Q3 CPU 16 執行緒基準加上 OMP_WAIT_POLICY=active（實驗機器）
  q3-cpu-default.json    同上，預設等待策略的對照（實驗機器）
```

每個時間步依序呼叫後端的五個階段，驅動器分別計時：

1. `compute_bbox()` 邊界框
2. `build_tree()` 樹建構
3. `compute_com()` 質心計算
4. `compute_forces()` 受力計算（同時記錄每個粒子的交互作用次數 `cost`）
5. `integrate(dt_kick, dt_drift)` leapfrog 積分

驗證在受力計算與積分之間進行，不列入計時。

### 新增 CPU 策略（建樹、質心計算或受力計算）

1. 建樹函式在 `include/bh/stages.hpp` 宣告；受力策略在 `include/bh/forces.hpp` 宣告：
   `ForceMetrics strategy(Particles&, const Octree&, const Params&, const ForceConfig&);`。
   受力策略須回傳實際各執行緒工作量，並將必要的排列與分割成本納入計時。
2. 在 `src/cpu/` 新增實作檔。受力計算請呼叫 `force_on_particle()`，讓各策略只差在工作分配方式。
3. 在 `src/cpu/cpu_backend.cpp` 的 `kBuild`、`kCom` 或 `kForce` 表加一行，名稱即為命令列的 `--build` / `--com` / `--force` 值。
4. 用驗證測試確認：`CONFIGS="--backend omp --force dynamic" bash tests/run_tests.sh`。
   測試會檢查誤差、能量與樹結構，以及一般分布下與循序後端的輸出一致性：摘要（節點數、交互作用次數、誤差、能量）逐位數相同，
   並以 `--dump` 比對 6 步後每個粒子的位置、速度、加速度與 cost 逐位元相同。
   `make test-parallel` 另在同一棵樹上逐位元比較每個粒子的加速度與 cost；
   重複 Morton key 的葉鏈順序可能因既有 lock 建樹競爭不同，不以兩次獨立建樹的逐位元結果判定排程正確性。

### Q2 實驗與圖表

~~~bash
make test
make test-cli                      # 需要 Python 3；也可設定 PYTHON=python
python3 -m pip install -r requirements-analysis.txt
python3 scripts/run_q2.py --config experiments/q2-local.json --output results/q2-local
python3 scripts/analyze_q2.py --input results/q2-local --output docs/results/q2-local
~~~

實驗會保存每次執行命令、環境、硬體、編譯器、原始資料與原始碼快照。
比較時同時檢查完整受力時間與 λ；λ 較低不一定代表整體較快。

本機已完成 609 次 Q2 實驗，原始資料、環境、圖表與結果分析見 [docs/results/q2-local/analysis.md](docs/results/q2-local/analysis.md)。
實驗機器（nol-5090）以 `q2-full.json` 跑的 2270 次結果與分析見 [docs/results/q2-full/analysis.md](docs/results/q2-full/analysis.md)：8 執行緒（全是 P 核）時 guided、static、costzones 的效率在 0.88 到 1.01；16 執行緒（8 P + 8 E）時 static 與 costzones 掉到 0.56 到 0.68，guided 與 chunk 256 的 dynamic 維持 0.74 到 0.84。costzones 的交互作用次數最平均（λ ≈ 1.000），但它讓 E 核做和 P 核一樣多的工作，8 與 16 執行緒時沒有一組比 guided 快。

### CUDA 後端（`src/cuda/`）

粒子資料常駐 GPU（SoA）。`--build` 決定樹從哪裡來：`gpu` 是全 GPU 流程（見下方），`seq` / `lock` 是 proposal 中的「混合版本」。混合版本的每個時間步：

1. 邊界框：GPU 上兩層的 min/max reduction（每個 block 在 shared memory 內歸約，再由一個 block 歸約各 block 的結果），只把六個數字傳回主機。
2. 樹建構：把位置複製回主機，在 CPU 上以 `--build seq` 或 `lock` 建樹，再把 `child`、`size`、`next`、`key` 傳到 GPU。
3. 質心計算：在 CPU 上計算後把 `mass`、`comx/y/z` 傳到 GPU。
4. 受力計算：每個 thread 處理一個粒子、各自使用獨立的走訪堆疊。走訪規則與交互作用的加總順序和 `force_on_particle()` 完全相同（`forces.cu` 是它的 device 版本，修改其中一邊時要同步另一邊）。這是 Q3 的基準版本。
5. 積分：GPU kernel。

**全 GPU 流程（`--build gpu`）**：時間步內只把邊界框的六個數字與節點數傳回主機，粒子與樹都留在裝置上。統計用的交互作用總數也在 GPU 上加總，只傳回一個數字（不列入計時，見下方）。

- 樹建構：計算 Morton 碼、radix sort，再由排序後的鍵值建樹。做法與 CPU 的 `build_tree_morton`（`src/cpu/tree_morton.cpp`）相同，建出的節點與節點編號也相同：深度 d 的節點對應「前 d 個八分區相同、且至少兩個鍵值」的極大連續區間，節點依區間的第一個鍵值 a 編號，起點為 a 的節點深度是 before(a)+1 到 shared(a)。每個 a 的節點數經 prefix sum 得到編號，之後每個 thread 獨立填好自己那個 a 的所有節點（以二分搜尋找出各子區間）。Morton 碼相同的粒子串成同一個最大深度的葉。
- 沒有開 `sort` 時粒子不重排，葉節點經由排序結果的索引指回原本的粒子，受力計算仍依原始順序進行；開了 `sort` 則粒子本身已是 Morton 順序。這就是 proposal 中「建樹一律用排序後的鍵值，開關只控制受力計算的處理順序」。
- 質心計算：建樹時記下每個節點的深度，從最深一層往上逐層計算，同一層的節點彼此獨立。算式與 CPU 相同（以倍精度累加子節點已儲存的值）。
- 驗證要用到主機上的樹（`--check-tree`、`warp-ref`）時才把樹複製回主機。

**粒子排序（`--force sort`）**：Q3 的第一個開關。每步在建樹前於 GPU 上計算粒子的 Morton 碼（算式與 `Octree::morton_key` 相同，鍵值與 CPU 建樹算出的逐位元一致）、以 radix sort 排序（鍵值, 索引），再依結果重排位置、速度與質量，之後 thread i 處理的就是 Morton 順序的第 i 個粒子。粒子在裝置上的位置因此每步改變，後端另以一個 id 陣列跟著重排，記錄每個位置原本是哪個粒子；`store()` 依它把粒子放回載入時的順序，所以驗證抽樣的是同一批粒子，結果也能與未排序時逐粒子比較。樹的空間分割不變，節點數與交互作用總數和未排序時相同。排序時間列在 `build: keys and sort (gpu)`。

**warp 協同走訪（`--force warp`）**：Q3 的第二個開關，可與 `sort` 分別開關。同一個 warp 的 32 個 thread（連續的 32 個粒子）共用一個放在 shared memory 的走訪堆疊；堆疊只由 lane 0 讀寫，取出的項目以 `__shfl_sync` 廣播給其他 lane（warp vote 不保證記憶體順序，所有 lane 各自寫入再讀回會形成 data race）。只要其中任一個粒子需要展開某節點（節點太近，或節點包含該粒子），整個 warp 就一起展開；全部都接受時才用質心近似。這樣 warp 內的控制流程一致，代價是部分 thread 多算了交互作用，因此每粒子交互作用次數會增加。展開更多節點通常讓誤差下降，但不保證每個粒子都如此：原本互相抵消的近似誤差被部分換成精確值後，個別粒子的誤差可能變大。堆疊的每一項是（節點, 該深度取八分區用的位移, 每個 lane 一個位元的遮罩：節點是否包含該 lane 的粒子）。

展開的節點與循序版本不同，所以另外用 `--force warp-ref` 驗證：它在 CPU 上對每 32 個連續粒子模擬相同的規則與相同的交互作用順序（`warp_reference.cu`，循序、很慢，只供驗證）。`make test-cuda` 要求 `warp` 與 `warp-ref`、`sort+warp` 與 `sort+warp-ref` 的摘要逐位數相同，並以 `--dump` 確認每個粒子的位置、速度、加速度與 cost 逐位元相同。

**平行基本元件（`primitives.cu`，不使用 Thrust / CUB）**：

- `Scan`：32 位元計數的 exclusive prefix sum。每個 block 在 shared memory 內掃描 1024 個元素，各 block 的總和遞迴掃描後再加回去。
- `RadixSort`：(64 位元鍵值, 32 位元值) 的穩定 LSD 排序，每次 8 位元、共 8 趟。每趟以 1024 個元素為一個 tile：warp 內對每個位數值做一次 ballot，得到每個元素在 tile 內同位數元素中的名次與 tile 的直方圖；直方圖經 prefix sum 得到各（位數, tile）的起點，最後 scatter。鍵值相同的元素保持原順序，所以 Morton 碼相同的粒子依索引排列。

每個階段返回前都會同步，驅動器的計時包含 kernel 的執行時間。後端另外透過 `Backend::stage_parts()` 回報建樹與質心計算階段內「複製到主機／CPU 計算／傳到裝置」各段的秒數，驅動器印在 summary 下方（目前不寫入 CSV）。`store()` 把位置、速度、加速度與 `cost` 複製回主機供驗證，不列入計時。

**計時範圍**：`total_s` 是五個階段（邊界框、建樹、質心、受力、積分）的時間總和，不是兩步之間的實際延遲。不在其中的有：每步的統計 `step_stats()`（節點數，以及在 GPU 上以兩層 reduction 加總、只傳回 8 bytes 的交互作用總數）、驗證，以及驅動器輸出 CSV 與摘要的時間。

**與循序版本的比較**：nvcc 預設會把乘加合併成 FMA，結果與 CPU 只差在最後幾個位元（誤差統計一致到三位有效數字左右）。以 `CUDA_FMAD=false` 編譯時，節點數、交互作用次數、誤差與能量和循序後端逐位數相同，每個粒子的位置、速度、加速度與 cost 也逐位元相同（`--dump`），`--force sort` 也是如此（粒子先放回原本順序再比較）。`make test-cuda` 用這個方式驗證；`warp` 展開的節點不同，改與 `warp-ref` 比對。兩種編譯方式的執行時間沒有可見差異。

## 設計說明

- **八元樹**：只儲存內部節點，節點 0 是根。`child[8 * node + k]` 為 `-1`（空）、`>= 0`（內部節點索引）或 `<= -2`（葉，`leaf_head(c)` 取得粒子索引）。八分區編號 k 的 bit 0 / 1 / 2 分別代表 x / y / z 的上半部。
- **Morton 碼**：粒子座標在根節點的立方體內量化成每維 21 位元的整數，交錯成 63 位元的 Morton 碼，存在 `tree.key[i]`（由 `Octree::morton_key()` 計算）。粒子屬於哪個子節點由 Morton 碼決定：深度 d 的節點取 `(key >> (60 - 3 * d)) & 7`。
- **最大深度 21**：對應 63 位元 Morton 碼的解析度。深度 21 的格子不再切分，落在同一格的粒子（Morton 碼相同）以 `next[]` 串成鏈；其他葉節點都只有一個粒子。各種建樹方法都遵守這個規則，因此產生的樹相同、可以互相驗證。
- **節點陣列**：各陣列的長度是容量（跨時間步保留），有效節點是 `[0, num_nodes())`。平行建樹以每個執行緒一次領一塊（64 個）節點索引的方式配置，沒用完的索引留在範圍內成為空白節點（沒有子節點、`size` 與 `mass` 為 0、從根走不到），數量記在 `blank_nodes`。走訪整個節點陣列的程式要能略過它們。
- **鎖插入建樹（`--build lock`）**：各執行緒從根往下插入自己的粒子，只以原子 compare-and-swap 修改子節點欄位。空欄位直接 CAS 成葉；遇到已有粒子的葉，先 CAS 成 `LOCKED`，私下建好分開兩個粒子所需的節點，再以一次寫入發布；讀到 `LOCKED` 或 CAS 失敗就重讀重試。節點容量不足時整個建樹以兩倍容量重做（之後的時間步沿用）。
- **Morton 建樹（`--build morton`）**：平行計算 Morton 碼後以 `radix_order_omp()` 排序（碼相同的粒子依粒子索引排列）。排序後，同一個節點底下的粒子是連續的一段，相鄰兩個碼共同的前導八分區數就是兩者最深共同節點的深度。深度 d 的節點對應「前 d 個八分區相同、至少兩個粒子」的極大連續段，並以該段的第一個粒子 a 編號：從 a 開始的節點深度是 `before(a) + 1` 到 `shared(a)`，對各位置的節點數做 prefix sum（`exclusive_scan_omp()`）就得到每個節點的索引，接著所有節點各自獨立、平行地以二分搜尋找出子節點的範圍並填入。這個做法沿用 Karras 的觀察（排序後每個節點的範圍可由共同前綴長度獨立決定），但不另外建立二元基數樹，直接產生八元樹。碼相同的粒子落在同一個最大深度的葉節點，依排序後的順序串成鏈。若粒子已經依 Morton 順序排列（`--reorder`），就略過排序。
- **Karras 建樹（`--build karras`）**：照 proposal 的做法，排序後先建二元基數樹再轉成八元樹，作為 `--build morton` 的對照。n 個排序後的碼是二元基數樹的葉，n − 1 個內部節點各自以二分搜尋找出自己涵蓋的範圍與切分點（Karras 2012），全部平行建立；碼相同時以排序後的位置區分，所以每對碼的共同前綴長度都不同。共同前綴 L 位元、父節點 P 位元的二元節點，對應深度 `P / 3 + 1` 到 `L / 3` 的八元樹節點（根從深度 0 開始，最深到 20），對這些數量做 prefix sum 就得到八元樹節點的索引；每個八元樹節點再掛到最近一個有八元樹節點的二元祖先的最深節點底下。產生的樹與其他建樹方法相同，但節點編號不保證父節點在前（`parent_first = false`）。
- **粒子重排（`--reorder`）**：每步在建樹前計算 Morton 碼並排序，把位置、速度、質量與 `cost` 依 Morton 順序搬到新位置，`id` 陣列記錄每個位置原本的粒子編號；加速度由受力計算整個重寫，所以不搬。之後的建樹、質心計算、受力計算與積分都在重排後的陣列上進行，空間上相近的粒子在記憶體中也相鄰。`store()` 依 `id` 把粒子放回原本的順序，所以驗證與輸出不受影響。開啟時受力計算不再另外排序與複製（`force_order_s` 為 0），`morton` 與 `karras` 建樹也因為粒子已經有序而略過排序；重排本身的時間記在 CSV 的 `reorder_s`。
- **逐層質心計算（`--com level`）**：節點的深度由邊長算出（邊長 = 根節點邊長 / 2^深度），先以平行的計數排序把節點依深度分組，再從最深的一層往上處理。同一層的節點彼此獨立，以 `omp for` 平行計算；每個迴圈結尾的 barrier 把層與層隔開，沒有節點的層直接跳過。每個節點都是依子節點編號順序、以子節點已存好的數值加總，所以結果與循序版本逐位元相同，也不受建樹方法與節點編號方式影響。
- **開啟準則**：`s / d < θ`，s 為節點邊長，d 為粒子到節點質心的距離；只使用單極（總質量與質心）。包含粒子自身的內部節點一律展開，不會被當成近似。
- **積分**：kick-drift leapfrog。第一步只做半步 kick，之後速度落後位置半步；驗證模組計算能量時會補回半步。
- **精度**：預設單精度，讓 CPU 與 GPU 的結果可以直接比較；驗證用的直接加總一律以倍精度計算。
- **不使用平行函式庫**：所有平行元件（reduction、prefix sum、radix sort、樹建構）皆自行實作。

## 驗證

`--validate-every K` 會對均勻抽樣的粒子（預設 1000 個）以倍精度直接加總計算加速度，回報相對誤差的中位數、p99、最大值，以及整體的 RMS 誤差；N ≤ 20000 時另外計算總能量與相對於第一次驗證的漂移。θ = 0 時每個節點都會展開，結果必須與直接加總一致（單精度下約 1e-6），這是檢查樹與走訪正確性最直接的方法。

`--check-tree` 先檢查樹本身（每個節點的範圍、粒子歸屬、質量與質心），再以 `build_tree_seq()` 對同樣的粒子建一棵參考樹，從根同時走訪兩棵樹逐節點比較（`compare_with_seq_tree()`）：每個節點的格子大小、八個子欄位的種類（空、節點、葉）與每個葉節點的粒子集合都要相同，節點編號與同一格內粒子鏈的順序則可以不同。兩項合起來，確認各建樹方法的每個節點範圍、粒子數與總質量都與循序建樹一致。

循序版本在 N = 20000、單精度下的參考數值：

| 分布 | θ | 每粒子交互作用次數 | 誤差中位數 | 誤差 p99 |
|---|---|---|---|---|
| uniform | 0.5 | 446 | 2.2e-3 | 1.1e-2 |
| uniform | 1.0 | 85 | 1.7e-2 | 1.2e-1 |
| plummer | 0.5 | 1259 | 1.4e-3 | 9.7e-3 |
| plummer | 1.0 | 292 | 1.2e-2 | 6.7e-2 |
| collision | 0.5 | 1122 | 1.7e-3 | 1.2e-2 |
| collision | 1.0 | 286 | 1.3e-2 | 8.6e-2 |

平行版本在相同 θ 下的誤差應與上表相當。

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

`results/` 不進版本控制。實驗機器（nol-5090）以 `q1-full.json` 跑的 1305 次結果與分析見 [docs/results/q1-full/analysis.md](docs/results/q1-full/analysis.md)。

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
- **`com-full.json`**：給實驗機器用，執行緒數同 Q1（1 到 20），綁定核心並加上 `OMP_WAIT_POLICY=active`。`com_levels` 每一遍會先跑循序版本，這時其他核心閒置，理由同 Q1。結果與分析見 [docs/results/com-full/analysis.md](docs/results/com-full/analysis.md)。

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
- **設定檔**：`force` 與 `force_args` 決定 OpenMP 後端的受力計算策略，`force_args` 會原樣接在 `bh` 的參數後面。`q4-local.json` 用循序受力計算、不掃執行緒數（`threads` 是空的），N = 10⁴ 與 10⁵，只看精確度與計算量；`q4-full.json` 是 N = 10⁴ 到 10⁶、1 到 20 執行緒（同 Q1），用 `--force dynamic --chunk 256 --force-order morton`。Q2 在實驗機器上 N = 10⁶、16 執行緒時，它在三種分布都是最快或與 guided 並列；θ = 0.3 時 guided 比它慢約 35%，時間也較不穩定。循序後端在 N = 10⁶、θ = 0.3 時每步要 36 到 62 秒，實驗機器上整組約 1 小時 40 分鐘，結果與分析見 [docs/results/q4-full/analysis.md](docs/results/q4-full/analysis.md)。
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
- **設定檔**：`scaling.configs` 的每一項是一組 `bh` 參數，`max_n` 限制它跑到多大的 N。CPU 基準是本實驗採用的 16 執行緒基準 `--backend omp --build morton --com level --force guided --threads 16`。分析以完整設定（含 `--chunk`、`--force-order`、`--reorder`）區分各組，標籤會標出與預設不同的設定，兩組設定的標籤相同時分析會停下並報錯。`q3-local.json` 是 N = 10⁴ 到 10⁷、重複 3 次，循序後端只跑到 10⁵，共 180 次執行與 24 個 Nsight profile，本機約 24 分鐘；`q3-full.json` 是 N = 10⁴ 到 10⁷ 每半個數量級一點、重複 5 次並綁定核心，給實驗機器用。實驗機器（nol-5090）的完整結果見 [docs/results/q3-full-rtx5090](docs/results/q3-full-rtx5090/README.md)；混合版本加上 `OMP_WAIT_POLICY=active` 的對照見 [docs/results/q3-hybrid-active-rtx5090](docs/results/q3-hybrid-active-rtx5090/README.md)。CPU 16 執行緒基準加上 `OMP_WAIT_POLICY=active` 的對照見 [docs/results/q3-cpu-active-rtx5090](docs/results/q3-cpu-active-rtx5090/README.md)。
- **`analyze_q3.py`**：輸出 `switches.csv`、`scaling.csv`、`ncu-summary.csv`、`summary.md`，以及（需要 matplotlib）`switches.png`、`scaling.png`、`ncu.png`。
  - 時間是每次執行取量測步的中位數，再取各次重複的中位數。
  - 開關的加速比以同一流程（`--build`）的 `--force seq` 為基準；N 掃描的加速比以各 CPU 設定為基準。
  - 誤差依 `--build` × `--force` 各自驗證；抽樣依粒子的原始編號，各設定比較的是同一批粒子。
  - 設定以 CSV 記錄的全部選項（後端、建樹、質心、受力、執行緒、`force_order`、`chunk`、`reorder`）區分；`omp` 與 cuda `--build lock` 的設定必須寫明 `--threads`。
  - 「每個 warp 指令的平均執行緒」（`smsp__thread_inst_executed_per_inst_executed`）包含 predicate 為 false 的 lane，接近 32 只表示 warp 沒有分歧；`pred_on` 那一欄才是真正做事的 lane 數。
  - ncu 會把 GPU 時脈鎖在基準頻率，`kernel_ms` 只能彼此比較，不能和 `timing` 的時間比。

## 初步量測

機器是 Intel Core i5-14400（效能核與效率核混合、16 個邏輯處理器）上的 Docker，單精度。數字只供參考，實驗機器上的結果見 `docs/results/` 的 [q1-full](docs/results/q1-full/analysis.md)、[q4-full](docs/results/q4-full/analysis.md) 與 [com-full](docs/results/com-full/analysis.md)。

建樹階段每步時間（毫秒），N = 10⁶，來自 `experiments/q1-local.json`（重複 3 次的中位數）。`morton+reorder` 的建樹時間包含重排本身：

| 分布 | 循序 | 方法 | 1 執行緒 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|---|---|
| uniform | 84.6 | lock | 65.5 | 37.3 | 19.8 | 15.2 | 12.5 |
| | | morton | 55.3 | 28.7 | 18.8 | 14.1 | 22.7 |
| | | karras | 83.9 | 43.9 | 27.6 | 21.6 | 21.2 |
| | | morton+reorder | 73.2 | 40.3 | 23.5 | 21.8 | 51.2 |
| plummer | 95.4 | lock | 84.2 | 46.1 | 24.9 | 17.7 | 13.9 |
| | | morton | 53.2 | 28.8 | 18.7 | 14.1 | 36.0 |
| | | karras | 82.2 | 42.9 | 27.2 | 22.2 | 35.0 |
| | | morton+reorder | 68.5 | 38.3 | 23.8 | 21.4 | 40.1 |
| collision | 75.0 | lock | 70.6 | 44.2 | 21.4 | 17.4 | 12.4 |
| | | morton | 52.9 | 31.3 | 18.4 | 13.8 | 30.1 |
| | | karras | 79.3 | 44.8 | 26.9 | 22.0 | 48.3 |
| | | morton+reorder | 67.2 | 40.5 | 24.3 | 21.1 | 36.1 |

- **時間跳動很大**：同一個設定在不同次執行之間可以差 10 毫秒以上（lock 的程式沒有改，uniform 1 執行緒上一次是 73.0、這次是 65.5 毫秒），幾毫秒的差距不要解讀。
- **lock**：8 執行緒是自己 1 執行緒的 4.1 到 4.8 倍，16 執行緒仍在變快，是 16 執行緒最快的方法。
- **morton**：1 到 8 執行緒都最快，8 執行緒約 14 毫秒，是自己 1 執行緒的約 3.8 倍。
- **karras**：1 到 8 執行緒都比 morton 慢約 1.5 倍（1 執行緒 79 到 84 毫秒，8 執行緒約 22 毫秒）。推測是因為它要先建 n − 1 個二元節點、每個節點各做數次二分搜尋，再多一輪轉成八元樹，工作量與記憶體都比直接建八元樹多。
- **morton+reorder**：建樹時間多了重排（1 執行緒 35 到 43 毫秒、8 執行緒約 13 毫秒，主要是排序與搬移粒子），但重排後 Morton 建樹本身略過排序，逐層質心計算也快了將近一倍（8 執行緒從 12 到 14 毫秒降到 6.4 到 6.9 毫秒，1 執行緒從 35 到 40 毫秒降到 22 到 23 毫秒）。8 執行緒時建樹加質心計算兩者差不多（約 26 到 29 毫秒）。受力計算不必再自己排序與複製資料，這部分的效果要用 Q2 或 Q4 的設定另外量。
- **N = 10⁵**：都在 1 到 8 毫秒。1 到 8 執行緒以 lock 與 morton 較快，karras 與 morton+reorder 較慢。
- **16 執行緒變慢的原因尚未確認**：morton、karras 與 morton+reorder 在 16 執行緒大多比 8 執行緒慢且不穩定，N = 10⁵ 時部分設定甚至到 12 到 25 毫秒；lock 沒有這個問題。同一支程式內重複呼叫 Morton 建樹時，16 執行緒約 11 到 17 毫秒，在完整模擬中卻慢了一倍以上。
- **排序**：issue #7 / PR #8 把 `radix_order_omp()` 改成 Morton 碼與索引一起搬動後，N = 10⁶ 的排序在 1 執行緒約 20 毫秒、8 執行緒約 5 毫秒，已不是 Morton 建樹的主要瓶頸。

質心計算階段每步時間的中位數（秒），N = 10⁶。`level` 各欄的樹由 `--build lock` 以相同的執行緒數建出。

| 分布 | 循序（循序建的樹） | 循序（lock 建的樹） | level 1 執行緒 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|---|---|
| uniform | 0.028 | 0.080 | 0.033 | 0.022 | 0.014 | 0.012 | 0.010–0.032 |
| plummer | 0.028 | 0.077 | 0.040 | 0.027 | 0.018 | 0.015 | 0.013–0.027 |

逐層質心計算的分段時間（毫秒），來自 `experiments/com-local.json`，樹由 `--build morton` 建出，8 執行緒。「計算」與「等待」是每個執行緒的平均：

| N | 分布 | 層數 | 循序 | 逐層 | 計算 | 等待 | 其中 barrier | 其他 |
|---|---|---|---|---|---|---|---|---|
| 10⁴ | uniform | 13 | 0.138 | 0.037 | 0.013 | 0.013 | 0.005 | 0.011 |
| 10⁴ | plummer | 13 | 0.148 | 0.035 | 0.014 | 0.012 | 0.005 | 0.009 |
| 10⁴ | degenerate | 21 | 0.683 | 0.219 | 0.108 | 0.039 | 0.007 | 0.073 |
| 10⁶ | uniform | 15 | 36.1 | 14.1 | 9.36 | 3.42 | 0.039 | 1.31 |
| 10⁶ | plummer | 17 | 35.5 | 14.3 | 9.82 | 3.38 | 0.063 | 1.10 |
| 10⁶ | collision | 17 | 29.8 | 12.6 | 8.91 | 2.64 | 0.070 | 1.08 |
| 10⁶ | degenerate | 21 | 97.9 | 125.8 | 106.2 | 14.4 | 0.142 | 5.20 |

- **barrier 本身很便宜**：節點很少的層每層約 0.3 到 0.5 微秒，13 到 21 層合計只有幾微秒。N = 10⁶ 時不到整個階段的 1%，樹多幾層幾乎沒有影響；N = 10⁴ 時 uniform 與 plummer 的整個階段只有 0.04 毫秒，這幾微秒才占到約 14%。
- **等待主要是在等同一層的其他執行緒**：uniform、plummer、collision 在 N = 10⁶ 時等待占 21% 到 24%（4 執行緒時是 5% 到 7%）。各執行緒分到的節點數相同，推測是效能核與效率核速度不同造成的。實驗機器綁定核心後，只用 P 核時等待占 2% 到 8%，用到 E 核才升到 20% 以上，支持這個推測（見 [com-full](docs/results/com-full/analysis.md)）。
- **計算時間本身沒有等比例縮短**：N = 10⁶ 時 1 執行緒約 36 毫秒，8 執行緒時每個執行緒仍要 9 到 10 毫秒。葉節點最多的兩三層要讀取每個粒子的質量與座標，而粒子還沒有依 Morton 順序排列，屬於隨機存取。
- **深度真正的代價是多掃幾次節點陣列**：每一層都要走過整個節點陣列中屬於該層的節點。`degenerate` 在 N = 10⁶ 時有 15 層各約 25 萬個節點，逐層版本 8 執行緒仍比循序慢（125.8 對 97.9 毫秒）；循序版本沿著節點編號只掃一次。一般分布的節點集中在兩三層，1 執行緒時逐層版本比循序慢 7% 到 33%。
- 16 執行緒時執行緒數等於邏輯處理器數，只要有一個執行緒被作業系統暫停，其他執行緒都得在 barrier 等它，時間很不穩定（uniform、N = 10⁵ 的中位數是 20 毫秒，8 執行緒時是 0.35 毫秒）。

θ 對精確度與計算量的影響，來自 `experiments/q4-local.json`，循序後端，N = 10⁵。誤差是抽樣 1000 個粒子、相對於直接加總的加速度誤差：

| 分布 | θ | 每粒子交互作用次數 | 誤差中位數 | 誤差 p99 | 受力計算每步（秒） |
|---|---|---|---|---|---|
| uniform | 0.3 | 2081 | 3.8e-4 | 1.8e-3 | 1.98 |
| | 0.5 | 609 | 1.5e-3 | 6.3e-3 | 0.54 |
| | 0.7 | 263 | 3.8e-3 | 1.9e-2 | 0.22 |
| | 1.0 | 106 | 1.3e-2 | 1.3e-1 | 0.097 |
| plummer | 0.3 | 5437 | 2.3e-4 | 2.0e-3 | 5.15 |
| | 0.5 | 1682 | 9.3e-4 | 6.3e-3 | 1.16 |
| | 0.7 | 755 | 2.6e-3 | 1.8e-2 | 0.49 |
| | 1.0 | 336 | 9.7e-3 | 5.4e-2 | 0.19 |
| collision | 0.3 | 4975 | 2.8e-4 | 1.6e-3 | 4.89 |
| | 0.5 | 1590 | 1.2e-3 | 7.3e-3 | 1.10 |
| | 0.7 | 714 | 3.2e-3 | 1.6e-2 | 0.46 |
| | 1.0 | 338 | 1.0e-2 | 5.7e-2 | 0.19 |

- **θ 從 1.0 降到 0.3**：交互作用次數變成 15 到 20 倍，誤差中位數降到 1/34 到 1/42。其中 0.5 降到 0.3 這一段，交互作用次數是 3.1 到 3.4 倍，誤差約降到 1/4。
- **相同 θ 下 N 越大越準**：N 從 10⁴ 增加到 10⁵，每粒子交互作用次數增加 1.2 到 2.5 倍，誤差中位數反而降低 25% 到 53%。
- **uniform 在 θ = 1.0 的 p99 特別大**（0.13，其他分布約 0.055）：均勻立方體中心附近的加速度幾乎互相抵銷，相對誤差被放大。
- **受力計算始終是主要階段**：N = 10⁵ 循序執行時占整步的 95.0% 到 99.9%，θ 越大占比越低，但差距只有幾個百分點。

能量漂移（200 步中絕對值最大的一次，N = 20000，dt = 0.01）：

| 分布 | θ = 0.3 | 0.5 | 0.7 | 1.0 |
|---|---|---|---|---|
| plummer | 2.1e-6 | 2.6e-6 | 2.4e-5 | 9.4e-5 |
| collision | 5.8e-6 | 3.8e-5 | 1.1e-4 | 7.8e-4 |
| uniform | 1.1e-2 | 1.1e-2 | 3.6e-2 | 1.8e-1 |

- plummer 與 collision 的漂移隨 θ 增加，θ = 1.0 時是 θ = 0.3 的 45 倍與 134 倍。
- uniform 是靜止的均勻立方體，約在第 140 到 160 步塌縮到中心，漂移在那時才突然變大（θ = 0.3 時前 120 步不超過 1.3e-4）。θ = 0.3 與 0.5 的最大漂移相同，可見塌縮之後的誤差主要來自時間積分，而不是樹的近似。

實驗機器上的平行效率見 [docs/results/q4-full/analysis.md](docs/results/q4-full/analysis.md)：N = 10⁶ 時 8 執行緒的效率 92% 到 101%，20 執行緒 66% 到 80%。

CUDA 混合版本（RTX 3060，N = 10⁶，Plummer，θ = 0.5，單精度，每步時間的中位數，秒）。受力計算是未排序、無 warp 協同的基準版本：

| 階段 | 循序 | cuda `--build seq` | cuda `--build lock`（16 執行緒） |
|---|---|---|---|
| 邊界框 | 0.0009 | 0.00006 | 0.00006 |
| 樹建構（位置傳回 + CPU 建樹 + 樹傳到 GPU） | 0.062 | 0.068（0.001 + 0.065 + 0.002） | 0.013（0.001 + 0.009 + 0.003） |
| 質心計算（CPU 計算 + 傳到 GPU） | 0.021 | 0.020（0.020 + 0.0005） | 0.051（0.050 + 0.0007） |
| 受力計算 | 18.1 | 0.97 | 0.97 |
| 積分 | 0.0019 | 0.0002 | 0.0002 |

未排序時受力計算約快 19 倍（N = 20000 時約 38 倍），傳輸時間（約 4 ms）遠小於 CPU 建樹與質心計算。

Q3 兩個開關的效果（`experiments/q3-local.json`：i7-13700 與 RTX 3060，N = 10⁶，θ = 0.5，`--build lock` 16 執行緒）。每格是受力計算每步時間的中位數（秒），括號內是每粒子交互作用次數：

| 分布 | `seq` | `warp` | `sort` | `sort+warp` |
|---|---|---|---|---|
| uniform | 0.764（853） | 0.711（18140） | 0.099（853） | 0.039（1613） |
| plummer | 0.952（2072） | 0.831（22416） | 0.232（2072） | 0.068（2986） |
| collision | 0.874（1986） | 0.723（20048） | 0.199（1986） | 0.067（2897） |

- 排序使受力計算快 4 到 8 倍；每步的排序與重排花 9 ms，排序後 CPU 建樹也從約 6–8 ms 降到約 3–4 ms（粒子依空間順序插入）。
- 排序後再開 warp 協同走訪，交互作用多 1.4 到 1.9 倍，但時間再降為 1/2.5 到 1/3.4。
- 未排序時 warp 內的粒子散布在整個空間，協同走訪幾乎每個節點都得展開（交互作用多 10 到 21 倍），時間只略有改善：兩個開關要一起用才有意義。

Nsight Compute 量到的受力計算 kernel（全 GPU 流程，Plummer，N = 10⁶），一次只改一個開關：

| `--force` | 分支效率 | 每個 warp 指令的執行緒（含／不含 predicate 為 false） | DRAM 讀取 | L2 命中 | 每次請求的 sector |
|---|---|---|---|---|---|
| `seq` | 80.3% | 9.6／8.8 | 198 GB | 46% | 8.9 |
| `sort` | 82.8% | 17.0／15.6 | 26 GB | 77% | 6.2 |
| `warp` | 99.99% | 32.0／30.2 | 83 GB | 39% | 1.0 |
| `sort+warp` | 99.91% | 32.0／30.2 | 1.2 GB | 92% | 1.0 |

- 只開 sort：主要改善記憶體存取，DRAM 讀取從 198 GB 降到 26 GB，分支效率只從 80% 升到 83%。
- 只開 warp：分支效率接近 100%；整個 warp 讀同一個節點，每次載入只碰一個 sector。但粒子散布各處、展開的節點多，DRAM 讀取仍有 83 GB。
- 兩者合起來 DRAM 讀取降到 1.2 GB、L2 命中 92%。「每個 warp 指令的執行緒」32.0 包含 predicate 為 false 的 lane，只表示 warp 沒有分歧；不含這些 lane 是 30.2。uniform、collision 與 N = 10⁵ 的結果趨勢相同（`results/q3-local/summary.md`）。

全 GPU 流程與混合版本（同一次實驗，N = 10⁶，θ = 0.5，`--force sort+warp`，每步時間的中位數，秒）：

| 分布 | 流程 | 樹建構 | 質心計算 | 受力計算 | 總計 |
|---|---|---|---|---|---|
| uniform | 混合（`--build lock`，16 執行緒） | 0.0164 | 0.0201 | 0.0392 | 0.0755 |
| uniform | 全 GPU（`--build gpu`） | 0.0099 | 0.0021 | 0.0386 | 0.0509 |
| plummer | 混合（`--build lock`，16 執行緒） | 0.0166 | 0.0202 | 0.0681 | 0.1050 |
| plummer | 全 GPU（`--build gpu`） | 0.0098 | 0.0022 | 0.0672 | 0.0795 |

- 全 GPU 的樹建構約 9.8 ms 中，Morton 碼與排序佔 8.9 ms，建樹本身只有 0.8 ms：radix sort 是下一個值得最佳化的地方。
- 質心計算在 GPU 上約 2 ms，循序的 CPU 版約 20 ms（混合版本目前只用循序的質心計算）。
- 混合版本每步的傳輸約 4 ms（位置傳回 1.5 ms、樹傳到裝置 2.1 ms、質心 0.5 ms）。
- N = 10⁷（Plummer，全 GPU，`sort+warp`）：樹建構 0.103、質心計算 0.021、受力計算 0.770、總計 0.896 秒。
- 未排序時（`--build gpu --force seq`）受力計算為 1.10 秒（uniform）與 1.55 秒（Plummer），比混合版本搭配 `--build lock` 的 0.76 與 0.95 秒慢。兩者的樹相同、只有節點編號不同，原因尚未分析。
- 整步時間（五個階段的總和）`gpu sort+warp` 相對本實驗採用的 16 執行緒基準（`--backend omp --build morton --com level --force guided --threads 16`）：N = 10⁴ 時 3–4 倍、10⁵ 時 7–10 倍、10⁶ 時 9 倍（uniform）與 14 倍（Plummer）。

GPU 基本元件（RTX 3060，隨機資料）：prefix sum 10⁶ 個元素 0.06 ms、10⁷ 個 0.5 ms；radix sort 10⁶ 筆 9 ms、10⁷ 筆 96 ms。
