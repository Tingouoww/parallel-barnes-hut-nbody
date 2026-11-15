# Parallel Barnes-Hut N-body

NYCU Parallel Programming (2026 Fall) 期末專題：三維重力 Barnes-Hut N 體模擬中，樹建構與受力計算的平行化（OpenMP 與 CUDA）。

## 目前進度

| 部分 | 狀態 |
|---|---|
| 共用骨架（資料結構、後端介面、驅動器、Makefile） | 完成 |
| 循序 Barnes-Hut（五個階段） | 完成 |
| 工作負載產生器（uniform / plummer / collision） | 完成 |
| 驗證模組（直接加總誤差、能量漂移、樹結構檢查） | 完成 |
| OpenMP：邊界框、積分 | 完成 |
| OpenMP：樹建構，以 CAS 鎖插入（`--build lock`） | 完成 |
| OpenMP：樹建構，Morton + Karras；質心計算平行化 | 未開始 |
| OpenMP：受力計算排程與 costzones | 未開始 |
| CUDA：邊界框（reduction）、積分、受力計算基本版（每個 thread 一個粒子）、SoA 配置 | 完成 |
| CUDA：混合版本（CPU 建樹與質心計算後傳到 GPU，分段計時） | 完成 |
| CUDA：prefix sum、radix sort（自行實作，含單元測試） | 完成 |
| CUDA：受力計算依 Morton 順序處理粒子（`--force sort`） | 完成 |
| CUDA：受力計算的 warp 協同走訪（`--force warp`），含 CPU 參考實作 | 完成 |
| CUDA：Morton 建樹與質心計算（`--build gpu`，全 GPU 流程） | 完成 |

## 編譯與執行

需要 g++（C++17、OpenMP）與 make；CUDA 後端另外需要 CUDA Toolkit（`nvcc`）與 NVIDIA GPU。

```bash
make                    # 產生 ./bh（單精度）
make PRECISION=double   # 產生 ./bh_double
make test               # 跑驗證測試

make CUDA=1             # ./bh 另外包含 --backend cuda（預設 CUDA_ARCH=sm_86，其他 GPU 請改這個變數）
make test-cuda          # 以 CUDA_FMAD=false 編譯 ./bh_nofmad，測試 GPU prefix sum / radix sort，再對 cuda 後端跑驗證測試
```

```bash
./bh --dist plummer --n 100000 --steps 10 --theta 0.5
./bh --dist collision --n 20000 --steps 5 --validate-every 1 --check-tree
./bh --backend omp --build lock --threads 8 --n 1000000 --steps 5 --warmup 1 --csv results.csv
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
| `--build` | `omp` 後端的建樹策略：`seq`、`lock`；`cuda` 後端：`gpu`（在 GPU 上建樹與計算質心）、`seq` / `lock`（混合版本：在 CPU 上建樹後傳到 GPU） | `seq` |
| `--force` | `omp` 後端的受力計算策略：`seq`。`cuda` 後端：`seq`（依原始索引順序、各 thread 獨立走訪）、`sort`（每步先把粒子依 Morton 順序重排）、`warp`（warp 協同走訪），可用 `+` 組合，如 `sort+warp` | `seq` |
| `--threads` | `omp` 後端的執行緒數（`cuda` 後端搭配 `--build lock` 時亦同） | OpenMP 預設 |
| `--validate-every K` | 每 K 步與 O(N²) 直接加總比較（不計時） | 0（關閉） |
| `--check-tree` | 驗證時一併檢查樹結構 | 關閉 |
| `--max-err`、`--max-drift` | p99 相對誤差或能量漂移超過門檻時以狀態碼 2 結束 | 不檢查 |
| `--csv FILE` | 每個時間步附加一列（設定、各階段秒數、節點數、交互作用次數、驗證結果） | 不輸出 |

單位：G = 1、總質量 = 1、Plummer 尺度半徑 = 1。

## 程式架構

```
include/bh/
  types.hpp         real、Params、Particles（SoA）、BBox
  octree.hpp        八元樹（SoA、無指標）與編碼方式
  backend.hpp       Backend 介面：五個階段 + load/store
  stages.hpp        CPU 各階段函式宣告
  force_kernel.hpp  單一粒子的樹走訪（所有 CPU 受力計算策略共用）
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
```

每個時間步依序呼叫後端的五個階段，驅動器分別計時：

1. `compute_bbox()` 邊界框
2. `build_tree()` 樹建構
3. `compute_com()` 質心計算
4. `compute_forces()` 受力計算（同時記錄每個粒子的交互作用次數 `cost`）
5. `integrate(dt_kick, dt_drift)` leapfrog 積分

驗證在受力計算與積分之間進行，不列入計時。

### 新增 CPU 策略（建樹或受力計算）

1. 在 `include/bh/stages.hpp` 宣告函式，簽章與既有的相同，例如
   `void forces_omp_dynamic(Particles&, const Octree&, const Params&);`
2. 在 `src/cpu/` 新增實作檔。受力計算請呼叫 `force_on_particle()`，讓各策略只差在工作分配方式。
3. 在 `src/cpu/cpu_backend.cpp` 的 `kBuild` 或 `kForce` 表加一行，名稱即為命令列的 `--build` / `--force` 值。
4. 用驗證測試確認：`CONFIGS="--backend omp --force dynamic" bash tests/run_tests.sh`。
   測試會檢查誤差、能量與樹結構，並要求節點數、交互作用次數、誤差與能量和循序後端逐位數相同
   （各策略建出同一棵樹、走訪順序也相同，所以結果不應有任何差異）。

### CUDA 後端（`src/cuda/`）

粒子資料常駐 GPU（SoA）。`--build` 決定樹從哪裡來：`gpu` 是全 GPU 流程（見下方），`seq` / `lock` 是 proposal 中的「混合版本」。混合版本的每個時間步：

1. 邊界框：GPU 上兩層的 min/max reduction（每個 block 在 shared memory 內歸約，再由一個 block 歸約各 block 的結果），只把六個數字傳回主機。
2. 樹建構：把位置複製回主機，在 CPU 上以 `--build seq` 或 `lock` 建樹，再把 `child`、`size`、`next`、`key` 傳到 GPU。
3. 質心計算：在 CPU 上計算後把 `mass`、`comx/y/z` 傳到 GPU。
4. 受力計算：每個 thread 處理一個粒子、各自使用獨立的走訪堆疊。走訪規則與交互作用的加總順序和 `force_on_particle()` 完全相同（`forces.cu` 是它的 device 版本，修改其中一邊時要同步另一邊）。這是 Q3 的基準版本。
5. 積分：GPU kernel。

**全 GPU 流程（`--build gpu`）**：時間步內沒有主機與裝置間的資料傳輸（只有邊界框的六個數字與節點數）。

- 樹建構：計算 Morton 碼、radix sort，再由排序後的鍵值建樹。做法與 CPU 的 `build_tree_morton`（`src/cpu/tree_morton.cpp`）相同，建出的節點與節點編號也相同：深度 d 的節點對應「前 d 個八分區相同、且至少兩個鍵值」的極大連續區間，節點依區間的第一個鍵值 a 編號，起點為 a 的節點深度是 before(a)+1 到 shared(a)。每個 a 的節點數經 prefix sum 得到編號，之後每個 thread 獨立填好自己那個 a 的所有節點（以二分搜尋找出各子區間）。Morton 碼相同的粒子串成同一個最大深度的葉。
- 沒有開 `sort` 時粒子不重排，葉節點經由排序結果的索引指回原本的粒子，受力計算仍依原始順序進行；開了 `sort` 則粒子本身已是 Morton 順序。這就是 proposal 中「建樹一律用排序後的鍵值，開關只控制受力計算的處理順序」。
- 質心計算：建樹時記下每個節點的深度，從最深一層往上逐層計算，同一層的節點彼此獨立。算式與 CPU 相同（以倍精度累加子節點已儲存的值）。
- 驗證要用到主機上的樹（`--check-tree`、`warp-ref`）時才把樹複製回主機。

**粒子排序（`--force sort`）**：Q3 的第一個開關。每步在建樹前於 GPU 上計算粒子的 Morton 碼（算式與 `Octree::morton_key` 相同，鍵值與 CPU 建樹算出的逐位元一致）、以 radix sort 排序（鍵值, 索引），再依結果重排位置、速度與質量，之後 thread i 處理的就是 Morton 順序的第 i 個粒子。粒子的編號因此每步改變；樹的空間分割不變，節點數與交互作用總數和未排序時相同。排序時間列在 `build: keys and sort (gpu)`。

**warp 協同走訪（`--force warp`）**：Q3 的第二個開關，可與 `sort` 分別開關。同一個 warp 的 32 個 thread（連續的 32 個粒子）共用一個放在 shared memory 的走訪堆疊。只要其中任一個粒子需要展開某節點（節點太近，或節點包含該粒子），整個 warp 就一起展開；全部都接受時才用質心近似。這樣 warp 內的控制流程一致，代價是部分 thread 多算了交互作用，因此每粒子交互作用次數會增加、誤差只會變小。堆疊的每一項是（節點, 該深度取八分區用的位移, 每個 lane 一個位元的遮罩：節點是否包含該 lane 的粒子）。

展開的節點與循序版本不同，所以另外用 `--force warp-ref` 驗證：它在 CPU 上對每 32 個連續粒子模擬相同的規則與相同的交互作用順序（`warp_reference.cu`，循序、很慢，只供驗證）。`make test-cuda` 要求 `warp` 與 `warp-ref`、`sort+warp` 與 `sort+warp-ref` 的結果逐位數相同。

**平行基本元件（`primitives.cu`，不使用 Thrust / CUB）**：

- `Scan`：32 位元計數的 exclusive prefix sum。每個 block 在 shared memory 內掃描 1024 個元素，各 block 的總和遞迴掃描後再加回去。
- `RadixSort`：(64 位元鍵值, 32 位元值) 的穩定 LSD 排序，每次 8 位元、共 8 趟。每趟以 1024 個元素為一個 tile：warp 內對每個位數值做一次 ballot，得到每個元素在 tile 內同位數元素中的名次與 tile 的直方圖；直方圖經 prefix sum 得到各（位數, tile）的起點，最後 scatter。鍵值相同的元素保持原順序，所以 Morton 碼相同的粒子依索引排列。

每個階段返回前都會同步，驅動器的計時包含 kernel 的執行時間。後端另外透過 `Backend::stage_parts()` 回報建樹與質心計算階段內「複製到主機／CPU 計算／傳到裝置」各段的秒數，驅動器印在 summary 下方（目前不寫入 CSV）。`store()` 把位置、速度、加速度與 `cost` 複製回主機供驗證，不列入計時。

**與循序版本的比較**：nvcc 預設會把乘加合併成 FMA，結果與 CPU 只差在最後幾個位元（誤差統計一致到三位有效數字左右）。以 `CUDA_FMAD=false` 編譯時，節點數、交互作用次數、誤差與能量和循序後端逐位數相同，`make test-cuda` 用這個方式驗證（`--force sort` 會改變粒子編號，只比對節點數與交互作用次數；`warp` 則與 `warp-ref` 比對）。兩種編譯方式的執行時間沒有可見差異。

## 設計說明

- **八元樹**：只儲存內部節點，節點 0 是根。`child[8 * node + k]` 為 `-1`（空）、`>= 0`（內部節點索引）或 `<= -2`（葉，`leaf_head(c)` 取得粒子索引）。八分區編號 k 的 bit 0 / 1 / 2 分別代表 x / y / z 的上半部。
- **Morton 碼**：粒子座標在根節點的立方體內量化成每維 21 位元的整數，交錯成 63 位元的 Morton 碼，存在 `tree.key[i]`（由 `Octree::morton_key()` 計算）。粒子屬於哪個子節點由 Morton 碼決定：深度 d 的節點取 `(key >> (60 - 3 * d)) & 7`。
- **最大深度 21**：對應 63 位元 Morton 碼的解析度。深度 21 的格子不再切分，落在同一格的粒子（Morton 碼相同）以 `next[]` 串成鏈；其他葉節點都只有一個粒子。各種建樹方法都遵守這個規則，因此產生的樹相同、可以互相驗證。
- **節點陣列**：各陣列的長度是容量（跨時間步保留），有效節點是 `[0, num_nodes())`。平行建樹以每個執行緒一次領一塊（64 個）節點索引的方式配置，沒用完的索引留在範圍內成為空白節點（沒有子節點、`size` 與 `mass` 為 0、從根走不到），數量記在 `blank_nodes`。走訪整個節點陣列的程式要能略過它們。
- **鎖插入建樹（`--build lock`）**：各執行緒從根往下插入自己的粒子，只以原子 compare-and-swap 修改子節點欄位。空欄位直接 CAS 成葉；遇到已有粒子的葉，先 CAS 成 `LOCKED`，私下建好分開兩個粒子所需的節點，再以一次寫入發布；讀到 `LOCKED` 或 CAS 失敗就重讀重試。節點容量不足時整個建樹以兩倍容量重做（之後的時間步沿用）。
- **開啟準則**：`s / d < θ`，s 為節點邊長，d 為粒子到節點質心的距離；只使用單極（總質量與質心）。包含粒子自身的內部節點一律展開，不會被當成近似。
- **積分**：kick-drift leapfrog。第一步只做半步 kick，之後速度落後位置半步；驗證模組計算能量時會補回半步。
- **精度**：預設單精度，讓 CPU 與 GPU 的結果可以直接比較；驗證用的直接加總一律以倍精度計算。
- **不使用平行函式庫**：所有平行元件（reduction、prefix sum、radix sort、樹建構）皆自行實作。

## 驗證

`--validate-every K` 會對均勻抽樣的粒子（預設 1000 個）以倍精度直接加總計算加速度，回報相對誤差的中位數、p99、最大值，以及整體的 RMS 誤差；N ≤ 20000 時另外計算總能量與相對於第一次驗證的漂移。θ = 0 時每個節點都會展開，結果必須與直接加總一致（單精度下約 1e-6），這是檢查樹與走訪正確性最直接的方法。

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

## 初步量測

建樹階段每步時間的中位數（秒），N = 10⁶，單精度。機器是 Intel Core i5-14400（效能核與效率核混合、16 個邏輯處理器）上的 Docker，數字只供參考，正式結果要在實驗機器上重跑。

| 分布 | 循序 | lock 1 執行緒 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|---|
| uniform | 0.071 | 0.059 | 0.038 | 0.018 | 0.013 | 0.010 |
| plummer | 0.081 | 0.071 | 0.039 | 0.022 | 0.016 | 0.011 |

相對循序建樹的加速比在 8 執行緒約 5 倍、16 執行緒約 7 倍。此時仍為循序的質心計算（lock 建出的樹約 0.07 秒，循序建出的樹約 0.03 秒）已經比 4 執行緒以上的建樹慢，是下一個要平行化的階段。

CUDA 混合版本（RTX 3060，N = 10⁶，Plummer，θ = 0.5，單精度，每步時間的中位數，秒）。受力計算是未排序、無 warp 協同的基準版本：

| 階段 | 循序 | cuda `--build seq` | cuda `--build lock`（16 執行緒） |
|---|---|---|---|
| 邊界框 | 0.0009 | 0.00006 | 0.00006 |
| 樹建構（位置傳回 + CPU 建樹 + 樹傳到 GPU） | 0.062 | 0.068（0.001 + 0.065 + 0.002） | 0.013（0.001 + 0.009 + 0.003） |
| 質心計算（CPU 計算 + 傳到 GPU） | 0.021 | 0.020（0.020 + 0.0005） | 0.051（0.050 + 0.0007） |
| 受力計算 | 18.1 | 0.97 | 0.97 |
| 積分 | 0.0019 | 0.0002 | 0.0002 |

未排序時受力計算約快 19 倍（N = 20000 時約 38 倍），傳輸時間（約 4 ms）遠小於 CPU 建樹與質心計算。

Q3 兩個開關的效果（同一台機器，N = 10⁶，θ = 0.5，`--build lock` 16 執行緒）。每格是受力計算每步時間的中位數（秒），括號內是每粒子交互作用次數：

| 分布 | `seq` | `warp` | `sort` | `sort+warp` |
|---|---|---|---|---|
| uniform | 0.769（853） | 0.700（18146） | 0.098（853） | 0.038（1613） |
| plummer | 0.950（2073） | 0.822（22415） | 0.232（2073） | 0.066（2985） |
| collision | 0.876（1986） | 0.716（20047） | 0.198（1986） | 0.064（2897） |

- 排序使受力計算快 4 到 8 倍；每步的排序與重排花 9 ms，排序後 CPU 建樹也從約 9 ms 降到約 5 ms（粒子依空間順序插入）。
- 排序後再開 warp 協同走訪，交互作用多 1.4 到 1.9 倍，但時間再降為 1/2.6 到 1/3.5。
- 未排序時 warp 內的粒子散布在整個空間，協同走訪幾乎每個節點都得展開（交互作用多 10 到 20 倍），時間只略有改善：兩個開關要一起用才有意義。
- 以上只有時間與交互作用次數；分支效率等 Nsight Compute 指標尚未量測。

全 GPU 流程與混合版本（同一台機器，N = 10⁶，θ = 0.5，`--force sort+warp`，每步時間的中位數，秒）：

| 分布 | 流程 | 樹建構 | 質心計算 | 受力計算 | 總計 |
|---|---|---|---|---|---|
| uniform | 混合（`--build lock`，16 執行緒） | 0.0176 | 0.0215 | 0.0390 | 0.0781 |
| uniform | 全 GPU（`--build gpu`） | 0.0099 | 0.0020 | 0.0381 | 0.0504 |
| plummer | 混合（`--build lock`，16 執行緒） | 0.0190 | 0.0205 | 0.0673 | 0.1073 |
| plummer | 全 GPU（`--build gpu`） | 0.0096 | 0.0022 | 0.0669 | 0.0790 |

- 全 GPU 的樹建構 9.6 ms 中，Morton 碼與排序佔 8.8 ms，建樹本身只有 0.8 ms：radix sort 是下一個值得最佳化的地方。
- 質心計算在 GPU 上約 2 ms，循序的 CPU 版約 20 ms（混合版本目前只用循序的質心計算）。
- 混合版本每步的傳輸約 6 ms（位置傳回 2 ms、樹與質心傳到裝置 4 ms）。
- N = 10⁷（Plummer，全 GPU，`sort+warp`）：樹建構 0.103、質心計算 0.021、受力計算 0.766、總計 0.892 秒。
- 未排序時（`--build gpu --force seq`）受力計算為 1.11 秒（uniform）與 1.58 秒（Plummer），比混合版本搭配 `--build lock` 的 0.77 與 0.95 秒慢。兩者的樹相同、只有節點編號不同，原因尚未分析。

GPU 基本元件（RTX 3060，隨機資料）：prefix sum 10⁶ 個元素 0.06 ms、10⁷ 個 0.5 ms；radix sort 10⁶ 筆 9 ms、10⁷ 筆 96 ms。
