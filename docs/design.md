# 設計與實作說明

本文件收錄原本 README 中的詳細說明：命令列選項、程式架構、各後端的設計與驗證方式。編譯與執行請見 [README](../README.md)。

## 命令列選項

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
新欄位和舊版 CSV 不相容時會拒絕附加，請使用新檔案。完整方法、共用 API、實驗與圖表命令見 [docs/q2.md](q2.md)。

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
  q2-3080ti.json    Q2 在 nol-3080ti-E（i9-10980XE）上的實驗設定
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

