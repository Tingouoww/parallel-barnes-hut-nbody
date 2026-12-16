# Q3 CPU 基準（預設等待策略，對照組）

2026-12-15 10:09–10:12 在 nol-5090 執行，設定檔 `experiments/q3-cpu-default.json`，和 `q3-full.json` 的 CPU 16 執行緒基準相同。緊接在 `OMP_WAIT_POLICY=active` 那份之後跑，用來確認差異來自等待策略，而不是不同天執行。

結果、環境與檔案說明見 [`../q3-cpu-active-rtx5090/README.md`](../q3-cpu-active-rtx5090/README.md)。
