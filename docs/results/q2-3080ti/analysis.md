# Q2 on nol-3080ti-E (i9-10980XE): scheduling, locality, and costzones

On 18 identical cores and N = 10⁶, the four Morton-order strategies end within 10% of each other at 16 threads. Guided is the fastest for all three distributions. Costzones keeps the interaction counts exactly balanced (λ = 1.000) but its traversal is 2–4% slower than guided's, so equal interaction counts do not mean equal time. Static's λ grows as the distribution gets more clustered (1.07 → 1.14 → 1.17), yet it costs only 4–8% more time than guided because each thread keeps one contiguous Morton block.

## Run

- Machine: nol-3080ti-E, Intel Core i9-10980XE (18 cores / 36 threads, one socket, all cores identical), 128 GB, Ubuntu 24.04, run on the host (no Docker).
- Build: commit 2d4516c (main after PR #11/#12), g++ 13.3.0, `make -j PRECISION=float` (-O3 -fopenmp), single precision. The source tree was clean apart from the untracked configuration file, and `make test` on the host passed 393 tests before the run.
- OpenMP: OMP_DYNAMIC=FALSE, OMP_PLACES=cores, OMP_PROC_BIND=close: thread k runs on physical core k, never two threads on one core.
- Parameters: seed 42, θ = 0.5, ε = 0.01, dt = 0.01, `--build lock`, centre of mass `--com seq` (the default), Morton-packed force data, chunk 0.
- Configuration: [experiments/q2-3080ti.json](../../../experiments/q2-3080ti.json).
- Strategies: static, dynamic, guided, costzones (no `--force-order original` or chunk variants in this run).
- Strong scaling: N = 10⁶, uniform / plummer / collision, p = 1, 2, 4, 8, 16, 20 steps with the first 5 excluded.
- Weak scaling: N/p = 50,000, same distributions and thread counts.
- Collision series: N = 20,000, 2,000 steps, p = 4, 8, 16.
- 3 repeats per configuration, randomized order: 453 runs, 2026-12-08 16:40 → 2026-12-09 02:59 (UTC+8), no failed or timed-out run.
- Load: `uptime` every 5 minutes peaked at 8.9 and averaged 2.5. Our own runs use at most 16 threads, so no sample shows another heavy job (5-minute sampling can miss short ones).

Each metric is the median over the measured steps of a run, then the median over the 3 repeats. Speedups "vs seq" use the sequential backend (original particle order) at the same N and distribution; "self" divides the strategy's own 1-thread time by its p-thread time.

Regenerate the tables and figures:

~~~bash
python3 -m pip install -r requirements-analysis.txt
python3 scripts/analyze_q2.py --input docs/results/q2-3080ti --output docs/results/q2-3080ti
~~~

## Strong scaling, N = 10⁶

Force time per step (seconds):

| Distribution | Strategy | p = 1 | 2 | 4 | 8 | 16 | λ (p = 16) | Self speedup (p = 16) | Speedup vs seq (p = 16) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| uniform (seq 19.55) | static | 7.765 | 3.944 | 2.046 | 1.044 | 0.605 | 1.068 | 12.8x | 32.3x |
| | dynamic | 7.790 | 4.120 | 2.197 | 1.184 | 0.691 | 1.011 | 11.3x | 28.3x |
| | guided | 7.741 | 3.908 | 2.038 | 1.035 | **0.579** | 1.022 | 13.4x | 33.8x |
| | costzones | 7.780 | 3.919 | 2.045 | 1.051 | 0.592 | 1.000 | 13.1x | 33.0x |
| plummer (seq 32.49) | static | 17.476 | 8.737 | 4.672 | 2.434 | 1.403 | 1.138 | 12.5x | 23.2x |
| | dynamic | 17.551 | 8.936 | 4.666 | 2.459 | 1.435 | 1.014 | 12.2x | 22.6x |
| | guided | 17.391 | 8.727 | 4.512 | 2.286 | **1.306** | 1.046 | 13.3x | 24.9x |
| | costzones | 17.366 | 8.762 | 4.521 | 2.326 | 1.359 | 1.000 | 12.8x | 23.9x |
| collision (seq 27.35) | static | 17.751 | 8.483 | 4.437 | 2.281 | 1.366 | 1.171 | 13.0x | 20.0x |
| | dynamic | 18.124 | 8.623 | 4.502 | 2.375 | 1.386 | 1.013 | 13.1x | 19.7x |
| | guided | 17.718 | 8.576 | 4.396 | 2.213 | **1.266** | 1.052 | 14.0x | 21.6x |
| | costzones | 17.616 | 8.377 | 4.389 | 2.247 | 1.313 | 1.000 | 13.4x | 20.8x |

- **Locality comes first.** At p = 1 the Morton-packed strategies are already 2.5x (uniform), 1.9x (plummer) and 1.5x (collision) faster than the sequential backend, which walks the particles in their original order. This is why the speedups vs seq exceed the thread count. The self speedups, 11.3x–14.0x at 16 threads (efficiency 0.70–0.87), measure the parallel scaling alone.
- **Guided is fastest everywhere,** 2–4% ahead of costzones and 4–8% ahead of static at 16 threads.
- **Dynamic (chunk 1) is the slowest on uniform,** 19% behind guided: per-particle scheduling costs more than the imbalance it removes when the work is already even.
- **Static's λ tracks clustering:** 1.068 → 1.138 → 1.171 from uniform to collision at 16 threads (1.003 → 1.082 → 1.051 at 8 threads). Its time stays close to the best because each thread walks one contiguous Morton block.
- **Costzones balances counts, not time.** Its λ is 1.000 and its partition step costs only 1.4–5 ms, but its traversal alone is still slower than guided's (0.577 vs 0.565 s on uniform, 1.343 vs 1.291 s on plummer). The cost of one interaction is not the same everywhere (cache behaviour differs between regions), so equal interaction counts leave some threads finishing later.

## Collision series (N = 20,000, 2,000 steps)

Force time per step (milliseconds); the sequential backend takes 224.9 ms:

| p | static | dynamic | guided | costzones |
|---:|---:|---:|---:|---:|
| 4 | 51.73 (λ 1.087) | 51.50 (λ 1.050) | **47.42** (λ 1.045) | 49.70 (λ 1.001) |
| 8 | 28.70 (λ 1.233) | 27.73 (λ 1.017) | **24.81** (λ 1.043) | 25.92 (λ 1.001) |
| 16 | 17.16 (λ 1.262) | 16.74 (λ 1.018) | **14.77** (λ 1.059) | 15.72 (λ 1.002) |

- While the two clusters collide, the previous step's cost stays a good estimate: costzones keeps λ ≤ 1.002 over all 2,000 steps.
- Static is the most imbalanced (λ 1.26 at 16 threads) and the slowest, 16% behind guided.

## Weak scaling (N/p = 50,000)

Weak time efficiency at 16 threads is 0.43–0.51 (uniform), 0.52–0.57 (plummer) and 0.50–0.55 (collision); guided is the highest in each distribution. Barnes-Hut work grows faster than N (deeper trees, more interactions per particle), so this measure stays below 1 even for perfect scaling.

## Compared with the local run (i5-14400)

The local run (docs/results/q2-local) used N = 20,000 on a hybrid CPU (performance and efficiency cores) under Windows. Most numbers are not directly comparable because N differs, but two conclusions hold on both machines: guided has the lowest force time at 16 threads in every distribution, and costzones' perfect λ does not make it the fastest.

The λ of dynamic scheduling does differ. For the collision distribution at N = 20,000 and 16 threads, the local run gives λ = 1.15 (its 20-step strong-scaling run) and this machine 1.018 (the 2,000-step series). On a hybrid CPU, dynamic scheduling hands more particles to the faster cores, so the interaction counts per thread become unequal by design. On identical cores λ stays near 1. λ is therefore a measure of work balance only on homogeneous cores. On the main platform (Core Ultra 7 265K, 8 performance + 12 efficiency cores), report it with the core types in mind.

## Caveats

- The centre of mass is sequential (`--com seq`, 0.083–0.100 s per step). At 16 threads it is 6–13% of the step (13% on uniform), so total-time speedups are capped by it; use `--com level` where total time matters.
- Only one N (10⁶) for strong scaling; no `--force-order original` or chunk-size variants. The locality and chunk questions rest on the local run.
- Single machine, single day; λ and time come from the same runs.

Figures in this folder: `strong-*.png` (time, λ, speedup, efficiency per distribution), `stages-*.png` (stage breakdown), `locality-*.png`, `collision-*.png`, `weak-time-efficiency.png`; PDFs alongside. Raw data alongside: the [manifest](manifest.json) (commands, configuration, environment, hardware, compiler, binary hash, completion), [raw step data](steps.csv.gz), [summary table](summary.csv), [source snapshot](source.zip), [platform.txt](platform.txt) (`lscpu` and `uptime` at the start), [load.log](load.log) (`uptime` every 5 minutes) and [audit.json](audit.json) (analysis package versions). The per-run logs stay on nol-3080ti-E in /ssd/hsinlun/parallel-barnes-hut-nbody/results/q2-3080ti/runs.
