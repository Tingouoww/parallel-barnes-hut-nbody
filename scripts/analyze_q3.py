#!/usr/bin/env python3
"""Q3: summarise the switches, scaling and Nsight Compute runs recorded by run_q3.py.

    python3 scripts/analyze_q3.py results/q3-local

Writes switches.csv, scaling.csv, ncu-summary.csv, summary.md and, when matplotlib is
installed, switches.png, scaling.png and ncu.png.

switches.csv     per distribution, size, build and --force: stage times (median over the
                 measured steps, then over the repeats), interactions per particle, the error
                 against direct summation, the force speedup over --force seq with the same
                 build, and the parts of the build and centre-of-mass stages
scaling.csv      per distribution, size and configuration: force and whole-step time, and the
                 speedup of every configuration over each CPU configuration
ncu-summary.csv  the force-kernel metrics with derived ratios: active threads per warp
                 instruction as a share of 32 (with and without the lanes whose predicate is
                 false), divergent branch share, sectors per request
"""
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from run_q3 import cuda_args  # the arguments run_q3.py gives the switch runs

STAGES = ("bbox_s", "build_s", "com_s", "force_s", "integrate_s", "total_s")
FORCE_ORDER = {"seq": 0, "sort": 1, "warp": 2, "sort+warp": 3}


FLAGS = {"--reorder"}  # bh options without a value


def config_key(row):
    """Every setting the driver records in a CSV row, so that different runs never share a key."""
    return (row["backend"], row["build"], row["com"], row["force"], int(row["threads"]), row["force_order"],
            int(row["chunk"]), int(row["reorder"]))


def args_key(args):
    """The config_key a list of bh arguments produces, with the driver's defaults."""
    opt, i = {}, 0
    while i < len(args):
        if args[i] in FLAGS:
            opt[args[i]] = True
            i += 1
        else:
            opt[args[i]] = args[i + 1]
            i += 2
    backend, build, force = opt.get("--backend", "seq"), opt.get("--build", "seq"), opt.get("--force", "seq")
    # As in main.cpp: OpenMP threads for the omp backend and for the CPU build of cuda --build lock.
    if backend == "omp" or (backend == "cuda" and build == "lock"):
        if "--threads" not in opt:
            sys.exit(f"give --threads explicitly in the configuration: {' '.join(args)}")
        threads = int(opt["--threads"])
    else:
        threads = 1
    force_order = "original" if force == "seq" else opt.get("--force-order", "morton")
    return (backend, build, opt.get("--com", "seq"), force, threads, force_order, int(opt.get("--chunk", 0)),
            1 if opt.get("--reorder") else 0)


def label(key):
    """A short name for a configuration; settings left at the driver's defaults are not shown."""
    backend, build, com, force, threads, force_order, chunk, reorder = key
    if backend == "cuda":
        return f"gpu {force}" if build == "gpu" else f"hybrid({build}) {force}"
    if backend == "omp":
        name = f"omp {build}/{com}/{force} {threads}t"
        if force != "seq" and force_order != "morton":
            name += f" order={force_order}"
        if chunk:
            name += f" chunk={chunk}"
        if reorder:
            name += " reorder"
        return name
    return "cpu seq"


def median_of_repeats(per_repeat):
    return statistics.median(statistics.median(values) for values in per_repeat.values())


def load(folder):
    cfg = json.loads((folder / "meta.json").read_text(encoding="utf-8"))["config"]
    errors, timed = {}, defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    with (folder / "steps.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            shape = (row["dist"], int(row["n"]))
            if row["phase"] == "error" and row["err_median"]:
                errors[shape + config_key(row)] = row
            elif row["phase"] == "timing" and row["is_warmup"] == "0":
                cell = timed[shape + config_key(row)]
                for stage in STAGES:
                    cell[stage][row["repeat"]].append(float(row[stage]))
                cell["interactions"][row["repeat"]].append(int(row["interactions"]) / int(row["n"]))
    times = {key: {name: median_of_repeats(rep) for name, rep in cell.items()} for key, cell in timed.items()}

    parts = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    with (folder / "parts.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["phase"] != "timing":  # the error runs are a single validated step
                continue
            parts[(row["dist"], int(row["n"])) + config_key(row)][row["part"]][row["repeat"]].append(float(row["seconds"]))
    parts = {key: {name: median_of_repeats(rep) for name, rep in cell.items()} for key, cell in parts.items()}

    ncu = []
    if (folder / "ncu.csv").exists():
        with (folder / "ncu.csv").open(newline="", encoding="utf-8") as f:
            ncu = list(csv.DictReader(f))
    return cfg, errors, times, parts, ncu


def switches(cfg, errors, times, parts):
    sw = cfg["switches"]
    part_names = sorted({p for cell in parts.values() for p, s in cell.items() if s > 0})
    table = []
    for dist in sw["distributions"]:
        for n in sw["sizes"]:
            for build in sw["builds"]:
                key = lambda force: (dist, n) + args_key(cuda_args(build, force, sw["threads"]))
                base = times.get(key("seq"))
                for force in sw["forces"]:
                    t = times.get(key(force))
                    if t is None:
                        continue
                    err = errors.get(key(force), {})
                    row = dict(dist=dist, n=n, build=build, force=force, **{s: t[s] for s in STAGES},
                               interactions_per_particle=t["interactions"],
                               force_speedup_vs_seq=base["force_s"] / t["force_s"] if base else "",
                               err_median=err.get("err_median", ""), err_p99=err.get("err_p99", ""))
                    row.update({p: parts.get(key(force), {}).get(p, "") for p in part_names})
                    table.append(row)
    return table


def scaling(cfg, times):
    sc = cfg["scaling"]
    keys = list(dict.fromkeys(args_key(c["args"]) for c in sc["configs"]))
    labels = [label(k) for k in keys]
    if len(set(labels)) != len(labels):
        sys.exit(f"two scaling configurations share a label: {labels}")
    cpu = [k for k in keys if k[0] != "cuda"]
    table = []
    for dist in sc["distributions"]:
        for n in sc["sizes"]:
            for key in keys:
                t = times.get((dist, n) + key)
                if t is None:
                    continue
                row = dict(dist=dist, n=n, config=label(key), force_s=t["force_s"], total_s=t["total_s"],
                           interactions_per_particle=t["interactions"])
                for c in cpu:
                    ref = times.get((dist, n) + c)
                    row[f"total_speedup_vs {label(c)}"] = ref["total_s"] / t["total_s"] if ref else ""
                table.append(row)
    return table


def ncu_summary(rows):
    def num(row, name):
        return float(row[name])
    table = []
    for r in sorted(rows, key=lambda r: (r["dist"], int(r["n"]), FORCE_ORDER.get(r["force"], 9))):
        table.append(dict(
            dist=r["dist"], n=int(r["n"]), build=r["build"], force=r["force"], kernel=r["kernel"],
            kernel_ms=num(r, "gpu__time_duration.sum") / 1e6,
            branch_efficiency_pct=num(r, "smsp__sass_average_branch_targets_threads_uniform.pct"),
            threads_per_warp_inst=num(r, "smsp__thread_inst_executed_per_inst_executed.ratio"),
            warp_execution_efficiency_pct=100 * num(r, "smsp__thread_inst_executed_per_inst_executed.ratio") / 32,
            # Without the lanes whose predicate is false (older ncu.csv files lack the metric).
            threads_per_warp_inst_pred_on=num(r, "smsp__thread_inst_executed_pred_on.sum") / num(r, "smsp__inst_executed.sum")
            if r.get("smsp__thread_inst_executed_pred_on.sum") else "",
            divergent_branch_share_pct=100 * num(r, "smsp__sass_branch_targets_threads_divergent.sum")
            / num(r, "smsp__sass_branch_targets.sum"),
            warp_instructions_millions=num(r, "smsp__inst_executed.sum") / 1e6,
            achieved_occupancy_pct=num(r, "sm__warps_active.avg.pct_of_peak_sustained_active"),
            theoretical_occupancy_pct=num(r, "sm__maximum_warps_per_active_cycle_pct"),
            sm_throughput_pct=num(r, "sm__throughput.avg.pct_of_peak_sustained_elapsed"),
            registers_per_thread=num(r, "launch__registers_per_thread"),
            static_shared_bytes_per_block=num(r, "launch__shared_mem_per_block_static"),
            dram_read_mb=num(r, "dram__bytes_read.sum") / 1e6,
            dram_throughput_pct=num(r, "dram__throughput.avg.pct_of_peak_sustained_elapsed"),
            l1_hit_pct=num(r, "l1tex__t_sector_hit_rate.pct"),
            l2_hit_pct=num(r, "lts__t_sector_hit_rate.pct"),
            sectors_per_request=num(r, "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum")
            / num(r, "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum")))
    return table


def write_csv(table, path):
    if not table:
        return
    names = list(dict.fromkeys(k for row in table for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=names)
        writer.writeheader()
        writer.writerows(table)


def fmt(value, spec):
    return "" if value == "" else format(float(value), spec)


def markdown(sw, sc, nc):
    lines = []
    for dist, n in dict.fromkeys((r["dist"], r["n"]) for r in sw):
        lines += [f"**{dist}，N = {n:,}：受力計算的開關**（每步時間中位數，秒；加速比相對於同一流程的 `seq`）", "",
                  "| 流程 | --force | 受力計算 | 加速比 | 每粒子交互作用 | 誤差 p99 | 樹建構 | 質心計算 | 整步 |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in sw:
            if (r["dist"], r["n"]) == (dist, n):
                pipeline = "全 GPU" if r["build"] == "gpu" else f"混合（{r['build']}）"
                lines.append(f"| {pipeline} | {r['force']} | {r['force_s']:.4f} | "
                             f"{fmt(r['force_speedup_vs_seq'], '.2f')}x | {r['interactions_per_particle']:.0f} | "
                             f"{fmt(r['err_p99'], '.2e')} | {r['build_s']:.4f} | {r['com_s']:.4f} | {r['total_s']:.4f} |")
        lines.append("")

    part_names = [k for k in (sw[0] if sw else {}) if ":" in k]
    if part_names:
        lines += ["**樹建構與質心計算的分段時間**（毫秒）", "",
                  "| 分布 | N | 流程 | --force | " + " | ".join(part_names) + " |",
                  "|---|---|---|---|" + "---|" * len(part_names)]
        for r in sw:
            if r["force"] in ("seq", "sort+warp"):
                cells = [fmt(1000 * r[p], ".2f") if r[p] not in ("", 0, 0.0) else "" for p in part_names]
                lines.append(f"| {r['dist']} | {r['n']:,} | {r['build']} | {r['force']} | " + " | ".join(cells) + " |")
        lines += ["", "誤差是抽樣粒子相對於直接加總的相對誤差，每個流程與 `--force` 各自驗證一次。"
                  "抽樣依粒子的原始編號（`sort` 重排後會放回原本順序），所以每一列比較的是同一批粒子。", ""]

    configs = list(dict.fromkeys(r["config"] for r in sc))
    cpu = [c for c in configs if not c.startswith(("gpu", "hybrid"))]
    for dist in dict.fromkeys(r["dist"] for r in sc):
        cell = {(r["n"], r["config"]): r for r in sc if r["dist"] == dist}
        sizes = sorted({n for n, _ in cell})
        best = min(configs, key=lambda c: sum(cell[n, c]["total_s"] for n in sizes if (n, c) in cell)
                   if c.startswith("gpu") and all((n, c) in cell for n in sizes) else float("inf"))
        lines += [f"**{dist}：每步整步時間對 N**（秒；最後幾欄是 `{best}` 相對於各 CPU 設定的加速比）", "",
                  "| N | " + " | ".join(configs) + " | " + " | ".join(f"vs {c}" for c in cpu) + " |",
                  "|---|" + "---|" * (len(configs) + len(cpu))]
        for n in sizes:
            cells = [fmt(cell[n, c]["total_s"], ".4g") if (n, c) in cell else "" for c in configs]
            speed = [fmt(cell[n, best][f"total_speedup_vs {c}"], ".0f") + "x"
                     if (n, best) in cell and cell[n, best][f"total_speedup_vs {c}"] != "" else "" for c in cpu]
            lines.append(f"| {n:,} | " + " | ".join(cells) + " | " + " | ".join(speed) + " |")
        lines.append("")

    if nc:
        lines += ["**受力計算 kernel（Nsight Compute）**：ncu 會把時脈鎖在基準頻率，kernel 時間只能彼此比較", "",
                  "| 分布 | N | --force | kernel ms | 分支效率 % | 每個 warp 指令的平均執行緒 | 同上，不含 predicate 為 false | "
                  "warp 指令（百萬） | achieved occupancy % | DRAM 讀取 MB | L1 命中 % | L2 命中 % | 每次請求的 sector |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in nc:
            lines.append(f"| {r['dist']} | {r['n']:,} | {r['force']} | {r['kernel_ms']:.2f} | "
                         f"{r['branch_efficiency_pct']:.2f} | {r['threads_per_warp_inst']:.1f} | "
                         f"{fmt(r['threads_per_warp_inst_pred_on'], '.1f')} | "
                         f"{r['warp_instructions_millions']:.0f} | {r['achieved_occupancy_pct']:.1f} | "
                         f"{r['dram_read_mb']:.0f} | {r['l1_hit_pct']:.1f} | {r['l2_hit_pct']:.1f} | "
                         f"{r['sectors_per_request']:.2f} |")
        lines.append("")
    return "\n".join(lines)


def plot(sw, sc, nc, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if sw:
        shapes = list(dict.fromkeys((r["dist"], r["n"]) for r in sw))
        fig, axes = plt.subplots(1, len(shapes), figsize=(4.5 * len(shapes), 4), squeeze=False, sharey=True)
        for ax, (dist, n) in zip(axes[0], shapes):
            sel = [r for r in sw if (r["dist"], r["n"]) == (dist, n)]
            forces = list(dict.fromkeys(r["force"] for r in sel))
            builds = list(dict.fromkeys(r["build"] for r in sel))
            width = 0.8 / len(builds)
            for j, build in enumerate(builds):
                values = {r["force"]: r["force_s"] for r in sel if r["build"] == build}
                ax.bar([i + j * width for i in range(len(forces))], [values.get(f, 0) for f in forces], width,
                       label="all-GPU" if build == "gpu" else f"hybrid ({build})")
            ax.set_xticks([i + width * (len(builds) - 1) / 2 for i in range(len(forces))], forces)
            ax.set(title=f"{dist}, N = {n:,}", ylabel="force time per step (s)")
            ax.grid(axis="y", alpha=0.3)
            ax.legend(fontsize=8)
        fig.suptitle("Force calculation with the Q3 switches")
        fig.tight_layout()
        fig.savefig(folder / "switches.png", dpi=150)
        plt.close(fig)

    if sc:
        dists = list(dict.fromkeys(r["dist"] for r in sc))
        fig, axes = plt.subplots(1, len(dists), figsize=(5 * len(dists), 4), squeeze=False, sharey=True)
        for ax, dist in zip(axes[0], dists):
            for config in dict.fromkeys(r["config"] for r in sc):
                pts = sorted((r["n"], r["total_s"]) for r in sc if (r["dist"], r["config"]) == (dist, config))
                ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=config)
            ax.set(title=dist, xlabel="N", ylabel="time per step (s)", xscale="log", yscale="log")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
        fig.suptitle("Whole time step against problem size")
        fig.tight_layout()
        fig.savefig(folder / "scaling.png", dpi=150)
        plt.close(fig)

    if nc:
        n = max(r["n"] for r in nc)
        sel = [r for r in nc if r["n"] == n]
        dists = list(dict.fromkeys(r["dist"] for r in sel))
        forces = list(dict.fromkeys(r["force"] for r in sel))
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), squeeze=False)
        width = 0.8 / len(dists)
        pred_on = all(r["threads_per_warp_inst_pred_on"] != "" for r in sel)
        for ax, (metric, title) in zip(axes[0], [("branch_efficiency_pct", "branch efficiency (%)"),
                                                  ("threads_per_warp_inst_pred_on" if pred_on
                                                   else "warp_execution_efficiency_pct",
                                                   "threads per warp instruction, predicate on (% of 32)" if pred_on
                                                   else "active threads per warp instruction (% of 32)")]):
            scale = 100 / 32 if metric == "threads_per_warp_inst_pred_on" else 1
            for j, dist in enumerate(dists):
                values = {r["force"]: scale * r[metric] for r in sel if r["dist"] == dist}
                ax.bar([i + j * width for i in range(len(forces))], [values.get(f, 0) for f in forces], width,
                       label=dist)
            ax.set_xticks([i + width * (len(dists) - 1) / 2 for i in range(len(forces))], forces)
            ax.set(title=title, ylim=(0, 105))
            ax.grid(axis="y", alpha=0.3)
            ax.legend(fontsize=8)
        fig.suptitle(f"Force kernel divergence, N = {n:,} (Nsight Compute)")
        fig.tight_layout()
        fig.savefig(folder / "ncu.png", dpi=150)
        plt.close(fig)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    folder = Path(sys.argv[1])
    cfg, errors, times, parts, ncu = load(folder)
    sw, sc, nc = switches(cfg, errors, times, parts), scaling(cfg, times), ncu_summary(ncu)
    write_csv(sw, folder / "switches.csv")
    write_csv(sc, folder / "scaling.csv")
    write_csv(nc, folder / "ncu-summary.csv")
    text = markdown(sw, sc, nc)
    (folder / "summary.md").write_text(text, encoding="utf-8")
    print(text)
    try:
        plot(sw, sc, nc, folder)
    except ImportError:
        print("matplotlib is not installed: no figures written")


if __name__ == "__main__":
    main()
