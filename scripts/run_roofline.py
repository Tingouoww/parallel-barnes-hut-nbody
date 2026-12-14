#!/usr/bin/env python3
"""Roofline data of the CUDA kernels (issue #18), and the figures.

    python3 scripts/run_roofline.py --output results/roofline        # profile with ncu
    python3 scripts/run_roofline.py --output results/roofline --plot # tables and figures only

Run from the repository root with ./bh built by `make CUDA=1` (single precision).
ncu locks the clocks to base; the peaks come from the same reports, so points and roofs match.

  roofline.csv  one row per run and kernel: totals over the launches of the second time step
  ncu/*.ncu-rep the reports, with ncu's own hierarchical roofline section
"""
import argparse, csv, itertools, json, subprocess, collections
from pathlib import Path

DISTS = ["plummer", "uniform", "collision"]
SIZES = [1000000, 10000000]
FORCES = ["seq", "sort", "warp", "sort+warp"]
OPS = ["fadd", "fmul", "ffma", "dadd", "dmul", "dfma"]
SUMS = [f"smsp__sass_thread_inst_executed_op_{o}_pred_on.sum" for o in OPS] + [
    "gpu__time_duration.sum", "dram__bytes.sum", "lts__lts2xbar_cycles_active.sum",
    "l1tex__lsu_writeback_active_mem_lgds.sum", "smsp__inst_executed.sum", "smsp__cycles_elapsed.sum",
    "smsp__thread_inst_executed_pred_on.sum"]
PEAKS = ["sm__sass_thread_inst_executed_op_ffma_pred_on.sum.peak_sustained",
         "sm__sass_thread_inst_executed_op_dfma_pred_on.sum.peak_sustained",
         "sm__cycles_elapsed.avg.per_second",
         "dram__bytes.sum.peak_sustained", "dram__cycles_elapsed.avg.per_second",
         "lts__lts2xbar_cycles_active.sum.peak_sustained", "lts__cycles_elapsed.avg.per_second",
         "l1tex__lsu_writeback_active_mem_lgds.sum.peak_sustained", "l1tex__cycles_elapsed.avg.per_second"]


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode:
        raise SystemExit(f"failed: {' '.join(cmd)}\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}")
    return p.stdout


def kernel(name):
    return name.split("(")[0].split("<")[0].split("::")[-1].split()[-1]


def profile(out, dist, n, force, theta, seed):
    name = f"{dist}-n{n}-gpu-{force}"
    rep = out / "ncu" / name
    only = [] if force == "sort+warp" else ["-k", "regex:force"]   # the build is the same in all
    run(["ncu", *only, "--section", "SpeedOfLight_HierarchicalSingleRooflineChart",
         "--section", "WarpStateStats",
         "--metrics", ",".join(SUMS + PEAKS), "-f", "-o", str(rep), "./bh", "--quiet", "--seed", str(seed),
         "--theta", str(theta), "--dist", dist, "--n", str(n), "--steps", "2",
         "--backend", "cuda", "--build", "gpu", "--force", force])
    raw = run(["env", "LC_ALL=C", "ncu", "--import", f"{rep}.ncu-rep", "--csv", "--page", "raw", "--print-units", "base"])
    rows = list(csv.DictReader(l for l in raw.splitlines() if l.startswith('"')))[1:]
    groups = collections.OrderedDict()
    for r in rows:
        groups.setdefault(kernel(r["Kernel Name"]), []).append(r)
    num = lambda r, k: float(r[k].replace(",", ""))
    for k, launches in groups.items():
        if len(launches) % 2 == 0:
            launches = launches[len(launches) // 2:]   # second time step only
        row = dict(dist=dist, n=n, force=force, kernel=k, launches=len(launches))
        row.update({m: sum(num(r, m) for r in launches) for m in SUMS})
        t = [num(r, "gpu__time_duration.sum") for r in launches]
        row.update({m: sum(num(r, m) * w for r, w in zip(launches, t)) / sum(t) for m in PEAKS})  # time-weighted
        if k.startswith("force"):
            (out / "stalls").mkdir(exist_ok=True)
            (out / "stalls" / f"{name}.json").write_text(json.dumps(
                {c: v for c, v in launches[-1].items() if "warp" in c and "throughput" not in c}, indent=1))
        yield row


def derive(r):
    """Rates in FLOP/s and bytes/s, shares of the peaks."""
    g = lambda k: float(r[k])
    s = g("gpu__time_duration.sum") * 1e-9
    op = {o: g(f"smsp__sass_thread_inst_executed_op_{o}_pred_on.sum") for o in OPS}
    d = dict(ms=s * 1e3, fp32=op["fadd"] + op["fmul"] + 2 * op["ffma"], fp64=op["dadd"] + op["dmul"] + 2 * op["dfma"])
    sm = g(PEAKS[2])
    d["peak32"], d["peak64"] = 2 * g(PEAKS[0]) * sm, 2 * g(PEAKS[1]) * sm
    for lv, total, peak, hz, w in (("dram", "dram__bytes.sum", PEAKS[3], PEAKS[4], 1),
                                   ("l2", "lts__lts2xbar_cycles_active.sum", PEAKS[5], PEAKS[6], 32),
                                   ("l1", "l1tex__lsu_writeback_active_mem_lgds.sum", PEAKS[7], PEAKS[8], 128)):
        d[lv + "_bytes"] = g(total) * w
        d[lv + "_bw"] = g(total) * w / s
        d[lv + "_peak"] = g(peak) * w * g(hz)
        d[lv + "_pct"] = 100 * d[lv + "_bw"] / d[lv + "_peak"]
        d[lv + "_ai"] = d["fp32"] / (g(total) * w) if g(total) else float("inf")
    d["flops"] = d["fp32"] / s
    d["fp32_pct"] = 100 * d["flops"] / d["peak32"]
    d["fp64_pct"] = 100 * d["fp64"] / s / d["peak64"]
    d["issue_pct"] = 100 * g("smsp__inst_executed.sum") / g("smsp__cycles_elapsed.sum")  # 1 warp inst/cycle/SMSP
    return d


def report(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader((out / "roofline.csv").open()))
    for r in rows:
        r.update(derive(r))
    lines = ["| dist | N | force | kernel | ms | GFLOP/s | FP32 % | FP64 % | DRAM % | L2 % | L1 % | issue % | FLOP/B DRAM | L2 | L1 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append("| {dist} | {n} | {force} | {kernel} | {ms:.3f} | {a:.1f} | {fp32_pct:.1f} | {fp64_pct:.1f} | {dram_pct:.1f} | "
                     "{l2_pct:.1f} | {l1_pct:.1f} | {issue_pct:.1f} | {dram_ai:.3g} | {l2_ai:.3g} | {l1_ai:.3g} |".format(a=r["flops"] / 1e9, **r))
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    colors = dict(zip(FORCES, ["#d62728", "#ff7f0e", "#9467bd", "#1f77b4"]))
    marks = {"dram": "o", "l2": "s", "l1": "^"}
    x = [10 ** (e / 20) for e in range(-60, 101)]
    for dist, n in sorted({(r["dist"], int(r["n"])) for r in rows}):
        sel = [r for r in rows if r["dist"] == dist and int(r["n"]) == n and r["kernel"].startswith("force")]
        top = sel[-1]
        fig, ax = plt.subplots(figsize=(8, 5.5))
        for lv, ls in (("dram", "-"), ("l2", "--"), ("l1", ":")):
            ax.plot(x, [min(top["peak32"], a * top[lv + "_peak"]) / 1e9 for a in x], "k" + ls, lw=1.2,
                    label=f"{lv.upper()} roof {top[lv + '_peak'] / 1e12:.2f} TB/s")
        for r in sel:
            for lv in marks:
                if 0 < r[lv + "_ai"] < 1e5:
                    ax.plot(r[lv + "_ai"], r["flops"] / 1e9, marks[lv], color=colors[r["force"]], ms=8,
                            label=r["force"] if lv == "dram" else None)
        ax.set(xscale="log", yscale="log", xlabel="Arithmetic intensity (FP32 FLOP / byte); circle DRAM, square L2, triangle L1",
               ylabel="GFLOP/s", title=f"Force kernels, {dist}, N = {n:,}; FP32 peak {top['peak32'] / 1e12:.1f} TFLOP/s at base clock")
        ax.grid(alpha=.3, which="both", lw=.4)
        ax.legend(fontsize=8)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(out / f"roofline-{dist}-n{n}.{ext}", dpi=200)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--plot", action="store_true")
    p.add_argument("--quick", action="store_true", help="one small run, to test the metrics")
    a = p.parse_args()
    if not a.plot:
        (a.output / "ncu").mkdir(parents=True)
        cases = [("plummer", 100000, "sort+warp")] if a.quick else list(itertools.product(DISTS, SIZES, FORCES))
        (a.output / "meta.json").write_text(json.dumps(dict(
            theta=0.5, seed=42, steps=2, commit=run(["git", "rev-parse", "HEAD"]).strip(),
            gpu=run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]).strip(),
            ncu=run(["ncu", "--version"]).strip().splitlines()[-1]), indent=2))
        writer = None
        with (a.output / "roofline.csv").open("w", newline="") as f:
            for i, (d, n, force) in enumerate(cases, 1):
                print(f"[{i}/{len(cases)}] {d} {n} {force}", flush=True)
                for row in profile(a.output, d, n, force, 0.5, 42):
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                f.flush()
    report(a.output)


if __name__ == "__main__":
    main()
