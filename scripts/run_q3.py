#!/usr/bin/env python3
"""Q3: GPU force-kernel switches, hybrid vs all-GPU pipeline, CPU vs GPU over N.

    python3 scripts/run_q3.py --config experiments/q3-local.json --output results/q3-local

Needs ./bh built with `make CUDA=1`, and Nsight Compute (ncu) for the ncu phase.
Writes to the output directory (standard library only):

  steps.csv  one row per time step (the driver's --csv columns plus `phase` and `repeat`)
  parts.csv  the parts of the build and centre-of-mass stages the cuda backend reports
             (host work, transfers), median per run as the driver prints them
  ncu.csv    force-kernel metrics from Nsight Compute, one row per profiled run;
             the reports themselves are in ncu/*.ncu-rep (open them with ncu-ui)
  meta.json  configuration, commit, compiler, CPU, GPU, driver, nvcc and ncu versions

The phases:

  error   one validated step per distribution, size, --build and --force of the switches
  timing  every configuration of the switches and of the scaling sweep, without validation,
          repeated; error and timing runs are shuffled together
  ncu     the force kernel of the second time step, once per distribution, size and --force
"""
import argparse
import csv
import itertools
import json
import random
import subprocess
from pathlib import Path

import experiment

# Force-kernel metrics. Branch efficiency: share of branch instructions whose threads all take
# the same target. Threads per warp instruction: 32 means no divergence and no idle lanes; it
# counts lanes whose predicate is false as well, the pred_on count leaves them out.
NCU_METRICS = [
    "gpu__time_duration.sum",
    "smsp__sass_average_branch_targets_threads_uniform.pct",
    "smsp__sass_branch_targets.sum",
    "smsp__sass_branch_targets_threads_divergent.sum",
    "smsp__thread_inst_executed_per_inst_executed.ratio",
    "smsp__inst_executed.sum",
    "smsp__thread_inst_executed.sum",
    "smsp__thread_inst_executed_pred_on.sum",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "sm__maximum_warps_per_active_cycle_pct",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "launch__registers_per_thread",
    "launch__shared_mem_per_block_static",
    "dram__bytes_read.sum",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "l1tex__t_sector_hit_rate.pct",
    "lts__t_sector_hit_rate.pct",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
]

# Metrics another GPU generation names differently: the name in NCU_METRICS and the others to try.
# Blackwell (GB20x) calls the DRAM read bytes dram__bytes_op_read.
NCU_ALIASES = {"dram__bytes_read.sum": ["dram__bytes_op_read.sum"]}


def cuda_args(build, force, threads):
    args = ["--backend", "cuda", "--build", build, "--force", force]
    return args + (["--threads", str(threads)] if build in ("seq", "lock") else [])


def cases(cfg):
    """(phase, repeat, bh arguments) of the error and timing runs."""
    sw, sc = cfg["switches"], cfg["scaling"]
    shape = ["--theta", str(cfg["theta"])]
    for dist, n, build, force in itertools.product(sw["distributions"], sw["sizes"], sw["builds"], sw["forces"]):
        yield "error", 0, shape + ["--dist", dist, "--n", str(n), "--steps", "1", "--validate-every", "1",
                                   "--samples", str(cfg["samples"])] + cuda_args(build, force, sw["threads"])

    timed = []  # (dist, n, configuration), each once
    for dist, n, build, force in itertools.product(sw["distributions"], sw["sizes"], sw["builds"], sw["forces"]):
        timed.append((dist, n, tuple(cuda_args(build, force, sw["threads"]))))
    for dist, n, config in itertools.product(sc["distributions"], sc["sizes"], sc["configs"]):
        if n <= config.get("max_n", n):
            timed.append((dist, n, tuple(config["args"])))
    timed = list(dict.fromkeys(timed))
    for repeat in range(cfg["repeats"]):
        for dist, n, config in timed:
            yield "timing", repeat, shape + ["--dist", dist, "--n", str(n), "--steps", str(cfg["steps"]),
                                             "--warmup", str(cfg["warmup"])] + list(config)


def ncu_cases(cfg):
    """(name, bh arguments) of the profiled runs: two steps, the second one's force kernel is measured."""
    nc = cfg.get("ncu")
    if not nc:
        return []
    build = nc.get("build", "gpu")
    return [(f"{dist}-n{n}-{build}-{force}",
             ["--theta", str(cfg["theta"]), "--dist", dist, "--n", str(n), "--steps", "2"]
             + cuda_args(build, force, cfg["switches"]["threads"]))
            for dist, n, force in itertools.product(nc["distributions"], nc["sizes"], nc["forces"])]


def stage_parts(stdout):
    """The 'parts of the stages above' lines of the driver's summary, as (name, seconds)."""
    parts, inside = [], False
    for line in stdout.splitlines():
        if line.startswith("parts of the stages"):
            inside = True
        elif inside and line.startswith("  "):
            name, value = line.strip().rsplit(None, 1)
            parts.append((name, float(value)))
        else:
            inside = False
    return parts


def profile(args, ncu, name, options, env):
    """Runs one ncu profile; returns its row for ncu.csv."""
    report = args.output / "ncu" / name
    experiment.run([ncu, "-k", "regex:force", "--launch-skip", "1", "--launch-count", "1",
                    "--metrics", ",".join(NCU_METRICS + [a for v in NCU_ALIASES.values() for a in v]), "-f", "-o", str(report),
                    args.binary, "--quiet", "--seed", str(args.seed)] + options, env)
    # The C locale keeps ncu from grouping digits in the numbers.
    raw = experiment.run([ncu, "--import", f"{report}.ncu-rep", "--csv", "--page", "raw", "--print-units", "base"],
                         dict(env, LC_ALL="C"))
    header, _units, values = list(csv.reader(raw.splitlines()))[:3]
    found = dict(zip(header, values))
    for metric, aliases in NCU_ALIASES.items():
        present = [a for a in aliases if a in found]
        if metric not in found and present:
            found[metric] = found[present[0]]
    missing = [m for m in NCU_METRICS if m not in found]
    if missing:
        raise SystemExit(f"ncu did not report {', '.join(missing)} for {name}")
    option = dict(zip(options[::2], options[1::2]))
    kernel = found["Kernel Name"].split("::")[-1].split("(")[0]
    return dict(dist=option["--dist"], n=option["--n"], build=option["--build"], force=option["--force"],
                kernel=kernel, **{m: found[m] for m in NCU_METRICS})


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--binary", default="./bh")
    parser.add_argument("--ncu", default="ncu")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true", help="list the runs and exit")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    args.seed = cfg["seed"]
    runs = list(cases(cfg))
    random.Random(cfg["run_order_seed"]).shuffle(runs)  # spreads slow drift over all configurations
    profiles = ncu_cases(cfg)
    if args.dry_run:
        for phase, repeat, options in runs:
            print(phase, repeat, " ".join(options))
        for name, options in profiles:
            print("ncu", 0, " ".join(options))
        print(len(runs), "runs,", len(profiles), "ncu profiles")
        return

    probe = subprocess.run([args.binary, "--backend", "cuda", "--n", "1000", "--steps", "1", "--quiet"],
                           capture_output=True, text=True)
    if probe.returncode != 0:
        raise SystemExit(f"{args.binary} cannot run --backend cuda (build it with `make CUDA=1`):\n{probe.stderr}")

    env, meta = experiment.begin(cfg, args.binary, args.output)
    meta.update(gpu=experiment.capture(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                        "--format=csv,noheader"]),
                nvcc=next((l for l in experiment.capture(["nvcc", "--version"]).split("\n") if "release" in l), ""),
                ncu=experiment.capture([args.ncu, "--version"]).split("\n")[-1] if profiles else None)
    (args.output / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    one_run = args.output / "run.csv"
    steps_writer = None
    total = len(runs) + len(profiles)
    with (args.output / "steps.csv").open("w", newline="", encoding="utf-8") as steps, \
         (args.output / "parts.csv").open("w", newline="", encoding="utf-8") as parts:
        parts_writer = csv.writer(parts)
        config_columns = ("dist", "n", "backend", "build", "com", "force", "threads", "force_order", "chunk",
                          "reorder")
        parts_writer.writerow(["phase", "repeat", *config_columns, "part", "seconds"])
        for i, (phase, repeat, options) in enumerate(runs, 1):
            print(f"[{i}/{total}] {phase} {repeat} {' '.join(options)}", flush=True)
            stdout = experiment.run([args.binary, "--quiet", "--csv", str(one_run), "--seed", str(args.seed)]
                                    + options, env)
            with one_run.open(newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            one_run.unlink()
            if steps_writer is None:
                steps_writer = csv.DictWriter(steps, fieldnames=["phase", "repeat"] + list(rows[0]))
                steps_writer.writeheader()
            for row in rows:
                steps_writer.writerow(dict(row, phase=phase, repeat=repeat))
            first = rows[0]
            for name, seconds in stage_parts(stdout):
                parts_writer.writerow([phase, repeat] + [first[k] for k in config_columns] + [name, seconds])
            steps.flush()
            parts.flush()

    if profiles:
        (args.output / "ncu").mkdir()
        with (args.output / "ncu.csv").open("w", newline="", encoding="utf-8") as out:
            writer = None
            for i, (name, options) in enumerate(profiles, len(runs) + 1):
                print(f"[{i}/{total}] ncu {' '.join(options)}", flush=True)
                row = profile(args, args.ncu, name, options, env)
                if writer is None:
                    writer = csv.DictWriter(out, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                out.flush()
    experiment.finish(meta, args.output)
    print(f"saved {len(runs)} runs and {len(profiles)} ncu profiles to {args.output}")


if __name__ == "__main__":
    main()
