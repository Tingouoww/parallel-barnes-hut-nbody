#!/usr/bin/env bash
# Runs a command while sampling GPU and CPU clocks once a second.
#
#   scripts/monitor.sh OUTPUT_DIR -- python3 scripts/run_q3.py --config ... --output ...
#
# Writes OUTPUT_DIR/gpu-monitor.csv (nvidia-smi: SM / memory clock, power, temperature,
# utilisation, active clock-event reasons) and OUTPUT_DIR/cpu-monitor.csv (current frequency
# of every logical CPU in MHz). OUTPUT_DIR must already exist or be created by the command;
# the samplers start writing once it exists.
set -u
dir=${1:?usage: monitor.sh OUTPUT_DIR -- COMMAND...}
shift
[ "${1:-}" = "--" ] && shift
mkdir -p "$dir.monitor"

nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu,utilization.memory,memory.used,clocks_event_reasons.active \
  --format=csv -l 1 > "$dir.monitor/gpu-monitor.csv" &
gpu_pid=$!

(
  cpus=$(ls -d /sys/devices/system/cpu/cpu[0-9]* | sort -V)
  printf 'time'; for c in $cpus; do printf ',%s' "${c##*/}"; done; printf '\n'
  while :; do
    line=$(date +%H:%M:%S)  # one write per line, so stopping the sampler cannot leave half a line
    for c in $cpus; do line+=,$(( $(cat "$c/cpufreq/scaling_cur_freq") / 1000 )); done
    printf '%s\n' "$line"
    sleep 1
  done
) > "$dir.monitor/cpu-monitor.csv" &
cpu_pid=$!

"$@"
status=$?
kill "$gpu_pid" "$cpu_pid" 2>/dev/null
wait 2>/dev/null
# The run script refuses an existing output directory, so the samples go next to it until now.
if [ -d "$dir" ]; then
  mv "$dir.monitor"/* "$dir"/ && rmdir "$dir.monitor"
fi
exit $status
