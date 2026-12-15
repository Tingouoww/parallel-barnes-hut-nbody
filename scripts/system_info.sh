#!/usr/bin/env bash
# Records the hardware and software environment of an experiment machine.
#
#   scripts/system_info.sh results/q3-gpu-compare-rtx5080/system.txt
#
# Memory module details (speed, part number) come from dmidecode, which needs root: the
# script uses `sudo -n` and notes when it could not; run `sudo dmidecode -t memory` then.
out=${1:?usage: system_info.sh OUTPUT_FILE}

section() { printf '\n===== %s =====\n' "$1"; }
run() { printf '$ %s\n' "$*"; "$@" 2>&1 || printf '(failed: %s)\n' "$*"; }

{
  section "date / host"
  run date --iso-8601=seconds
  run hostnamectl --static

  section "software"
  run lsb_release -ds
  run uname -srvm
  run g++ --version
  run nvcc --version
  run ncu --version
  run python3 --version
  printf 'git: %s%s\n' "$(git rev-parse --short HEAD 2>/dev/null)" \
    "$( [ -n "$(git status --porcelain 2>/dev/null)" ] && echo ' (dirty)')"

  section "motherboard / BIOS"
  for f in board_vendor board_name bios_vendor bios_version bios_date; do
    printf '%-14s %s\n' "$f" "$(cat /sys/class/dmi/id/$f 2>/dev/null)"
  done

  section "CPU"
  run lscpu
  printf '\nper-CPU max frequency (kHz):\n'
  for c in /sys/devices/system/cpu/cpu[0-9]*; do
    printf '%s=%s ' "${c##*/}" "$(cat "$c/cpufreq/cpuinfo_max_freq" 2>/dev/null)"
  done
  printf '\n\ngovernor: %s\n' "$(sort -u /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor 2>/dev/null | tr '\n' ' ')"
  printf 'energy_performance_preference: %s\n' \
    "$(sort -u /sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference 2>/dev/null | tr '\n' ' ')"
  printf 'intel_pstate no_turbo: %s\n' "$(cat /sys/devices/system/cpu/intel_pstate/no_turbo 2>/dev/null)"

  section "memory"
  run free -h
  if sudo -n true 2>/dev/null; then
    run sudo -n dmidecode -t memory
  else
    echo "dmidecode needs root: run 'sudo dmidecode -t memory' and add its output here"
    run lshw -short -C memory
  fi

  section "GPU"
  run nvidia-smi
  run nvidia-smi --query-gpu=name,uuid,vbios_version,driver_version,memory.total,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,persistence_mode,power.limit,power.default_limit,power.max_limit,clocks.max.sm,clocks.max.memory --format=csv
  run nvidia-smi -q -d CLOCK,POWER,PERFORMANCE,TEMPERATURE

  section "load at the time of recording"
  run uptime
  ps -eo pid,user,pcpu,pmem,comm --sort=-pcpu | head -15
} > "$out"
echo "wrote $out"
