#!/usr/bin/env bash
# Read-only look at a cluster: what hardware, scheduler and software does it have?
# Run on the login node:  bash hpc/probe.sh > probe.txt
# If GPUs are only on compute nodes, run it again inside a GPU job. Changes nothing.
section() { printf '\n== %s ==\n' "$1"; }
try() { if command -v "$1" >/dev/null 2>&1; then "$@" 2>&1 | head -n 40; else echo "$1: not found"; fi; }

section "System";     uname -srm; grep -E '^(NAME|VERSION)=' /etc/os-release 2>/dev/null; ldd --version 2>/dev/null | head -n 1
section "CPU and RAM"; try lscpu | grep -E 'Model name|^CPU\(s\)|Flags' | sed -E 's/(Flags:).*(avx2|avx512f).*/\1 has \2/' | cut -c1-120; try free -h
section "GPU";        try nvidia-smi --query-gpu=name,memory.total,driver_version,compute_mode --format=csv
section "Scheduler";  try sinfo -o "%P %a %l %D %c %m %G"; try qstat -q; try condor_status -total
section "Limits";     try sacctmgr -n show assoc user="$(id -un)" format=Account,Partition,QOS,MaxWall,GrpTRES
section "Disk";       df -h "$HOME" . 2>/dev/null
section "Software";   for c in python3 uv conda apptainer singularity git gcc; do printf '%s: ' "$c"; command -v "$c" || echo no; done
type module >/dev/null 2>&1 && module avail 2>&1 | grep -iE 'cuda|python|anaconda|apptainer|singularity' | head -n 20
section "Internet from this node"
for u in https://pypi.org/simple/ https://huggingface.co; do
  code=$(curl -s -o /dev/null -m 10 -w '%{http_code}' "$u" 2>/dev/null); echo "$u -> ${code:-no answer}"
done
