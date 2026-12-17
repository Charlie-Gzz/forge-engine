#!/usr/bin/env bash
# Run the ablation points (bench/ablation.py) from the Windows host (Git Bash), one (run, engine) chunk at a
# time, like bench/run_suite.sh. Resumable: finished points are skipped.
#   bash bench/run_ablation.sh [runs] [engines]     e.g.  bash bench/run_ablation.sh "1" "forge_cpp forge_cpp__no_graphs"
set -u
cd "$(dirname "$0")/.."
RUNS=${1:-"1 2 3"}
ENGINES=${2:-"forge_cpp forge_cpp__py_kv_scheduler forge_cpp__py_scheduler forge_cpp__ref_kernels forge_cpp__no_graphs forge_cpp__no_fp8_gemm forge_cpp__no_cutlass_gemm forge_cpp__no_prefill_kernel forge_cpp__no_prefix_cache"}
LOG=workdirs/bench/ablation.log
mkdir -p workdirs/bench
for r in $RUNS; do
  for e in $ENGINES; do
    if [ -f STOP ]; then echo "STOP file found, ending after the last finished chunk" | tee -a "$LOG"; exit 0; fi
    echo "[$(date -u +%FT%TZ)] chunk run=$r engine=$e" | tee -a "$LOG"
    docker ps -aq --filter name=forge-bench- | xargs -r docker rm -f > /dev/null  # nothing left on the port
    uv run --python 3.12 --no-project --with httpx==0.29.0 --with nvidia-ml-py==13.620.70 --with pyyaml==6.0.4 \
      python -m bench.ablation --engines "$e" --runs "$r" >> "$LOG" 2>&1
    rc=$?
    echo "[$(date -u +%FT%TZ)] chunk run=$r engine=$e exit=$rc" | tee -a "$LOG"
  done
done
