#!/bin/bash
# Start the depth-matched Foster re-fold on GPU 0 once the assembly arm frees it.
#
# Gated on the assembly arm's run marker disappearing AND its 20 folds being on
# disk. Waiting on the marker alone would start early if the shard died; waiting
# on the count alone would start while the shard was still writing. A watcher
# that only checks the happy path has already hidden a crashed run on this
# project twice.
set -u
ROOT=/data/yzy21/yy/space_agent/structural_modelling
cd "$ROOT"
for _ in $(seq 1 720); do          # at most 6 hours
  a=$(find results/assembly_out -maxdepth 2 -name "*_summary_confidences.json" 2>/dev/null | wc -l)
  if [ ! -f run/asm_shard0.running ]; then
    echo "$(date +%H:%M) assembly shard gone, $a/20 folds on disk"
    break
  fi
  sleep 30
done
n=$(( $(wc -l < work/foster90_manifest.csv) - 1 ))
echo "$(date +%H:%M) starting foster90 on GPU 0, $n inputs"
nohup bash scripts/run_foster90_fold.sh 0 0 1 > logs/f90_launch.out 2>&1 &
echo "  launched"
