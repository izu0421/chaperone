#!/bin/bash
# Wait for the v2 re-screen to finish, then refresh the scored tables ONCE.
#
# A Monitor caps at 30 minutes and v2 has hours left, so re-arming it eleven
# times is pure churn. This exits when the work is done, which is the one
# notification actually wanted.
#
# It does NOT produce a shortlist: the ranking methods built tonight were
# invalidated by audits wf_f0749e5c (footprint null, crossing null) and
# wf_ea4e93b6 (median-polish decomposition is not unique, has no null, and its
# tail is a floor artefact). Refreshing the SCORES is safe; ranking them is not.
set -u
ROOT=/data/yzy21/yy/space_agent/structural_modelling
cd "$ROOT"
for _ in $(seq 1 900); do           # at most ~7.5 h at 30 s
  v=$(find results/v2_out -maxdepth 2 -name "*_summary_confidences.json" 2>/dev/null | wc -l)
  n=$(ps -eo pid,cmd | grep -c "[r]un_alphafold")
  m=$(ls run/v2_shard*.running 2>/dev/null | wc -l)
  # done when the folds are in, OR when every v2 shard has exited (a stall must
  # end the wait too, or a crashed run looks identical to a slow one)
  if [ "$v" -ge 4700 ] || [ "$m" -eq 0 ]; then
    echo "v2 stopped at $v folds ($m shards alive, $n AF3 processes)"
    break
  fi
  sleep 30
done
echo "=== refreshing scored tables ==="
micromamba run -n structmod python -I scripts/50_score_v2_screen.py --workers 10 2>&1 \
  | grep -Ei "COVERAGE|THE LIST|gate|stamped|Traceback" | head -14
micromamba run -n structmod python -I scripts/58_receptor_interface_topology.py --workers 10 2>&1 \
  | grep -Ei "reachable|REJECT --|stamped|Traceback" | head -8
echo "=== final foster90 ==="
micromamba run -n structmod python -I scripts/46_score_foster_calibration.py --arm hhfilter90 2>&1 \
  | grep -Ei "scored|AUROC|ranked FIRST|Traceback" | head -10
echo "=== done; no shortlist produced, by design ==="
