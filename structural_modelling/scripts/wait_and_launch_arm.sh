#!/bin/bash
# Launch the controlled product arm (scripts/67) once v2's shards have all
# exited, and not a moment before: all three H100s belong to v2 until then.
#
# Usage:  nohup bash scripts/wait_and_launch_arm.sh > logs/arm_watcher.log 2>&1 &
#
# HOW IT DECIDES v2 IS DONE, AND WHY NOT THE OBVIOUS WAY.
#
# Liveness is read from run/v2_shard<N>.running, each of which holds a PID, by
# testing /proc/<pid>. It is NOT read with `pgrep -f run_v2_fold`, because a
# watcher gated on a pattern matches the shell that launched it and its own
# command line: that has already fired two watchers in this project the instant
# they started. A PID either exists in /proc or it does not.
#
# The marker files are left alone. Each runner removes its own on EXIT via a
# trap; a marker whose PID is gone is a shard that was killed rather than one
# that finished, and this script treats that as "no longer running" but says so
# in the log rather than pretending v2 completed.
#
# A SHARD DYING IS NOT THE SAME AS v2 FINISHING, so the banner reports the fold
# count against the target either way and names which case it is. The arm is
# launched in both, because in both the GPUs are free -- but the log has to let
# a reader tell the difference, or a crashed v2 is indistinguishable from a
# clean one forever after.
set -u
ROOT=/data/yzy21/yy/space_agent/structural_modelling
TARGET=4769
NSHARD=3
POLL=120

cd "$ROOT" || exit 1
mkdir -p logs run

say() { echo "[arm-watcher $(date +%F' '%H:%M:%S)] $*"; }

v2_alive() {
  local n=0 f pid
  for f in "$ROOT"/run/v2_shard*.running; do
    [ -e "$f" ] || continue
    pid=$(cat "$f" 2>/dev/null) || continue
    [ -n "${pid:-}" ] || continue
    [ -d "/proc/$pid" ] && n=$((n + 1))
  done
  echo "$n"
}

folds() { find "$ROOT/results/v2_out" -maxdepth 2 -name '*_summary_confidences.json' 2>/dev/null | wc -l; }

say "watching; v2 shards alive = $(v2_alive), folds = $(folds)/$TARGET"
say "will launch $NSHARD arm shards from work/arm_inputs when the last one exits"

last=-1
while true; do
  alive=$(v2_alive)
  [ "$alive" -eq 0 ] && break
  now=$(folds)
  if [ "$now" != "$last" ]; then
    say "v2 running ($alive shards), $now/$TARGET folds"
    last=$now
  fi
  sleep "$POLL"
done

done_folds=$(folds)
say "=============================================================="
if [ "$done_folds" -ge "$TARGET" ]; then
  say "v2 COMPLETE: $done_folds/$TARGET folds. GPUs free."
else
  say "v2 STOPPED SHORT: $done_folds/$TARGET folds, $((TARGET - done_folds)) missing."
  say "  The shards are gone but the screen did not finish -- check logs/v2_shard*.log"
  say "  before trusting results/v2_scores.csv. Launching the arm anyway: the GPUs"
  say "  are free either way, and the arm does not depend on v2 being complete."
fi
say "=============================================================="

# Do not stack runs. An arm shard already alive means someone launched by hand.
running=0
for f in "$ROOT"/run/arm_shard*.running; do
  [ -e "$f" ] || continue
  pid=$(cat "$f" 2>/dev/null) || continue
  [ -n "${pid:-}" ] && [ -d "/proc/$pid" ] && running=$((running + 1))
done
if [ "$running" -gt 0 ]; then
  say "ABORT: $running arm shard(s) already running. Nothing launched."
  exit 0
fi
if [ ! -s "$ROOT/work/arm_manifest.csv" ]; then
  say "ABORT: work/arm_manifest.csv missing or empty. Run scripts/67 first."
  exit 1
fi

n_jobs=$(($(wc -l < "$ROOT/work/arm_manifest.csv") - 1))
say "launching $NSHARD shards over $n_jobs arm jobs"
for s in $(seq 0 $((NSHARD - 1))); do
  nohup bash "$ROOT/scripts/run_arm_fold.sh" "$s" "$s" "$NSHARD" \
    > "$ROOT/logs/arm_shard$s.log" 2>&1 &
  say "  shard $s -> gpu $s, pid $!, logs/arm_shard$s.log"
done
sleep 30
up=0
for f in "$ROOT"/run/arm_shard*.running; do
  [ -e "$f" ] || continue
  pid=$(cat "$f" 2>/dev/null) || continue
  [ -n "${pid:-}" ] && [ -d "/proc/$pid" ] && up=$((up + 1))
done
say "30 s after launch: $up/$NSHARD shards have registered a run marker"
[ "$up" -eq "$NSHARD" ] || say "  WARNING: a shard failed to start. Read logs/arm_shard*.log now."
say "watcher done."
