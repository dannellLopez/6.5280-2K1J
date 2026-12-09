#!/bin/sh
# Fixed full-depth speculation (--scheduler off) vs the adaptive scheduler's dynamic
# depth/branch control, across RTT and downlink rate. Run from the repository root:
#   sh tools/run_scheduler_sweep.sh captures/scheduler
#   python -m tools.summarize_ablation captures/scheduler
set -e
OUT=${1:?usage: run_scheduler_sweep.sh OUTPUT_DIR}
RTTS=${RTTS:-"30 120"}
RATES=${RATES:-"3000 12000"}
REPEATS=${REPEATS:-2}
mkdir -p "$OUT"
for sched in off adaptive; do
  python -m tools.model_sweep --output "$OUT/$sched" --scheduler "$sched" \
    --rtt-ms $RTTS --downlink-kbps $RATES --repeats "$REPEATS"
done
