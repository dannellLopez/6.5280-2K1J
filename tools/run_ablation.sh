#!/bin/sh
# Paired sweeps for the predictor and block-patch ablations on one machine.
# Needs roms/pacman.gba and the built codec/worker. Run from the repository root:
#   sh tools/run_ablation.sh captures/ablation        # 60 ms RTT, 12 Mbit/s, 3 repeats
# Then:  python -m tools.summarize_ablation captures/ablation
# Quiet the machine first: other servers or clients skew the timings.
set -e
OUT=${1:?usage: run_ablation.sh OUTPUT_DIR}
RTT=${RTT:-60}
RATE=${RATE:-12000}
REPEATS=${REPEATS:-3}
mkdir -p "$OUT"
run() {  # name, extra flags
  name=$1; shift
  python -m tools.model_sweep --output "$OUT/$name" --rtt-ms "$RTT" --downlink-kbps "$RATE" \
    --repeats "$REPEATS" "$@"
}
run predictor-markov --predictor markov
run predictor-pacman --predictor pacman
run patches-rectangle
run patches-blocks --preview-delta
