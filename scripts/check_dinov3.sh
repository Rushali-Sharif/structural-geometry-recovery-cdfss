#!/usr/bin/env bash
# Two-minute check before the long runs: DeepGlobe 1-shot, seed 0, 20 episodes, SGR on DINOv3 (add --sam3 for V7).
# It must print a [features] line with "matching blocks: [12, 12, 12]", a [cost] line, and a mIoU table.
# Usage: bash scripts/check_dinov3.sh <datapath> [--sam3]
set -e
cd "$(dirname "$0")/.."
DATA="$1"; shift
python test.py --datapath "$DATA" --backbone dinov3_timm --scale 1.28 --match_taps 12 12 12 \
  --benchmark deepglobe --nshot 1 --seeds 0 --max_episodes 20 "$@" \
  --logpath logs/check_dinov3 --log_every 10
