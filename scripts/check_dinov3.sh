#!/usr/bin/env bash
# Two-minute check before the long runs: DeepGlobe 1-shot, seed 0, 20 episodes, the locked method on DINOv3.
# It must print a [features] line with "matching blocks: [12, 12, 12]", a [cost] line, and a mIoU table.
set -e
cd "$(dirname "$0")/.."
python test.py --datapath "$1" --backbone dinov3_timm --scale 1.28 --match_taps 12 12 12 \
  --benchmark deepglobe --nshot 1 --seeds 0 --max_episodes 20 --variants bayu_aemlins_fill \
  --logpath logs/check_dinov3 --log_every 10
