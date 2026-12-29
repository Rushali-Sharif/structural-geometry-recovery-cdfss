#!/usr/bin/env bash
# DEVELOPMENT SNAPSHOT: runs modules/test_all_arms.py (all development arms). The paper's runs: scripts/.
# Quick screen: seed 13, 50 episodes per run. Reference (DINOv2, seed 13), FSS DG ISIC Lung, 1-shot then 5-shot:
#   bayu: 85.88 34.41 55.85 87.57 (65.93) | 88.75 50.14 65.71 87.62 (73.05)
# Usage: bash scripts/run_screen.sh <datapath> [backbone]
set -e
cd "$(dirname "$0")/../.."
python modules/test_all_arms.py --datapath "$1" --backbone "${2:-dinov2}" --benchmark all --nshot 1 5 --seeds 13 \
  --max_episodes 50 --variants glob bayu bayu_fill --logpath "logs/screen_${2:-dinov2}_s13" --log_every 25
