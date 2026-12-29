#!/usr/bin/env bash
# DEVELOPMENT SNAPSHOT: runs modules/test_all_arms.py (all development arms). The paper's runs: scripts/.
# Full protocol, seed 0: FSS-1000 all 2400 test queries; DeepGlobe / ISIC / Lung 1200 episodes each.
# (PATNet's code default is 600 episodes; pass --episodes 600 to match that instead.)
# Usage: bash scripts/run_full.sh <datapath> [backbone] [seed]
set -e
cd "$(dirname "$0")/../.."
python modules/test_all_arms.py --datapath "$1" --backbone "${2:-dinov2}" --benchmark all --nshot 1 5 --seeds "${3:-0}" \
  --episodes 1200 --variants glob bayu bayu_fill --logpath "logs/full_${2:-dinov2}_s${3:-0}" --log_every 200
