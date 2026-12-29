#!/usr/bin/env bash
# DEVELOPMENT SNAPSHOT: runs modules/test_all_arms.py (all development arms). The paper's runs: scripts/.
# Final protocol for the locked method (bayu_aemlins_fill), with its ablation (bayu_fill -> bayu_aem_fill).
# FSS-1000: all test queries; DeepGlobe / ISIC / Lung: 600 episodes per run (PATNet's code default, num=600).
# Seeds 0-4, 1- and 5-shot. Results per benchmark / shot / seed go to logs/final_<backbone>_s<seed>; a rerun
# skips the ones already finished, so an interrupted job can simply be started again.
# Usage: bash scripts/run_final.sh <datapath> [backbone] [seeds...]
set -e
cd "$(dirname "$0")/../.."
DATA="$1"; BB="${2:-dinov2}"; shift $(( $# >= 2 ? 2 : $# ))
SEEDS="${@:-0 1 2 3 4}"
for s in $SEEDS; do
  python modules/test_all_arms.py --datapath "$DATA" --backbone "$BB" --benchmark all --nshot 1 5 --seeds "$s" \
    --episodes 600 --variants bayu_fill bayu_aem_fill bayu_aemlins_fill \
    --logpath "logs/final_${BB}_s${s}" --log_every 200
done
