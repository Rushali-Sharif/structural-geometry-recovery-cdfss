#!/usr/bin/env bash
# DEVELOPMENT SNAPSHOT: runs modules/test_all_arms.py (all development arms). The paper's runs: scripts/.
# Final protocol with SAM3 (model/sam3_lead.py) on top of the locked method (bayu_aemlins_fill, DINOv3 ViT-B/16 through
# timm at 512 px, block 12 for matching): FSS-1000 all test queries; DeepGlobe / ISIC / Lung 600 episodes per run;
# fix_randseed(seed) before each run; 1- and 5-shot. Same episodes as scripts/run_final_dinov3.sh, so SGR alone
# (bayu_aemlins_fill) must reproduce that run's numbers.
# Arms, all scored on the same episodes (one SAM3 pass per support serves them all):
#   box only (PATNet protocol)  bayu_aemlins_fill (SGR alone), sam3_only, sam3_u03 (SAM3 alone), bayu_s3ext_fill (band),
#                               bayu_s3v7_fill (V7: SAM3 leads, SGR filters)
#   class name given            sam3_textex_only (SAM3 alone), bayu_s3tlead_fill (name lead), bayu_s3n1_fill (N1)
# K-shot: every support gets its own SAM3 canvas and the answers are pooled.
# Per benchmark / shot / seed: <key>.json, <key>_cost.json (incl. the SAM3 step's s/episode), <key>_episodes.npz.
# A rerun skips finished runs. Needs: bash scripts/install_sam3.sh and `export HF_TOKEN=<read token>`.
# Usage: bash scripts/run_final_sam3.sh <datapath> [seeds...]        (default seeds 0 1 2 3 4)
set -e
cd "$(dirname "$0")/../.."
DATA="$1"; shift
SEEDS="${@:-0 1 2 3 4}"
EP="${EPISODES:-600}"
SHOTS="${SHOTS:-1 5}"
for s in $SEEDS; do
  python modules/test_all_arms.py --datapath "$DATA" --backbone dinov3_timm --scale 1.28 --match_taps 12 12 12 \
    --benchmark all --nshot $SHOTS --seeds "$s" --episodes "$EP" --sam3 \
    --variants bayu_aemlins_fill sam3_only sam3_u03 bayu_s3ext_fill bayu_s3v7_fill \
               sam3_textex_only bayu_s3tlead_fill bayu_s3n1_fill \
    --logpath "logs/final_sam3_dinov3_timm_ep${EP}_s${s}" --log_every 200
done
