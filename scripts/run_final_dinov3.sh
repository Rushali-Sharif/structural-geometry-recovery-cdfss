#!/usr/bin/env bash
# Final protocol on DINOv3, same locked method and ablation arms as run_final.sh (DINOv2), so the two backbones are
# compared on PATNet's own episodes: FSS-1000 all test queries; DeepGlobe / ISIC / Lung 600 episodes per run
# (PATNet's code default, num=600); fix_randseed(seed) before each run; seeds 0-4; 1- and 5-shot.
# DINOv3 = ViT-B/16 through timm (no Hugging Face token) at 512 px (--scale 1.28, 32x32 tokens), block 12 for
# support-query matching, default hypercolumn (blocks 6/9/12) for the query graph -- the screened configuration.
# Per benchmark / shot / seed it writes <key>.json (mIoU, FB-IoU), <key>_cost.json (s/episode, peak GPU memory) and
# <key>_episodes.npz (per-episode foreground I/U, for paired comparisons). A rerun skips finished runs.
# Usage: bash scripts/run_final_dinov3.sh <datapath> [seeds...]
# Set EPISODES=1200 to use the 1200-episode count many later papers report (default 600, as for DINOv2).
set -e
cd "$(dirname "$0")/.."
DATA="$1"; shift
SEEDS="${@:-0 1 2 3 4}"
EP="${EPISODES:-600}"
for s in $SEEDS; do
  python test.py --datapath "$DATA" --backbone dinov3_timm --scale 1.28 --match_taps 12 12 12 \
    --benchmark all --nshot 1 5 --seeds "$s" --episodes "$EP" \
    --variants bayu_fill bayu_aem_fill bayu_aemlins_fill \
    --logpath "logs/final_dinov3_timm_ep${EP}_s${s}" --log_every 200
done
