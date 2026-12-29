#!/usr/bin/env bash
# The full V7 run (SGR + SAM3, the paper's headline), with SGR alone scored on the same episodes.
# PATNet protocol: FSS-1000 every test query; DeepGlobe / ISIC / Lung 600 episodes per run; fix_randseed(seed) before
# each run; box prompt only (no class name). DINOv3 ViT-B/16 (timm) at 512 px, block 12 for matching; SAM3 in fp32.
# Writes, per benchmark / shot / seed, to logs/v7_dinov3_timm_ep<EP>_s<seed>/:
#   <key>.json           mIoU and FB-IoU of bayu_aemlins_fill (SGR) and bayu_s3v7_fill (V7)
#   <key>_cost.json      SGR and SAM3 seconds per episode, peak GPU memory
#   <key>_episodes.npz   per-episode foreground I / U of both arms (paired comparisons), SAM3 instance counts
# A rerun skips the (benchmark, shot, seed) runs already finished, so an interrupted job can simply be restarted.
# Needs: bash scripts/install_sam3.sh, and the gated SAM3 weights (export HF_TOKEN=<read token>, or SAM3_CKPT=/path/sam3.pt).
# Usage: bash scripts/run_v7.sh <datapath> [seeds...]                     (default seeds 0 1 2 3 4)
#   BENCH="fss lung" SHOTS="5" bash scripts/run_v7.sh <datapath> 1 2 3 4  (only some benchmarks / shots)
set -e
cd "$(dirname "$0")/.."
DATA="$1"; shift
SEEDS="${@:-0 1 2 3 4}"
EP="${EPISODES:-600}"
SHOTS="${SHOTS:-1 5}"
BENCH="${BENCH:-all}"
CKPT=()
if [ -n "${SAM3_CKPT:-}" ]; then CKPT=(--sam3_ckpt "$SAM3_CKPT"); fi
for s in $SEEDS; do
  python test.py --datapath "$DATA" --backbone dinov3_timm --scale 1.28 --match_taps 12 12 12 \
    --benchmark $BENCH --nshot $SHOTS --seeds "$s" --episodes "$EP" --sam3 "${CKPT[@]}" \
    --logpath "logs/v7_dinov3_timm_ep${EP}_s${s}" --log_every 200
done
python scripts/summarize.py logs/v7_dinov3_timm_ep${EP}_s*
