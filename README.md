# Structural Geometry Recovery for Training-Free Cross-Domain Few-Shot Segmentation

<p align="center"><img src="assets/teaser.png" width="100%" alt="Where each family of CD-FSS methods learns, and SGR + SAM3"></p>

Training-free cross-domain few-shot segmentation on the PATNet benchmark [1]: DeepGlobe, ISIC2018, Chest X-ray and
FSS-1000, 1- and 5-shot. Every network is frozen and no parameter is trained; every quantity is estimated per episode
from the query and its 1 or 5 support images. The query mask is read only by PATNet's meters.

- **SGR** (`bayu_aemlins_fill`) ranks the query's pixels with a direction recovered from support-query
  correspondences that the query's own cut confirms, and calibrates the mask's size by an expected-IoU decision over
  40 nested candidates. Frozen DINOv3 ViT-B/16 only.
- **V7** (`bayu_s3v7_fill`, SGR + SAM3) lets a frozen SAM3, prompted with the support's box, propose query instances,
  and keeps those on which SGR's posterior averages at least 1/2. If it keeps none, SAM3 relabels only a band around
  SGR's edge.

`common/` and `data/` are **PATNet's own code, unchanged**: episodes come from PATNet's loaders and split lists, and
IoU from PATNet's `Evaluator` / `AverageMeter`.

## Repository layout

```
model/          the method: SGR and V7 only
  config.py       every setting and its provenance; the method's command-line options
  backbones.py    frozen DINOv3 (timm or Hugging Face), DINOv2, ResNet-50; hypercolumn features
  align.py        mutual-NN pairs, PCA subspace, orthogonal map, ridge map
  score.py        ranking score: seed direction + best match
  graph.py        the query graph and its low-pass filter
  size.py         40 nested candidates, query and support judges, expected-IoU size
  refine.py       guided filter to pixels, hole filling
  sgr.py          one episode of SGR, with alignment-EM and SGR's posterior
  v7.py           SAM3 proposes, SGR's posterior chooses, band fallback
test.py         PATNet-protocol testing of SGR and, with --sam3, V7 on the same episodes
scripts/        make_datapath.py, install_sam3.sh, check_dinov3.sh, run_v7.sh, run_final_dinov3.sh, summarize.py
modules/        development snapshot: the original single-file method with every development arm (see below)
common/, data/  PATNet, unchanged
```

| Step (paper) | Code |
|---|---|
| Frozen features (Section 3.1) | `backbones.features`: blocks 6/9/12 for the query graph, block 12 for matching |
| Mutual correspondences and alignment (3.2) | `align.align_support` |
| Score (3.2) | `score.seed_direction`, `score.ranking_score` |
| Query-graph smoothing (3.2) | `graph.query_graph`, `graph.smoother` |
| Calibration (3.3) | `sgr.Episode.decide`, `size.query_judge`, `size.support_judge`, `size.expected_iou_size` |
| Alignment-EM (3.4) | `sgr.Episode.alignment_em` |
| K shots (3.5) | pooled tokens, `size.decisiveness`, one ridge map per support image |
| SAM3 proposes, the posterior chooses (3.6) | `v7.v7_episode`, `v7.posterior`, `v7.band` |

## Setup

```bash
pip install -r requirements.txt            # install the CUDA build of torch first
bash scripts/install_sam3.sh               # SAM3, for V7 only
export HF_TOKEN=<read token>               # SAM3's weights are gated: request access at huggingface.co/facebook/sam3
python scripts/make_datapath.py --out ../CDFSL \
    --deepglobe /path/to/deepglobe --isic /path/to/isic --fss /path/to/fss \
    --lung_src "/path/to/chest-xray-masks-and-labels/data/Lung Segmentation"
```

`make_datapath.py` builds PATNet's `--datapath` folder (`Deepglobe/`, `ISIC/`, `FSS-1000/`, `LungSegmentation/`)
with symlinks. Each source may be the dataset folder itself or any parent of it. For the Chest X-ray set, every
mask is linked as `<image>_mask.png`, because PATNet's loader finds an image by dropping the last 9 characters of
its mask's name. On Kaggle, a secret named `HF_TOKEN` is read automatically; alternatively pass a local checkpoint
with `SAM3_CKPT=/path/to/sam3.pt`. DINOv3 is loaded through timm and needs no token.

## The full V7 run

**1. Two-minute check** (DeepGlobe, 1-shot, seed 0, 20 episodes). It must print a `[features]` line with
`matching blocks: [12, 12, 12]`, a `[sam3] loaded` line, a `[cost]` line and a table with both arms:

```bash
bash scripts/check_dinov3.sh ../CDFSL --sam3
```

**2. The full protocol**, SGR and V7 scored on the same episodes, seeds 0-4, 1- and 5-shot:

```bash
bash scripts/run_v7.sh ../CDFSL                    # seeds 0 1 2 3 4
bash scripts/run_v7.sh ../CDFSL 1 2                # some seeds
BENCH="fss lung" bash scripts/run_v7.sh ../CDFSL 1 2 3 4         # some benchmarks
BENCH="isic" SHOTS="5" bash scripts/run_v7.sh ../CDFSL 4         # one benchmark and shot
```

Each (benchmark, shot, seed) is its own run and is written as soon as it finishes, to
`logs/v7_dinov3_timm_ep600_s<seed>/`: `<key>.json` (mIoU and FB-IoU of both arms), `<key>_cost.json` (seconds per
episode for SGR and for SAM3, peak GPU memory) and `<key>_episodes.npz` (per-episode foreground I / U of both arms,
for paired comparisons, and SAM3's instance counts). A rerun skips finished runs, so an interrupted job is simply
started again, and different benchmarks or shots can run on different GPUs at the same time.

**3. Mean and SD over seeds**, per arm, benchmark and shot, and the four-domain average:

```bash
python scripts/summarize.py logs/v7_dinov3_timm_ep600_s*
```

Settings of this run, all fixed (see `model/config.py`): DINOv3 ViT-B/16 through timm at 512 px (`--scale 1.28`,
32 x 32 tokens), block 12 for support-query matching (`--match_taps 12 12 12`), blocks 6/9/12 for the query graph,
40 candidates from 0.5% to 90% of the tokens, two rounds of alignment-EM, holes up to 5% of the image filled; SAM3 in
fp32 on a 1008 x 1008 canvas per support, box prompt only (no class name), V7's vote at SAM3 confidence >= 0.3 and
mean posterior >= 1/2. Every reported SAM3 run used fp32, so keep `--sam3_amp none` (the default) for runs that are
compared with them.

**Cost.** In the paper's runs SGR took a median 0.07 / 0.11 s per 1 / 5-shot episode on an RTX 5090, and SAM3 about
2.7 s per support canvas on a Kaggle T4. SAM3 encodes one canvas per support image, so a 5-shot episode costs five
SAM3 passes; the 5-shot runs, FSS-1000's above all (every test query), take most of the
time. `BENCH` and `SHOTS` split the work across GPUs or sessions.

**SGR alone**, without SAM3 (same protocol, five seeds): `bash scripts/run_final_dinov3.sh ../CDFSL`.

## Protocol

- **Episodes:** FSS-1000 uses every test query; DeepGlobe, ISIC and Chest X-ray use 600 episodes per run
  (`--episodes`, PATNet's code default; `test.py` itself defaults to 1200, the scripts pass 600).
- **Seeds:** as in PATNet's `test.py`, `fix_randseed(seed)` once before each run's episode loop; seed 0 is PATNet's.
  Episode `i` of seed `s` uses the method seed `100003 s + i` (the PCA's random start).
- **Quick checks** (`--max_episodes > 0`) average mIoU over the classes actually sampled. A full run samples every
  class and uses PATNet's meter unchanged.
- **Backbones** (`--backbone`): `dinov3_timm` (the paper), `dinov3` (Hugging Face, gated), `dinov2`, `resnet50`.
  `python test.py --help` lists every option.

## `modules/`: the development snapshot

`modules/cdfss_method.py`, `modules/sam3_lead.py` and `modules/test_all_arms.py` are the original single-file method,
SAM3 module and testing code, with every development arm (the ablation arms `glob_fill`, `bayu_fill` and
`bayu_aem_fill`, the frozen read-outs `raw_*`, SAM3 alone `sam3_only` / `sam3_u03`, the band arm `bayu_s3ext_fill`,
the class-name arms, and the screened variants). `model/` reproduces its `bayu_aemlins_fill` and `bayu_s3v7_fill`
exactly. Run it from the repository root, for example
`python modules/test_all_arms.py --datapath ../CDFSL --variants bayu_fill bayu_aem_fill bayu_aemlins_fill`;
`modules/scripts/` holds the original run scripts.

## Reference

[1] Cross-Domain Few-Shot Semantic Segmentation (PATNet), ECCV 2022. Code: https://github.com/slei109/PATNet
