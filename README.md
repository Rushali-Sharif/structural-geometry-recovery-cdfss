# Training-Free Cross-Domain Few-Shot Segmentation (PATNet benchmark)

A training-free method for cross-domain few-shot semantic segmentation on the PATNet benchmark [1]: Deepglobe,
ISIC2018, Chest X-ray and FSS-1000, 1- and 5-shot. The backbone is frozen and no parameter is trained or loaded
from a checkpoint; every quantity is estimated per episode from the query and its 1 or 5 support images.

The repository follows PATNet's layout, and **`common/` and `data/` are PATNet's own code, unchanged**: episodes
come from PATNet's loaders and split lists, and IoU from PATNet's `Evaluator` / `AverageMeter`. The only new parts
are the method (`model/`), the test driver (`test.py`) and the helper scripts.

```
common/      PATNet: evaluation.py (Evaluator), logger.py (AverageMeter), utils.py (fix_randseed)   [unchanged]
data/        PATNet: dataset loaders, data/splits/, data/isic/class_id.csv                           [unchanged]
model/       cdfss_method.py: the training-free method (backbones, scores, size rule, variants)
test.py      PATNet-style testing: --datapath / --benchmark / --nshot, every variant scored in one pass
scripts/     make_datapath.py (build --datapath with symlinks), run_screen.sh, run_full.sh
```

## Method variants

| Variant | Description | Status |
|---|---|---|
| `glob` | Procrustes-aligned hypercolumn (DINOv2 blocks 6/9/12); class direction from mutual-NN seeds plus pixel match; query-graph smoothing; size chosen by normalised cut and cross-kNN | baseline |
| **`bayu`** | `glob` with a consensus size rule and a threshold cut; the cross-kNN judge is weighted by how reliably the support labels transfer to the query | **best confirmed** |
| `bayu_fill` | `bayu`, then background holes inside the mask (not touching the border, at most 5% of the image) are filled | candidate, pixel-level check pending |

Screens (DINOv2, 50 episodes per run, mean of the four targets, 1-shot / 5-shot): seed 13 `glob` 61.10 / 71.86,
`bayu` 65.93 / 73.05; seed 0 `bayu` 69.81 / 74.23.

## Setup

```bash
pip install -r requirements.txt            # install the CUDA build of torch first
python scripts/make_datapath.py --out ../CDFSL \
    --deepglobe /path/to/deepglobe --isic /path/to/isic --fss /path/to/fss \
    --lung_src "/path/to/chest-xray-masks-and-labels/data/Lung Segmentation"
```

`make_datapath.py` builds PATNet's `--datapath` folder (`Deepglobe/`, `ISIC/`, `FSS-1000/`, `LungSegmentation/`)
with symlinks. Each source may be the dataset folder itself or any parent of it. For the Chest X-ray set, every
mask is linked as `<image>_mask.png`, because PATNet's loader finds an image by dropping the last 9 characters of
its mask's name (the Montgomery masks have no `_mask` suffix in the source download).

## Testing (needs a GPU)

```bash
bash scripts/run_screen.sh ../CDFSL dinov2      # seed 13, 50 episodes per run: check bayu = 65.93 / 73.05
bash scripts/run_full.sh   ../CDFSL dinov2 0    # full protocol, seed 0
python test.py --datapath ../CDFSL --benchmark deepglobe --nshot 1 --variants glob bayu
```

- **Episodes:** FSS-1000 uses every one of its 2400 test queries. Deepglobe, ISIC and Chest X-ray use 1200 episodes
  per run (`--episodes`). PATNet's code defaults to 600; pass `--episodes 600` to match that.
- **Seeds:** as in PATNet's `test.py`, the seed is fixed once before each run's episode loop; seed 0 is PATNet's.
- **Screens** (`--max_episodes > 0`) average mIoU over the classes actually sampled. A full run samples every class
  and uses PATNet's meter unchanged.
- **Backbones** (`--backbone`): `dinov2` (default), `resnet50`, `dinov3_timm` (DINOv3 ViT-B/16 through timm, no
  Hugging Face token), `dinov3` (Hugging Face, gated: needs `HF_TOKEN`).
- Results are saved per benchmark / shot / seed in `--logpath`; rerunning skips finished ones.

Every method option (smoothing, graph, kNN, guided filter, hole size, ...) is also accepted by `test.py`; run
`python model/cdfss_method.py --help` to list them.

## Reference

[1] Cross-Domain Few-Shot Semantic Segmentation (PATNet), ECCV 2022. Code: https://github.com/slei109/PATNet
