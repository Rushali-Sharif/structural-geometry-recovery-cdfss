r"""
cdfss_eval.py -- FULL-PROTOCOL EVALUATION OF THE LOCKED METHOD. Training-free, frozen backbone, no target data
beyond the episode. Inputs per episode: support image(s) + support mask(s) + query image -> query mask. The query
mask is used ONLY to score the prediction.

LOCKED METHOD (primary = 'glob'; nothing below is tuned here):
  features   frozen backbone hypercolumn, three layers (DINOv2/v3 ViT-B blocks 6/9/12; ResNet-50 layer2/3/4), each
             unit-normalised, image at 2x (DINOv2 784px -> 56x56, DINOv3 800px -> 50x50, ResNet-50 800px -> 50x50)
  alignment  support -> query Procrustes rotation in the top-32 PCA subspace, fitted on mutual-NN token pairs (glob)
  score      direction from the query's mutual-NN seeds, fused with the pixel score (dir+pix)
  size       40 level sets of the score (0.5%..90% of tokens), chosen by the rank sum of normalised cut on the
             query graph and cross-image kNN agreement (vote)
  shape      the score smoothed on the query graph, v <- U diag(1 / (1 + 10 (1 - mu))) U^T v, guided-filtered to
             pixels, cut at the chosen size (xfer)
SECONDARY (same pass, reported alongside, not the headline): 'wpro' = the same with a confidence-weighted
Procrustes rotation (each mutual-NN pair weighted by the probability that its query token has the support token's
class, from the glob smoothed score; fg and bg weights balanced).
PROTOCOL  PATNet / ABCDFSS: DeepGlobe, ISIC, Chest X-ray: 1200 random episodes per run (--episodes); FSS-1000:
all 2400 test queries; 1- and 5-shot; images 400x400; per seed: fix_randseed(seed) before the run (PATNet). Metrics:
mIoU = mean over classes of (sum of intersections / sum of unions) over the run's episodes; FB-IoU = mean of the
foreground and background IoU accumulated over all episodes.
FIX VARIANTS (this copy; each is off in 'glob', which is unchanged; all share one pass and the same features):
  fix1  align   support masks pooled by AREA onto the token grid (not one corner-aligned pixel), scores upsampled
                centre-aligned (align_corners=False) -- the old convention put token i at pixel 7.25 i instead of its
                centre 7.14 i + 3.6 (up to ~3.6 px off) and gave boundary tokens hard 0/1 labels
  fix2  judge   the size candidates are level sets of the SMOOTHED score v10 (the map that is output), not of raw v
  fix3  pershot 5-shot: one Procrustes per support image (its own PCA-32 with the query, equal token counts) instead
                of one rotation and one support-dominated PCA for all five; identical to glob at 1-shot
  fix4  ncutraw normalised cut judged on the raw kNN weights (true degrees); the Sinkhorn graph (all degrees 1, so
                Ncut = ratio cut, which favours balanced sizes) is kept for smoothing only
  fix5  levels  size candidates up to 98% of the tokens (was 90%)
  fixall        all five together
SIZE FIX (this copy): 'bay' replaces the single size pick of the vote by a CONSENSUS size; glob is unchanged.
  Where the size is lost (measured with size_probe.py, seed 13, 50 episodes): cutting glob's own score at the true
  size gives 77.10 / 83.06 against 61.10 / 71.86, and the best of glob's own 40 candidates gives the same 77.10 at
  1-shot. So the score and the candidate set are fine; the loss is in the step that PICKS the candidate:
      tot = (ranks(crit_ncut) + ranks(crit_xknn)) / 2 ;  iv = argmin(tot)
  (1) ranks throw away how far ahead a candidate is; (2) when ncut and cross-kNN prefer different sizes, the rank
  SUM is lowest between their two preferences, so the pick is pulled toward the middle (size slope 0.11 on
  DeepGlobe 1-shot, 0.13 on ISIC 1-shot, 1 = unbiased); (3) ncut on the Sinkhorn graph (all degrees 1) is a ratio
  cut, which itself favours balanced sizes.
  bay: each candidate j gets weight w_j = exp(-rank_ncut_j / 2) + exp(-rank_xknn_j / 2) (either judge can vouch
  for it), and the size is the f that agrees best with all of them, f* = argmax_f sum_j w_j min(f, f_j) / max(f, f_j)
  over 200 sizes 0.5%..95%; the smoothed score v10 is then cut at its (1 - f*) quantile and the guided-filtered map
  thresholded there (no fixed pixel count). Measured, seed 13: glob 61.10 / 71.86 -> bay 63.73 / 73.05, all 8 runs
  up (ISIC 1-shot +5.52); ablation: the consensus size gives ~2.1 of the 2.6 points at 1-shot, the threshold cut ~0.5.
'bayu' = bay with the cross-kNN judge weighted by how reliably the support transfers to the query:
  w_j = exp(-rank_ncut_j / 2) + g exp(-rank_xknn_j / 2),  g = 1 - prod_i (1 - g_i),
  g_i = share of query tokens whose 10 nearest tokens in support image i vote decisively (fg share <= 0.1 or >= 0.9).
  g is the chance that at least one support transfers: at 1-shot it is that image's decisiveness, at 5-shot it is ~1
  and bayu equals bay. Why: cross-kNN is right on FSS / Lung but on ISIC 1-shot its size is off by ~2x (median
  |log2 error| 1.03) where the support does not carry to the query; ncut (query only) is better there.
  Measured (judge_probe, 50 episodes) vs bay: seed 13 +2.20 / +0.00, seed 0 +1.31 / +0.00 (ISIC 1-shot +8.14 / +5.81;
  no run below -0.48 on either seed); vs glob: seed 13 +4.83 / +1.19, seed 0 +1.95 / +0.82.
Speed: fused_scores computes only the components its scores use (same numbers, less work).
RESUMABLE: each (backbone, layers, domain, shot, seed) writes results/<...>.json and is skipped if it exists.
--summarize prints the tables (mean +- std over seeds) and a LaTeX row from whatever has finished.
"""
import argparse
import sys
import glob
import json
import math
import os
import random
import time

import numpy as np
import PIL.Image as Image
import torch
import torch.nn.functional as F
from torchvision import transforms

EPS = 1e-6


# ---------------------------------------------------------------------------
# Reproducibility (PATNet common/utils.py::fix_randseed)
# ---------------------------------------------------------------------------
def fix_randseed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


# ---------------------------------------------------------------------------
# Datasets -- literal ports of PATNet data/{deepglobe,isic,lung,fss}.py
# ---------------------------------------------------------------------------
def read_mask(path):
    mask = torch.tensor(np.array(Image.open(path).convert('L')))
    mask[mask < 128] = 0
    mask[mask >= 128] = 1
    return mask


class EpisodeBase:
    """Shared __getitem__ (PATNet resizes every image to 400x400, masks nearest)."""

    def __init__(self, transform, shot):
        self.transform = transform
        self.shot = shot

    def __getitem__(self, idx):
        query_name, support_names, class_id = self.sample_episode(idx)
        query_img, query_mask, support_imgs, support_masks = self.load_frame(query_name, support_names)
        query_img = self.transform(query_img)
        query_mask = F.interpolate(query_mask[None, None].float(), query_img.shape[-2:], mode='nearest').squeeze()
        support_imgs = torch.stack([self.transform(s) for s in support_imgs])
        support_masks = torch.stack([
            F.interpolate(m[None, None].float(), support_imgs.shape[-2:], mode='nearest').squeeze()
            for m in support_masks])
        return dict(query_img=query_img, query_mask=query_mask, support_imgs=support_imgs,
                    support_masks=support_masks, class_id=class_id, query_name=query_name)


class ClasswiseRandom(EpisodeBase):
    """DeepGlobe / ISIC / Lung: class = idx % n_class, query and support drawn at random."""

    def __init__(self, transform, shot, num):
        super().__init__(transform, shot)
        self.num = num

    def __len__(self):
        return self.num

    def sample_episode(self, idx):
        class_id = idx % len(self.categories)
        class_sample = self.categories[class_id]
        query_name = np.random.choice(self.meta[class_sample], 1, replace=False)[0]
        support_names = []
        while True:  # keep sampling support set if query == support
            support_name = np.random.choice(self.meta[class_sample], 1, replace=False)[0]
            if query_name != support_name:
                support_names.append(support_name)
            if len(support_names) == self.shot:
                break
        return query_name, support_names, class_id


class DatasetDeepglobe(ClasswiseRandom):
    benchmark = 'deepglobe'

    def __init__(self, root, transform, shot, num):
        super().__init__(transform, shot, num)
        self.base_path = root
        self.categories = ['1', '2', '3', '4', '5', '6']
        self.meta = {c: sorted(p for p in glob.glob(os.path.join(root, c, 'test', 'origin', '*'))
                               if os.path.basename(p).split('.')[1] == 'jpg') for c in self.categories}

    def load_frame(self, query_name, support_names):
        query_img = Image.open(query_name).convert('RGB')
        support_imgs = [Image.open(n).convert('RGB') for n in support_names]
        ann_path = os.path.join(self.base_path, query_name.split('/')[-4], 'test', 'groundtruth')
        qid = query_name.split('/')[-1].split('.')[0]
        sids = [n.split('/')[-1].split('.')[0] for n in support_names]
        return (query_img, read_mask(os.path.join(ann_path, qid) + '.png'), support_imgs,
                [read_mask(os.path.join(ann_path, s) + '.png') for s in sids])


class DatasetISIC(ClasswiseRandom):
    benchmark = 'isic'

    def __init__(self, root, transform, shot, num):
        super().__init__(transform, shot, num)
        self.base_path = root
        self.categories = ['1', '2', '3']
        self.meta = {c: sorted(p for p in glob.glob(os.path.join(root, 'ISIC2018_Task1-2_Training_Input', c, '*'))
                               if os.path.basename(p).split('.')[1] == 'jpg') for c in self.categories}

    def load_frame(self, query_name, support_names):
        query_img = Image.open(query_name).convert('RGB')
        support_imgs = [Image.open(n).convert('RGB') for n in support_names]
        ann_path = os.path.join(self.base_path, 'ISIC2018_Task1_Training_GroundTruth')
        qid = query_name.split('/')[-1].split('.')[0]
        sids = [n.split('/')[-1].split('.')[0] for n in support_names]
        return (query_img, read_mask(os.path.join(ann_path, qid) + '_segmentation.png'), support_imgs,
                [read_mask(os.path.join(ann_path, s) + '_segmentation.png') for s in sids])


class DatasetLung(ClasswiseRandom):
    benchmark = 'lung'

    def __init__(self, root, transform, shot, num):
        super().__init__(transform, shot, num)
        self.img_path = os.path.join(root, 'CXR_png')
        self.ann_path = os.path.join(root, 'masks')
        self.categories = ['1']
        allm = sorted(p for p in glob.glob(os.path.join(self.ann_path, '*'))
                      if os.path.basename(p).split('.')[1] == 'png')
        # PATNet maps a mask to its image by stripping the 9-char '_mask.png' suffix.
        # Masks without that suffix (e.g. Montgomery MCUCXR_*.png) would map to a
        # wrong file in PATNet's code; they are skipped here and counted.
        keep = [p for p in allm if p.endswith('_mask.png')]
        if len(keep) != len(allm):
            print(f'[lung] skipped {len(allm) - len(keep)} masks without the _mask.png suffix')
        self.meta = {'1': keep}

    def load_frame(self, query_name, support_names):
        query_mask = read_mask(query_name)
        support_masks = [read_mask(n) for n in support_names]
        query_img = Image.open(os.path.join(self.img_path, os.path.basename(query_name)[:-9] + '.png')).convert('RGB')
        support_imgs = [Image.open(os.path.join(self.img_path, os.path.basename(n)[:-9] + '.png')).convert('RGB')
                        for n in support_names]
        return query_img, query_mask, support_imgs, support_masks


# PATNet data/splits/fss/test.txt (official 240-class FSS-1000 test split), embedded so
# the script needs no external file. --fss_split overrides it with a file.
FSS_TEST_CLASSES = [
    'bus', 'hotel_slipper', 'burj_al', 'reflex_camera', "abe's_flyingfish", 'oiltank_car',
    'doormat', 'fish_eagle', 'barber_shaver', 'motorbike', 'feather_clothes',
    'wandering_albatross', 'rice_cooker', 'delta_wing', 'fish', 'nintendo_switch', 'bustard',
    'diver', 'minicooper', 'cathedrale_paris', 'big_ben', 'combination_lock', 'villa_savoye',
    'american_alligator', 'gym_ball', 'andean_condor', 'leggings', 'pyramid_cube', 'jet_aircraft',
    'meatloaf', 'reel', 'swan', 'osprey', 'crt_screen', 'microscope', 'rubber_eraser', 'arrow',
    'monkey', 'mitten', 'spiderman', 'parthenon', 'bat', 'chess_king', 'sulphur_butterfly',
    'quail_egg', 'oriole', 'iron_man', 'wooden_boat', 'anise', 'steering_wheel', 'groenendael',
    'dwarf_beans', 'pteropus', 'chalk_brush', 'bloodhound', 'moon', 'english_foxhound',
    'boxing_gloves', 'peregine_falcon', 'pyraminx', 'cicada', 'screw', 'shower_curtain',
    'tredmill', 'bulb', 'bell_pepper', 'lemur_catta', 'doughnut', 'twin_tower', 'astronaut',
    'nintendo_3ds', 'fennel_bulb', 'indri', 'captain_america_shield', 'kunai', 'broom', 'iphone',
    'earphone1', 'flying_squirrel', 'onion', 'vinyl', 'sydney_opera_house', 'oyster', 'harmonica',
    'egg', 'breast_pump', 'guitar', 'potato_chips', 'tunnel', 'cuckoo', 'rubick_cube',
    'plastic_bag', 'phonograph', 'net_surface_shoes', 'goldfinch', 'ipad', 'mite_predator',
    'coffee_mug', 'golden_plover', 'f1_racing', 'lapwing', 'nintendo_gba', 'pizza', 'rally_car',
    'drilling_platform', 'cd', 'fly', 'magpie_bird', 'leaf_fan', 'little_blue_heron', 'carriage',
    'moist_proof_pad', 'flying_snakes', 'dart_target', 'warehouse_tray', 'nintendo_wiiu',
    'chiffon_cake', 'bath_ball', 'manatee', 'cloud', 'marimba', 'eagle', 'ruler',
    'soymilk_machine', 'sled', 'seagull', 'glider_flyingfish', 'doublebus', 'transport_helicopter',
    'window_screen', 'truss_bridge', 'wasp', 'snowman', 'poached_egg', 'strawberry', 'spinach',
    'earphone2', 'downy_pitch', 'taj_mahal', 'rocking_chair', 'cablestayed_bridge', 'sealion',
    'banana_boat', 'pheasant', 'stone_lion', 'electronic_stove', 'fox', 'iguana', 'rugby_ball',
    'hang_glider', 'water_buffalo', 'lotus', 'paper_plane', 'missile', 'flamingo',
    'american_chamelon', 'kart', 'chinese_knot', 'cabbage_butterfly', 'key', 'church', 'tiltrotor',
    'helicopter', 'french_fries', 'water_heater', 'snow_leopard', 'goblet', 'fan', 'snowplow',
    'leafhopper', 'pspgo', 'black_bear', 'quail', 'condor', 'chandelier', 'hair_razor',
    'white_wolf', 'toaster', 'pidan', 'pyramid', 'chicken_leg', 'letter_opener', 'apple_icon',
    'porcupine', 'chicken', 'stingray', 'warplane', 'windmill', 'bamboo_slip', 'wig',
    'flying_geckos', 'stonechat', 'haddock', 'australian_terrier', 'hover_board', 'siamang',
    'canton_tower', 'santa_sledge', 'arch_bridge', 'curlew', 'sushi', 'beet_root', 'accordion',
    'leaf_egg', 'stealth_aircraft', 'stork', 'bucket', 'hawk', 'chess_queen', 'ocarina', 'knife',
    'whippet', 'cantilever_bridge', 'may_bug', 'wagtail', 'leather_shoes', 'wheelchair', 'shumai',
    'speedboat', 'vacuum_cup', 'chess_knight', 'pumpkin_pie', 'wooden_spoon', 'bamboo_dragonfly',
    'ganeva_chair', 'soap', 'clearwing_flyingfish', 'pencil_sharpener1', 'cricket', 'photocopier',
    'nintendo_sp', 'samarra_mosque', 'clam', 'charge_battery', 'flying_frog', 'ferrari911',
    'polo_shirt', 'echidna', 'coin', 'tower_pisa',
]


class DatasetFSS(EpisodeBase):
    benchmark = 'fss'

    def __init__(self, root, split_file, transform, shot):
        super().__init__(transform, shot)
        if split_file:
            with open(split_file) as f:
                self.categories = sorted(c.strip() for c in f.read().split('\n')[:-1])
        else:
            self.categories = sorted(FSS_TEST_CLASSES)
        self.meta = []
        for cat in self.categories:
            for p in sorted(glob.glob(os.path.join(root, cat, '*'))):
                if os.path.basename(p).split('.')[1] == 'jpg':
                    self.meta.append(p)

    def __len__(self):
        return len(self.meta)  # 2400 for the official 240-class test split

    def sample_episode(self, idx):
        query_name = self.meta[idx]
        class_id = self.categories.index(query_name.split('/')[-2]) + 760
        support_names = []
        while True:
            s = np.random.choice(range(1, 11), 1, replace=False)[0]
            s = os.path.join(os.path.dirname(query_name), str(s)) + '.jpg'
            if query_name != s:
                support_names.append(s)
            if len(support_names) == self.shot:
                break
        return query_name, support_names, class_id

    def load_frame(self, query_name, support_names):
        query_img = Image.open(query_name).convert('RGB')
        support_imgs = [Image.open(n).convert('RGB') for n in support_names]
        to_png = lambda n: os.path.join(os.path.dirname(n), n.split('/')[-1].split('.')[0]) + '.png'
        return query_img, read_mask(to_png(query_name)), support_imgs, [read_mask(to_png(n)) for n in support_names]



class PascalEpisodes:
    """Held-out-class Pascal episodes for selection, PATNet val-fold lists (classes 16-20 by default)."""

    def __init__(self, root, splits_dir, classes, transform, shot, num, size):
        self.img = os.path.join(root, 'JPEGImages')
        self.ann = os.path.join(root, 'SegmentationClassAug')
        self.transform, self.shot, self.num, self.size = transform, shot, num, size
        items = []
        for fold in range(4):
            with open(os.path.join(splits_dir, 'val', f'fold{fold}.txt')) as f:
                for line in f.read().split('\n'):
                    if line.strip():
                        n, c = line.strip().split('__')
                        items.append((n, int(c)))
        self.meta = {c: sorted({n for n, k in items if k == c}) for c in classes}
        self.categories = [c for c in classes if len(self.meta[c]) > shot]

    def __len__(self):
        return self.num

    def _mask(self, name, cls):
        m = torch.tensor(np.array(Image.open(os.path.join(self.ann, name + '.png'))))
        m = F.interpolate(m[None, None].float(), (self.size, self.size), mode='nearest')[0, 0]
        return (m == cls).float(), (m != 255).float()

    def __getitem__(self, idx):
        c = self.categories[idx % len(self.categories)]
        names = list(np.random.choice(self.meta[c], self.shot + 1, replace=False))
        q, ss = names[0], names[1:]
        load = lambda n: self.transform(Image.open(os.path.join(self.img, n + '.jpg')).convert('RGB'))
        qm, qv = self._mask(q, c)
        sm = [self._mask(n, c) for n in ss]
        return dict(query_img=load(q), query_mask=qm, query_valid=qv,
                    support_imgs=torch.stack([load(n) for n in ss]),
                    support_masks=torch.stack([m * v for m, v in sm]),
                    class_id=c, query_name=q)


MARKERS = {'deepglobe': os.path.join('1', 'test', 'origin'), 'isic': 'ISIC2018_Task1-2_Training_Input',
           'lung': 'masks', 'fss': 'bus'}


def resolve_root(name, root, max_depth=4):
    """Accept the Kaggle dataset folder or any parent of the PATNet-layout root."""
    marker = MARKERS[name]
    base = root.rstrip('/')
    for cur, dirs, _ in os.walk(base):
        if os.path.exists(os.path.join(cur, marker)):
            if cur != base:
                print(f'[{name}] using {cur}')
            return cur
        if cur[len(base):].count(os.sep) >= max_depth:
            dirs[:] = []
    listing = sorted(os.listdir(base))[:20] if os.path.isdir(base) else 'MISSING'
    raise FileNotFoundError(f'[{name}] no "{marker}" found under {root} (depth {max_depth}); top level: {listing}')


def build_dataset(name, cfg, transform, shot):
    if name == 'pascal':
        ds = PascalEpisodes(cfg.pascal_root, cfg.splits_dir, cfg.pascal_classes, transform, shot, cfg.episodes,
                            cfg.img_size)
        if not ds.categories:
            raise ValueError(f'[pascal] no selection class has more than {shot} val images')
        return ds
    if name == 'deepglobe':
        return DatasetDeepglobe(resolve_root(name, cfg.deepglobe_root), transform, shot, cfg.episodes)
    if name == 'isic':
        return DatasetISIC(resolve_root(name, cfg.isic_root), transform, shot, cfg.episodes)
    if name == 'lung':
        return DatasetLung(resolve_root(name, cfg.lung_root), transform, shot, cfg.episodes)
    if name == 'fss':
        ds = DatasetFSS(resolve_root(name, cfg.fss_root), cfg.fss_split, transform, shot)
        if len(ds) != 2400:
            print(f'[fss] WARNING: {len(ds)} query images, the official test split has 2400')
        if len(ds) == 0:
            raise FileNotFoundError('[fss] no images found: check --fss_root')
        return ds
    raise ValueError(name)


def episode_indices(dom, n_total, max_episodes):
    """DeepGlobe/ISIC/Lung/Pascal draw a random episode per index, so the first n is an unbiased subset. FSS is
    ordered by class, so a cap on FSS is spread evenly over the whole 240-class list."""
    if max_episodes <= 0 or max_episodes >= n_total:
        return list(range(n_total))
    if dom == 'fss':
        return sorted(set(np.linspace(0, n_total - 1, max_episodes).round().astype(int).tolist()))
    return list(range(max_episodes))


# ---------------------------------------------------------------------------
# Frozen backbones -> ordered dict role -> (name, feature map [B,C,h,w])
# ---------------------------------------------------------------------------
class FrozenResNet(torch.nn.Module):
    """ResNet-50 stage outputs at 400px: layer2 50x50, layer3 25x25, layer4 13x13."""

    def __init__(self, kind):
        super().__init__()
        import torchvision
        if kind == 'resnet50':
            net = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
        elif kind == 'resnet50_v2':
            net = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
        elif kind == 'resnet50_random':
            torch.manual_seed(0)
            net = torchvision.models.resnet50(weights=None)
        elif kind == 'dino_resnet50':
            net = torch.hub.load('facebookresearch/dino:main', 'dino_resnet50')
        else:
            raise ValueError(kind)
        self.net = net.eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.names = {'early': 'layer2', 'mid': 'layer3', 'late': 'layer4'}

    @torch.no_grad()
    def forward(self, x):
        n = self.net
        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        if not getattr(self, 'all_layers', False):
            l2 = n.layer2(n.layer1(x))
            l3 = n.layer3(l2)
            l4 = n.layer4(l3)
            return {'early': l2, 'mid': l3, 'late': l4}
        allf = []
        for stage in (n.layer1, n.layer2, n.layer3, n.layer4):
            for blk in stage:
                x = blk(x)
                allf.append(x)
            if stage is n.layer2:
                l2 = x
            elif stage is n.layer3:
                l3 = x
        return {'early': l2, 'mid': l3, 'late': x, 'all': allf}


class FrozenViT(torch.nn.Module):
    """HuggingFace DINOv2 / DINOv3 ViT. Patch tokens of blocks L/2, 3L/4, L (ViT-B: 6, 9, 12). The 400px image is
    resized to the largest multiple of the patch size (DINOv2/14 -> 392px, 28x28; DINOv3/16 -> 400px, 25x25);
    masks stay at 400px and are pooled to whatever grid the backbone gives."""

    def __init__(self, path):
        super().__init__()
        from transformers import AutoModel
        self.net = AutoModel.from_pretrained(path).eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        cfg = self.net.config
        self.patch = getattr(cfg, 'patch_size', 14)
        L = cfg.num_hidden_layers
        self.blocks = {'early': L // 2, 'mid': (3 * L) // 4, 'late': L}
        self.names = {r: f'blk{b}' for r, b in self.blocks.items()}

    @torch.no_grad()
    def forward(self, x):
        s = (x.shape[-1] // self.patch) * self.patch
        if s != x.shape[-1]:
            x = F.interpolate(x, (s, s), mode='bilinear', align_corners=False)
        h = w = s // self.patch
        hs = self.net(pixel_values=x, output_hidden_states=True).hidden_states
        off = len(hs) - self.net.config.num_hidden_layers - 1   # hs[0] = embeddings, hs[b] = output of block b
        out = {}
        for r, b in self.blocks.items():
            t = hs[off + b][:, -h * w:, :]                          # drop CLS (+ registers): patches are last
            out[r] = t.transpose(1, 2).reshape(x.shape[0], -1, h, w)
        for b in (MATCH_TAPS or ()):
            out[f'x{b}'] = hs[off + b][:, -h * w:, :].transpose(1, 2).reshape(x.shape[0], -1, h, w)
        if getattr(self, 'all_layers', False):
            L = self.net.config.num_hidden_layers
            out['all'] = [hs[off + b][:, -h * w:, :].transpose(1, 2).reshape(x.shape[0], -1, h, w)
                          for b in range(1, L + 1)]
        return out


MATCH_TAPS = None  # round 20 (--match_taps): blocks for support -> query MATCHING; the query graph keeps the default taps
TAPS = None        # set by the driver (--taps): three block numbers for the timm backbone, default L/2, 3L/4, L
TAP_NORM = False   # set by the driver (--tap_norm): apply the backbone's final LayerNorm to every tapped block


class FrozenTimmViT(torch.nn.Module):
    """DINOv3 (or any timm ViT) loaded through timm: no Hugging Face token needed (timm/ repos are not gated).
    Same contract as FrozenViT: patch tokens of blocks L/2, 3L/4, L (ViT-B: 6, 9, 12), taken as the raw block
    outputs (pre final norm, like HF hidden_states), CLS / register tokens dropped (patches are last)."""

    def __init__(self, name):
        super().__init__()
        import timm
        try:
            self.net = timm.create_model(name, pretrained=True, dynamic_img_size=True).eval()
        except TypeError:
            self.net = timm.create_model(name, pretrained=True).eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        pe = self.net.patch_embed.patch_size
        self.patch = int(pe[0] if isinstance(pe, (tuple, list)) else pe)
        L = len(self.net.blocks)
        self.blocks = {'early': L // 2, 'mid': (3 * L) // 4, 'late': L}
        if TAPS:                                                  # round 19: --taps a b c (1-based block numbers)
            self.blocks = dict(zip(('early', 'mid', 'late'), TAPS))
        self.names = {r: f'blk{b}' for r, b in self.blocks.items()}
        self.tap_norm = TAP_NORM                                  # round 18: final LayerNorm on each tapped block
        self._cache = {}
        for i, blk in enumerate(self.net.blocks):
            blk.register_forward_hook(lambda m, inp, out, i=i: self._cache.__setitem__(i + 1, out[0] if isinstance(out, tuple) else out))
        print(f'[timm] {name}: patch {self.patch}, {L} blocks, taps {self.blocks}, final norm on taps: {self.tap_norm}')

    @torch.no_grad()
    def forward(self, x):
        s = (x.shape[-1] // self.patch) * self.patch
        if s != x.shape[-1]:
            x = F.interpolate(x, (s, s), mode='bilinear', align_corners=False)
        h = w = s // self.patch
        self._cache.clear()
        self.net.forward_features(x)
        nrm = self.net.norm if (self.tap_norm and hasattr(self.net, 'norm')) else (lambda t: t)
        tok = lambda b: nrm(self._cache[b])[:, -h * w:, :].transpose(1, 2).reshape(x.shape[0], -1, h, w)
        out = {r: tok(b) for r, b in self.blocks.items()}
        if getattr(self, 'all_layers', False):
            out['all'] = [tok(b) for b in range(1, len(self.net.blocks) + 1)]
        for b in (MATCH_TAPS or ()):
            out[f'x{b}'] = tok(b)
        return out


def build_backbone(kind, cfg):
    if kind in ('resnet50', 'resnet50_v2', 'resnet50_random', 'dino_resnet50'):
        return FrozenResNet(kind)
    if kind == 'dinov2':
        return FrozenViT(cfg.dinov2_path)
    if kind == 'dinov3':
        return FrozenViT(cfg.dinov3_path)
    if kind == 'dinov3_timm':
        return FrozenTimmViT(cfg.timm_name)
    raise ValueError(kind)


def unit_maps(feats, layers, names):
    """role feature maps -> {layer_name: unit-token map [B,C,h,w]}; 'concat' = early/mid/late, each unit-normalised,
    resized to the mid grid (bilinear), concatenated, renormalised (a hypercolumn)."""
    out = {}
    for r in ('early', 'mid', 'late'):
        if r in layers:
            out[names[r]] = F.normalize(feats[r].float(), dim=1)
    if 'concat' in layers:
        size = feats['mid'].shape[-2:]
        src = feats['all'] if 'all' in feats else [feats[r] for r in ('early', 'mid', 'late')]
        parts = [F.normalize(F.interpolate(f.float(), size, mode='bilinear', align_corners=True), dim=1)
                 for f in src]
        out['concat'] = F.normalize(torch.cat(parts, 1), dim=1)
    return out


# ---------------------------------------------------------------------------
# Basic helpers
# ---------------------------------------------------------------------------
def down_mask(m, size):
    """Soft mask on the feature grid (bilinear, align_corners=True: the PFENet/HSNet Weighted_GAP convention)."""
    return F.interpolate(m[:, None].float(), size, mode='bilinear', align_corners=True)[:, 0]


def tok(z):
    """[B,C,h,w] -> [B*h*w, C]"""
    return z.permute(0, 2, 3, 1).reshape(-1, z.shape[1])


def upsample(score, size):
    return F.interpolate(score[None, None], size, mode='bilinear', align_corners=True)[0, 0]


def down_mask_area(m, size):
    """fix1: soft mask on the feature grid = the share of each token's pixel area that is foreground."""
    return F.adaptive_avg_pool2d(m[:, None].float(), size)[:, 0]


def upsample_c(score, size):
    """fix1: centre-aligned bilinear upsampling (token i's value at its own centre, as the image was resized)."""
    return F.interpolate(score[None, None], size, mode='bilinear', align_corners=False)[0, 0]


def protos_flat(Z, y):
    """Z [n,C] tokens, y [n] soft fg label -> unit fg/bg prototypes (mask-weighted means, each normalised)."""
    g = Z.mean(0)
    fg = (Z * y[:, None]).sum(0) / y.sum().clamp(min=EPS)
    bg = (Z * (1 - y)[:, None]).sum(0) / (1 - y).sum().clamp(min=EPS)
    if y.sum() < EPS:
        fg = g
    if (1 - y).sum() < EPS:
        bg = g
    return F.normalize(fg, dim=0), F.normalize(bg, dim=0)


def best_cut(score_full, gt, valid, n=101):
    """(O) threshold maximising this episode's fg IoU on the query mask: best of n evenly spaced cuts between the
    score's min and max (valid pixels only)."""
    v = valid.reshape(-1)
    s = score_full.reshape(-1)[v]
    g = gt.reshape(-1)[v]
    lo, hi = s.min().item(), s.max().item()
    ts = torch.linspace(lo, hi, n, device=s.device)
    p = s[None] > ts[:, None]
    inter = (p & g[None]).sum(1).float()
    union = (p | g[None]).sum(1).float().clamp(min=1)
    return ts[(inter / union).argmax()].item()


def set_mean_cos(a, b, same=False):
    """mean pairwise cosine between unit sets a [Na,C], b [Nb,C] (exact; self-pairs excluded if same)."""
    if a.shape[0] == 0 or b.shape[0] == 0:
        return float('nan')
    sa, sb = a.sum(0), b.sum(0)
    if same:
        n = a.shape[0]
        if n < 2:
            return float('nan')
        return ((sa @ sa - n) / (n * (n - 1))).item()
    return ((sa @ sb) / (a.shape[0] * b.shape[0])).item()


def token_auc(score, lab):
    pos, neg = int(lab.sum()), int((~lab).sum())
    if pos == 0 or neg == 0:
        return float('nan')
    r = torch.empty_like(score)
    r[torch.argsort(score)] = torch.arange(1, score.numel() + 1, device=score.device, dtype=score.dtype)
    return ((r[lab].sum() - pos * (pos + 1) / 2) / (pos * neg)).item()


def cosv(a, b):
    return F.cosine_similarity(a, b, dim=0).item()


def spherical_kmeans(x, k, iters=15, seed=0):
    """x [N,C] unit rows -> [k',C] unit centroids (random init, fixed seed)."""
    n = x.shape[0]
    k = max(1, min(k, n))
    g = torch.Generator(device='cpu').manual_seed(seed)
    c = x[torch.randperm(n, generator=g)[:k].to(x.device)].clone()
    for _ in range(iters):
        a = (x @ c.t()).argmax(1)
        new = torch.zeros_like(c).index_add_(0, a, x)
        empty = torch.bincount(a, minlength=k) == 0
        new[empty] = c[empty]
        c = F.normalize(new, dim=1)
    return c


def subsample(n, cap, seed, device):
    if n <= cap:
        return torch.arange(n, device=device)
    g = torch.Generator(device='cpu').manual_seed(seed)
    return torch.randperm(n, generator=g)[:cap].sort().values.to(device)


def per_image(X, blocks, fn):
    """apply fn to each image's block of rows; blocks = list of (start, end)."""
    return torch.cat([fn(X[a:b]) for a, b in blocks])


def pca_basis(X, r, seed=0):
    """top-r principal directions of the pooled (centred) rows X -> mean [C], V [C,r]."""
    m = X.mean(0)
    r = min(r, X.shape[0] - 1, X.shape[1])
    torch.manual_seed(seed)
    _, _, V = torch.pca_lowrank(X - m, q=r, center=False, niter=4)
    return m, V[:, :r]


def mutual_nn_pairs(A, B):
    """cross-set mutual nearest neighbours of unit rows A [na,C], B [nb,C] -> (ia, ib)."""
    sim = A @ B.t()
    ab = sim.argmax(1)
    ba = sim.argmax(0)
    ia = torch.nonzero(ba[ab] == torch.arange(A.shape[0], device=A.device)).reshape(-1)
    return ia, ab[ia]




# ---- copied from prh_formulations.py ----
def sinkhorn_plan(C, eps, iters):
    """entropic OT plan between uniform marginals for cost C [n,m]."""
    n, m = C.shape
    logK = -C / eps
    u = torch.zeros(n, device=C.device)
    v = torch.zeros(m, device=C.device)
    la, lb = -math.log(n), -math.log(m)
    for _ in range(iters):
        u = la - torch.logsumexp(logK + v[None], 1)
        v = lb - torch.logsumexp(logK + u[:, None], 0)
    return torch.exp(logK + u[:, None] + v[None])


def procrustes(X, Y):
    """orthogonal R minimising |X R - Y| (rows paired)."""
    U, _, Vt = torch.linalg.svd((X.t() @ Y).double())
    return (U @ Vt).to(X.dtype)


RIDGE_LAM = 0.1    # bayu_aemlin: ridge strength as a fraction of the mean per-dimension energy of X (fixed a priori;
                   # offline the result is flat from 0.01 to 0.3)


def ridge_map(X, Y, lam_frac=RIDGE_LAM):
    """linear A minimising |X A - Y|^2 + lam |A - I|^2: a general linear map (rotation, scaling, shear) pulled
    toward the identity, lam = lam_frac * trace(X'X) / r."""
    Xd, Yd = X.double(), Y.double()
    r = Xd.shape[1]
    lam = lam_frac * float((Xd * Xd).sum()) / r
    I = torch.eye(r, dtype=Xd.dtype, device=Xd.device)
    return torch.linalg.solve(Xd.t() @ Xd + lam * I, Xd.t() @ Yd + lam * I).to(X.dtype)


def sp_proc(Zs, Zq, bl, cfg, seed, wp):
    m, V = pca_basis(torch.cat([Zs, Zq]), cfg.proc_r, seed)
    xs, xq = (Zs - m) @ V, (Zq - m) @ V
    ia, ib = mutual_nn_pairs(Zs, Zq)
    R = procrustes(xs[ia], xq[ib]) if ia.numel() >= 3 else torch.eye(V.shape[1], device=Zs.device)
    if wp:
        si = subsample(xs.shape[0], cfg.ot_cap, seed, Zs.device)
        qi = subsample(xq.shape[0], cfg.ot_cap, seed + 1, Zs.device)
        a, b = xs[si], xq[qi]
        for _ in range(cfg.wp_iters):
            C = 1 - F.normalize(a @ R, dim=1) @ F.normalize(b, dim=1).t()
            G = sinkhorn_plan(C, cfg.ot_eps, cfg.ot_iters)
            R = procrustes(a, (G / G.sum(1, keepdim=True).clamp(min=EPS)) @ b)
    Zs2 = F.normalize(Zs + (xs @ R - xs) @ V.t(), dim=1)    # rotate the support inside the top-r subspace
    return Zs2, Zq


def dir_from_seeds(Zq, fg_mask, bg_mask, pf_s, pb_s):
    """unit(mean of selected fg query tokens) - unit(mean of selected bg query tokens); a class with no selected
    token falls back to its support prototype."""
    pf = F.normalize(Zq[fg_mask].mean(0), dim=0) if fg_mask.any() else pf_s
    pb = F.normalize(Zq[bg_mask].mean(0), dim=0) if bg_mask.any() else pb_s
    return pf - pb


class Meter:
    def __init__(self):
        self.inter, self.union = {}, {}

    def update(self, pred, gt, valid, class_id):
        pred, gt, v = pred.bool(), gt.bool(), valid.bool()
        i = torch.stack([(~pred & ~gt & v).sum(), (pred & gt & v).sum()]).double().cpu()
        u = torch.stack([((~pred | ~gt) & v).sum(), ((pred | gt) & v).sum()]).double().cpu()
        self.inter[class_id] = self.inter.get(class_id, 0) + i
        self.union[class_id] = self.union.get(class_id, 0) + u

    def compute(self):
        ids = sorted(self.inter)
        I = torch.stack([self.inter[c] for c in ids], 1)
        U = torch.stack([self.union[c] for c in ids], 1)
        return (I[1] / U[1].clamp(min=1)).mean().item() * 100, (I.sum(1) / U.sum(1).clamp(min=1)).mean().item() * 100


def mean_std(v):
    v = np.array([x for x in v if x == x], dtype=float)
    if v.size == 0:
        return [float('nan'), float('nan')]
    return [float(v.mean()), float(v.std())]


# ---- copied from prh_axis_refit.py ----
def otsu(x, bins=128):
    x = x.reshape(-1).float()
    lo, hi = x.min(), x.max()
    if (hi - lo) < EPS:
        return lo
    h = torch.histc(x, bins=bins, min=lo.item(), max=hi.item())
    p = h / h.sum()
    centers = lo + (torch.arange(bins, device=x.device, dtype=x.dtype) + 0.5) * (hi - lo) / bins
    w0 = torch.cumsum(p, 0)
    m0 = torch.cumsum(p * centers, 0)
    between = (m0[-1] * w0 - m0) ** 2 / (w0 * (1 - w0)).clamp(min=EPS)
    return centers[torch.argmax(between[:-1])]


def sinkhorn_sym(W, iters=100):
    d = torch.ones(W.shape[0], device=W.device, dtype=W.dtype)
    for _ in range(iters):
        d = (d / (W @ d).clamp(min=EPS)).sqrt()
    return d[:, None] * W * d[None]


def center_kernel(K):
    """Double centering K~ = K - row mean - col mean + grand mean over the episode's pooled tokens:
    cancels Huh et al.'s (2405.07987 App.F) per-anchor offset c(x)+c(x') for an inductive kernel."""
    row = K.mean(1, keepdim=True)
    col = K.mean(0, keepdim=True)
    grand = K.mean()
    return K - row - col + grand


def knn_adj(X, k):
    s = X @ X.t()
    s2 = s.clone()
    s2.fill_diagonal_(-2)
    idx = s2.topk(min(k, s.shape[0] - 1), dim=1).indices
    A = torch.zeros_like(s, dtype=torch.bool).scatter_(1, idx, True)
    return A | A.t(), s


def build_graph(X, gname, k, tau):
    """Same arithmetic as prh_hypotheses.py's build_graph for 'cos' / 'pmi' / 'pmi_c'. Also returns the
    raw (pre-normalisation) edge weights W and the kNN adjacency A, for the edge-survival diagnostics."""
    A, sim = knn_adj(X, k)
    if gname == 'cos':
        W = torch.where(A, sim.clamp(min=0), torch.zeros_like(sim))
        d = W.sum(1).clamp(min=EPS).rsqrt()
        return d[:, None] * W * d[None], W, A
    if gname == 'pmi_c':
        Kc = center_kernel(torch.exp((sim - 1) / tau))
        W = torch.where(A, Kc.clamp(min=0), torch.zeros_like(Kc))
    elif gname == 'pmi':
        W = torch.where(A, torch.exp((sim - 1) / tau), torch.zeros_like(sim))
    else:
        raise ValueError(gname)
    return sinkhorn_sym(W), W, A


LEVELS = list(np.geomspace(0.005, 0.9, 40))


def level_sets(s, fracs):
    v = s.reshape(-1).float()
    thr = torch.quantile(v, torch.tensor([1 - f for f in fracs], device=v.device, dtype=v.dtype))
    return thr, (v[None] > thr[:, None]).float()


def crit_ncut(B, W):
    d = W.sum(1)
    cut = ((B @ W) * (1 - B)).sum(1)
    return -(cut / (B @ d).clamp(min=EPS) + cut / ((1 - B) @ d).clamp(min=EPS))


def crit_xknn(B, a_q, Ns, yh):
    nf, nb = B.sum(1).clamp(min=1), (1 - B).sum(1).clamp(min=1)
    q_side = 0.5 * ((B @ a_q) / nf + ((1 - B) @ (1 - a_q)) / nb)
    frac = B[:, Ns].mean(-1)
    fg, bg = yh.bool(), ~yh.bool()
    s_fg = frac[:, fg].mean(1) if fg.any() else torch.full_like(nf, 0.5)
    s_bg = (1 - frac[:, bg]).mean(1) if bg.any() else torch.full_like(nf, 0.5)
    return 0.5 * q_side + 0.25 * (s_fg + s_bg)


PPR_ALPHA = 0.15    # bayu_lcut: restart probability of personalised PageRank (the standard value, fixed a priori)


def ppr_order(v10, W, alpha=PPR_ALPHA):
    """seeded local ordering of the query tokens: personalised PageRank on the symmetrised raw kNN graph W (true
    degrees), seeded by the positive part of the z-scored smoothed score, tokens ordered by p / degree (the sweep
    order of Andersen, Chung & Lang 2006). Returns the order (best first) and the degrees."""
    Ws = 0.5 * (W + W.t()).double()
    d = Ws.sum(1).clamp(min=EPS)
    s = ((v10 - v10.mean()) / v10.std().clamp(min=EPS)).clamp(min=0).double()
    s = s / s.sum().clamp(min=EPS) if float(s.sum()) > 0 else torch.full_like(s, 1.0 / s.numel())
    P = Ws / d[:, None]                                   # random walk, row-stochastic
    n = Ws.shape[0]
    # p = alpha s^T (I - (1 - alpha) P)^-1  (row vector)
    p = alpha * torch.linalg.solve((torch.eye(n, dtype=Ws.dtype, device=Ws.device) - (1 - alpha) * P).t(), s)
    return torch.argsort(p / d, descending=True), Ws, d


def crit_lcut(v10, W, fracs, alpha=PPR_ALPHA):
    """bayu_lcut judge: for each candidate size f, the CONDUCTANCE of the PPR sweep set of that size,
    cut(S) / min(vol S, vol S-bar) on the raw graph; higher criterion = lower conductance = cleaner local cut."""
    order, Ws, d = ppr_order(v10, W, alpha)
    n = order.numel()
    B = torch.zeros(len(fracs), n, dtype=Ws.dtype, device=Ws.device)
    for i, f in enumerate(fracs):
        B[i, order[:max(1, min(n - 1, int(round(f * n))))]] = 1.0
    cut = ((B @ Ws) * (1 - B)).sum(1)
    vol = B @ d
    return -(cut / torch.minimum(vol, d.sum() - vol).clamp(min=EPS)).float()


def _sym_deg(W):
    Ws = 0.5 * (W + W.t()).float()
    return Ws, Ws.sum(1).clamp(min=EPS)


def crit_cond(B, W):
    """conductance of each candidate on the raw graph (true degrees): -cut / min(vol S, vol S-bar)."""
    Ws, d = _sym_deg(W)
    cut = ((B @ Ws) * (1 - B)).sum(1)
    vol = B @ d
    return -(cut / torch.minimum(vol, d.sum() - vol).clamp(min=EPS))


def crit_modularity(B, W):
    """Newman modularity of the two-way split {S, S-bar} on the raw graph."""
    Ws, d = _sym_deg(W)
    m2 = d.sum()
    q = 0.0
    for M in (B, 1 - B):
        q = q + ((M @ Ws) * M).sum(1) / m2 - ((M @ d) / m2) ** 2
    return q


def crit_assoc(B, W):
    """one-sided normalised association of the candidate alone: assoc(S, S) / vol(S) (how self-contained S is,
    whatever the rest of the image does)."""
    Ws, d = _sym_deg(W)
    return ((B @ Ws) * B).sum(1) / (B @ d).clamp(min=EPS)


def crit_xknn_parts(B, a_q, Ns, yh):
    """the two halves of crit_xknn: query side (balanced agreement with the kNN votes) and support side."""
    nf, nb = B.sum(1).clamp(min=1), (1 - B).sum(1).clamp(min=1)
    q_side = 0.5 * ((B @ a_q) / nf + ((1 - B) @ (1 - a_q)) / nb)
    frac = B[:, Ns].mean(-1)
    fg, bg = yh.bool(), ~yh.bool()
    s_fg = frac[:, fg].mean(1) if fg.any() else torch.full_like(nf, 0.5)
    s_bg = (1 - frac[:, bg]).mean(1) if bg.any() else torch.full_like(nf, 0.5)
    return q_side, 0.5 * (s_fg + s_bg)


def prior_correct(a_q, yh):
    """bayu_kprior: the support-kNN foreground vote corrected for the support's class proportions (Bayes): the vote
    rate a is compared with the support's foreground share pi, a' = (a / pi) / (a / pi + (1 - a) / (1 - pi)), so a
    token counts as foreground (a' > 0.5) when its neighbourhood is more foreground than the support as a whole."""
    pi = float(yh.float().mean().clamp(0.01, 0.99))
    r1, r0 = a_q / pi, (1 - a_q) / (1 - pi)
    return r1 / (r1 + r0).clamp(min=EPS)


def ranks(x):
    r = torch.empty_like(x)
    r[torch.argsort(-x)] = torch.arange(x.numel(), device=x.device, dtype=x.dtype)
    return r


def prior_cut(s, pi):
    pi = min(max(pi, 0.005), 0.995)
    return float(torch.quantile(s.reshape(-1).float(), 1 - pi))


def cross_knn(Zq, Zs, ys, k):
    sim = Zq @ Zs.t()
    yh = (ys >= 0.5).float()
    a_q = yh[sim.topk(min(k, Zs.shape[0]), dim=1).indices].mean(1)
    Ns = sim.t().topk(min(k, Zq.shape[0]), dim=1).indices
    return a_q, Ns, yh


# ================================================================================================
# Calibration (cut) rules. Every rule sees ONLY the query's own token scores v = Zq @ d (plus, for
# shift / prior / vote, the support tokens and support mask). Never the query mask.
# ================================================================================================
def rule_iso(v, iters=30):
    """1-D two-means (isodata): t <- midpoint of the means of the two sides, started at 0."""
    t = 0.0
    for _ in range(iters):
        hi, lo = v[v > t], v[v <= t]
        if hi.numel() == 0 or lo.numel() == 0:
            break
        t_new = 0.5 * (hi.mean().item() + lo.mean().item())
        if abs(t_new - t) < 1e-6:
            break
        t = t_new
    return t


def rule_gmm(v, iters=40):
    """1-D two-component Gaussian mixture (EM, initialised at the Otsu split); cut where the upper
    component's posterior crosses 0.5 between the two means (Otsu if no crossing)."""
    v = v.double()
    t0 = float(otsu(v))
    hi, lo = v[v > t0], v[v <= t0]
    if hi.numel() < 2 or lo.numel() < 2:
        return t0
    mu = torch.stack([lo.mean(), hi.mean()])
    var = torch.stack([lo.var(), hi.var()]).clamp(min=1e-8)
    pi = torch.tensor([lo.numel(), hi.numel()], dtype=v.dtype, device=v.device) / v.numel()
    floor = 1e-4 * float(v.var()) + 1e-10
    for _ in range(iters):
        lp = -0.5 * (v[:, None] - mu[None]) ** 2 / var[None] - 0.5 * torch.log(2 * math.pi * var[None]) + \
            torch.log(pi[None].clamp(min=1e-12))
        r = torch.softmax(lp, 1)
        nk = r.sum(0).clamp(min=1e-8)
        mu = (r * v[:, None]).sum(0) / nk
        var = ((r * (v[:, None] - mu[None]) ** 2).sum(0) / nk).clamp(min=floor)
        pi = nk / nk.sum()
    if mu[0] > mu[1]:
        mu, var, pi = mu.flip(0), var.flip(0), pi.flip(0)
    xs = torch.linspace(mu[0].item(), mu[1].item(), 513, device=v.device, dtype=v.dtype)
    lp = -0.5 * (xs[:, None] - mu[None]) ** 2 / var[None] - 0.5 * torch.log(var[None]) + torch.log(pi[None])
    post = torch.softmax(lp, 1)[:, 1]
    cross = torch.nonzero(post >= 0.5).reshape(-1)
    return float(xs[cross[0]]) if cross.numel() else t0


def rule_refit(Zq, d, passes):
    """PRIMARY (declared before any result): rebuild the query's own class means from the current
    prediction (every query token, hard split at cut 0), d <- unit(mu_fg) - unit(mu_bg), cut 0 again;
    `passes` times. With the query's true class means, cut 0 is exactly their midpoint (H3), so this
    moves the readout toward the query's own calibration without its mask."""
    s = Zq @ d
    for _ in range(passes):
        fg = s > 0
        if fg.sum() < 1 or (~fg).sum() < 1:
            break
        d = F.normalize(Zq[fg].mean(0), dim=0) - F.normalize(Zq[~fg].mean(0), dim=0)
        s = Zq @ d
    return s


def knn_votes(Zq, Zs, ys, k, tau):
    """hard and kernel-weighted fg fraction of each query token's k nearest support tokens."""
    sim = Zq @ Zs.t()
    top = sim.topk(min(k, Zs.shape[0]), dim=1)
    yh = (ys >= 0.5).float()[top.indices]
    w = torch.exp((top.values - 1) / tau)
    return yh.mean(1), (w * yh).sum(1) / w.sum(1).clamp(min=EPS)


def mutual_knn_labels(Zq, Zs, ys, k):
    """query tokens with mutual k-NN partners in the support: (has, pos, neg) = any partner, majority fg,
    majority bg."""
    sim = Zq @ Zs.t()
    Aq = torch.zeros_like(sim, dtype=torch.bool).scatter_(1, sim.topk(min(k, sim.shape[1]), 1).indices, True)
    As = torch.zeros_like(sim, dtype=torch.bool).scatter_(0, sim.topk(min(k, sim.shape[0]), 0).indices, True)
    Mu = (Aq & As).float()
    lab = (ys >= 0.5).float()
    mf, mb = Mu @ lab, Mu @ (1 - lab)
    return (mf + mb) > 0, mf > mb, mb > mf


def balanced_agreement(B, pos, neg):
    """per level set: 0.5 * (share of pos tokens inside + share of neg tokens outside)."""
    p, n = pos.float(), neg.float()
    a = (B @ p) / p.sum().clamp(min=1) if pos.any() else torch.full((B.shape[0],), 0.5, device=B.device)
    b = ((1 - B) @ n) / n.sum().clamp(min=1) if neg.any() else torch.full((B.shape[0],), 0.5, device=B.device)
    return 0.5 * (a + b)


def support_selfcut(Zs, d, ys, n=101):
    """cut that best reproduces the support mask (token IoU) from the support's own scores <z_s, d>."""
    u = Zs @ d
    g = ys >= 0.5
    ts = torch.linspace(u.min().item(), u.max().item(), n, device=u.device)
    p = u[None] > ts[:, None]
    iou = (p & g[None]).sum(1).float() / (p | g[None]).sum(1).float().clamp(min=1)
    return float(ts[iou.argmax()])


RULES = ['zero', 'vote', 'xknn', 'knnread', 'mknn', 'selfcal', 'consensus',
         'refit', 'iso', 'otsu', 'gmm', 'shift', 'prior']
DEFAULT_RULES = ['zero', 'vote', 'xknn', 'knnread', 'mknn', 'selfcal', 'consensus']
PRIMARY = 'vote'   # the LOCKED rule; the others test the neighbourhood hypothesis


@torch.no_grad()
def episode_scores(Zs, Zq, ys, size, cfg, seeds=None):
    """For directions S (support) and M (mutual-NN query rebuild, the locked recipe): token score maps and
    thresholds for every rule. Returns {row: (score [h,w], threshold)} plus the (O) query direction."""
    lab_s = ys >= 0.5
    pf_s, pb_s = protos_flat(Zs, ys)
    d_s = pf_s - pb_s
    ia, ib = mutual_nn_pairs(Zq, Zs)
    lab = ys[ib]
    keep = (lab >= 1 - cfg.mnn_conf) | (lab <= cfg.mnn_conf)
    fg_m = torch.zeros(Zq.shape[0], dtype=torch.bool, device=Zq.device)
    bg_m = torch.zeros_like(fg_m)
    fg_m[ia[keep & (lab >= 0.5)]] = True
    bg_m[ia[keep & (lab < 0.5)]] = True
    d_m = dir_from_seeds(Zq, fg_m, bg_m, pf_s, pb_s)

    pi_s = float(lab_s.float().mean())
    Wq = build_graph(Zq, 'pmi', cfg.ncut_k, cfg.tau)[0] if 'vote' in cfg.rules else None
    a_q, Ns, yh = cross_knn(Zq, Zs, ys, cfg.xknn_k)
    has_m, pos_m, neg_m = mutual_knn_labels(Zq, Zs, ys, cfg.xknn_k) if 'mknn' in cfg.rules else (None,) * 3
    a_soft = knn_votes(Zq, Zs, ys, cfg.xknn_k, cfg.tau)[1] if 'knnread' in cfg.rules else None
    out = {}
    for name, d in (('S', d_s), ('M', d_m)):
        v = Zq @ d
        for r in cfg.rules:
            if r == 'zero':
                out[f'{name}:zero'] = (v, 0.0)
            elif r == 'refit':
                out[f'{name}:refit'] = (rule_refit(Zq, d, cfg.refit_passes), 0.0)
            elif r == 'iso':
                out[f'{name}:iso'] = (v, rule_iso(v))
            elif r == 'otsu':
                out[f'{name}:otsu'] = (v, float(otsu(v)))
            elif r == 'gmm':
                out[f'{name}:gmm'] = (v, rule_gmm(v))
            elif r == 'shift':
                out[f'{name}:shift'] = (v, float(v.mean() - (Zs @ d).mean()))
            elif r == 'prior':
                out[f'{name}:prior'] = (v, prior_cut(v, pi_s))
            elif r == 'vote':
                thr, B = level_sets(v, LEVELS)
                crit = -(ranks(crit_ncut(B, Wq)) + ranks(crit_xknn(B, a_q, Ns, yh)))
                out[f'{name}:vote'] = (v, float(thr[crit.argmax()]))
            elif r == 'xknn':
                thr, B = level_sets(v, LEVELS)
                out[f'{name}:xknn'] = (v, float(thr[crit_xknn(B, a_q, Ns, yh).argmax()]))
            elif r == 'knnread':
                out[f'{name}:knnread'] = (a_soft, pi_s)
            elif r == 'mknn':
                thr, B = level_sets(v, LEVELS)
                out[f'{name}:mknn'] = (v, float(thr[balanced_agreement(B, pos_m, neg_m).argmax()]))
            elif r == 'selfcal':
                out[f'{name}:selfcal'] = (v, support_selfcut(Zs, d, ys))
            elif r == 'consensus':
                if seeds is None:
                    out[f'{name}:consensus'] = (v, 0.0)
                else:
                    thr, B = level_sets(v, LEVELS)
                    out[f'{name}:consensus'] = (v, float(thr[balanced_agreement(B, seeds[0], seeds[1]).argmax()]))
    out = {k: (s.reshape(size), t) for k, (s, t) in out.items()}
    return out, {'S': d_s, 'M': d_m}


# ================================================================================================
# Driver
# ================================================================================================
def csls(Zq, Zs, k):
    """CSLS (Conneau et al. 2018, cross-lingual embedding alignment): 2 cos(q, s) - r_q(q) - r_s(s), r = mean
    cosine to the k nearest neighbours in the OTHER set. Removes each token's 'hubness' (general popularity)
    before cross-set matching."""
    sim = Zq @ Zs.t()
    rq = sim.topk(min(k, sim.shape[1]), 1).values.mean(1)
    rs = sim.topk(min(k, sim.shape[0]), 0).values.mean(0)
    return 2 * sim - rq[:, None] - rs[None]


def mnn_from_sim(sim):
    ab = sim.argmax(1)
    ba = sim.argmax(0)
    ia = torch.nonzero(ba[ab] == torch.arange(sim.shape[0], device=sim.device)).reshape(-1)
    return ia, ab[ia]


def m_direction(Zq, Zs, ys, sim, cfg):
    """direction M (locked rule) from mutual-NN seeds under the given cross-set similarity; returns d and the
    fg seed mask (query tokens)."""
    pf_s, pb_s = protos_flat(Zs, ys)
    ia, ib = mnn_from_sim(sim)
    lab = ys[ib]
    keep = (lab >= 1 - cfg.mnn_conf) | (lab <= cfg.mnn_conf)
    fg = torch.zeros(Zq.shape[0], dtype=torch.bool, device=Zq.device)
    bg = torch.zeros_like(fg)
    fg[ia[keep & (lab >= 0.5)]] = True
    bg[ia[keep & (lab < 0.5)]] = True
    return dir_from_seeds(Zq, fg, bg, pf_s, pb_s), fg


def knn_from_sim(sim, ys, k):
    """cross_knn under an arbitrary cross-set similarity: query-side fg vote a_q, support-side query
    neighbours Ns, support labels."""
    yh = (ys >= 0.5).float()
    a_q = yh[sim.topk(min(k, sim.shape[1]), dim=1).indices].mean(1)
    Ns = sim.t().topk(min(k, sim.shape[0]), dim=1).indices
    return a_q, Ns, yh


def vote_cut(v, Wq, a_q, Ns, yh):
    thr, B = level_sets(v, LEVELS)
    crit = -(ranks(crit_ncut(B, Wq)) + ranks(crit_xknn(B, a_q, Ns, yh)))
    return float(thr[crit.argmax()])


def region_filter(pred, seed_full, vote_full):
    """seed-supported region filtering: keep a connected fg region if it contains a mutual-NN fg seed pixel OR
    its mean support-kNN fg vote is >= 0.5; if nothing survives keep the largest region. 8-connectivity."""
    from scipy import ndimage
    p = pred.cpu().numpy()
    lab, n = ndimage.label(p, structure=np.ones((3, 3), dtype=int))
    if n <= 1:
        return pred
    lab_t = torch.from_numpy(lab.astype(np.int64)).to(pred.device).reshape(-1)
    cnt = torch.bincount(lab_t, minlength=n + 1).float()
    seed_hit = torch.bincount(lab_t, weights=seed_full.reshape(-1).float(), minlength=n + 1) > 0
    vote_mean = torch.bincount(lab_t, weights=vote_full.reshape(-1).float(), minlength=n + 1) / cnt.clamp(min=1)
    keep = (seed_hit | (vote_mean >= 0.5))
    keep[0] = False
    if not keep[1:].any():
        keep[1 + int(cnt[1:].argmax())] = True
    return keep[lab_t].reshape(pred.shape)


LOCKED = 'big:dir:vote+gf'
MODES = ['base', 'big', 'shift']
SCORES = ['dir', 'pix', 'dir+pix', 'dir+topk', 'dir+reg', 'dir+pixq', 'dir+kern', 'dir+pix+reg']
RULES_FUSE = ['vote', 'vote+gf', 'ORACLE_t']


def zs(v):
    return (v - v.mean()) / v.std().clamp(min=EPS)


def masked_max(sim, m):
    return sim[:, m].max(1).values if m.any() else torch.zeros(sim.shape[0], device=sim.device)


def masked_topk_mean(sim, m, k):
    if not m.any():
        return torch.zeros(sim.shape[0], device=sim.device)
    sub = sim[:, m]
    return sub.topk(min(k, sub.shape[1]), 1).values.mean(1)


def region_protos(Z, m, K, seed):
    if m.sum() < 1:
        return None
    return spherical_kmeans(Z[m], min(K, int(m.sum())), seed=seed)


def query_seeds(Zq, Zs, ys, sim, cfg):
    ia, ib = mnn_from_sim(sim)
    lab = ys[ib]
    keep = (lab >= 1 - cfg.mnn_conf) | (lab <= cfg.mnn_conf)
    fg = torch.zeros(Zq.shape[0], dtype=torch.bool, device=Zq.device)
    bg = torch.zeros_like(fg)
    fg[ia[keep & (lab >= 0.5)]] = True
    bg[ia[keep & (lab < 0.5)]] = True
    return fg, bg


@torch.no_grad()
def fused_scores(Zq, Zs, ys, d, sim, cfg, seed):
    fg_s = ys >= 0.5
    need = {p for name in cfg.scores for p in name.split('+')}
    comp = {'dir': Zq @ d}
    if 'pix' in need:
        comp['pix'] = masked_max(sim, fg_s) - masked_max(sim, ~fg_s)
    if 'topk' in need:
        comp['topk'] = masked_topk_mean(sim, fg_s, cfg.topk) - masked_topk_mean(sim, ~fg_s, cfg.topk)
    if 'reg' in need:
        Pf, Pb = region_protos(Zs, fg_s, cfg.n_regions, seed), region_protos(Zs, ~fg_s, cfg.n_regions, seed + 1)
        if Pf is not None and Pb is not None:
            comp['reg'] = (Zq @ Pf.t()).max(1).values - (Zq @ Pb.t()).max(1).values
        else:
            comp['reg'] = comp['dir']
    if 'pixq' in need:
        fq, bq = query_seeds(Zq, Zs, ys, sim, cfg)
        qq = (Zq @ Zq.t()).fill_diagonal_(-1.0)
        comp['pixq'] = masked_max(qq, fq) - masked_max(qq, bq) if (fq.any() and bq.any()) else comp['dir']
    if 'kern' in need:
        comp['kern'] = knn_votes(Zq, Zs, ys, cfg.xknn_k, cfg.tau)[1] - 0.5
    out = {}
    for name in cfg.scores:
        parts = name.split('+')
        out[name] = comp[parts[0]] if len(parts) == 1 else torch.stack([zs(comp[p]) for p in parts]).mean(0)
    return out


def net_input_size(net, base=400):
    """the side the backbone natively sees for a 400px image: ViT -> largest multiple of the patch (392 for /14)."""
    p = getattr(net, 'patch', None)
    return (base // p) * p if p else base


@torch.no_grad()
def split_features(net, x, scale):
    """round 20: one backbone pass, two hypercolumns at the 'big' scale: z_graph from the default taps (query graph,
    smoothing, size judges' graph) and z_match from MATCH_TAPS (every support <-> query similarity, the score,
    alignment-EM). Each block unit-normalised, resized to the mid grid, concatenated, renormalised, as unit_maps."""
    S = net_input_size(net)
    xb = F.interpolate(x, (int(S * scale),) * 2, mode='bilinear', align_corners=False)
    feats = net(xb)
    z_graph = unit_maps(feats, ['concat'], net.names)['concat']
    size = feats['mid'].shape[-2:]
    parts = [F.normalize(F.interpolate(feats[f'x{b}'].float(), size, mode='bilinear', align_corners=True), dim=1)
             for b in MATCH_TAPS]
    return z_graph, F.normalize(torch.cat(parts, 1), dim=1)


@torch.no_grad()
def concat_features(net, x, mode, scale):
    """hypercolumn unit-token map [B,C,h,w] at one of three resolutions (no training, frozen backbone):
      base   the image at the backbone's native size (DINOv2 392px -> 28x28, ResNet-50 400px -> 25x25)
      big    the image resized by `scale` (DINOv2 784px -> 56x56, ResNet-50 800px -> 50x50)
      shift  shift-and-stitch: 4 passes at the native size on the image shifted by half a token stride
             (0/0, 0/s, s/0, s/s; reflect padding), interleaved into a grid twice as fine. Every pass sees the
             scale the backbone expects."""
    S = net_input_size(net)
    if mode == 'big':
        xb = F.interpolate(x, (int(S * scale),) * 2, mode='bilinear', align_corners=False)
        if HC_GROUPS:
            net.all_layers = True
            feats = net(xb)
            net.all_layers = False
            size = feats['mid'].shape[-2:]
            nz = lambda f: F.normalize(F.interpolate(f.float(), size, mode='bilinear', align_corners=True), dim=1)
            parts = [F.normalize(torch.stack([nz(feats['all'][b - 1]) for b in grp]).mean(0), dim=1) for grp in HC_GROUPS]
            return F.normalize(torch.cat(parts, 1), dim=1)
        return unit_maps(net(xb), ['concat'], net.names)['concat']
    xs = F.interpolate(x, (S, S), mode='bilinear', align_corners=False)
    z0 = unit_maps(net(xs), ['concat'], net.names)['concat']
    if mode == 'base':
        return z0
    g = z0.shape[-1]
    half = max(1, int(round(S / g / 2)))
    xp = F.pad(xs, (0, half, 0, half), mode='reflect')
    out = torch.zeros(z0.shape[0], z0.shape[1], 2 * g, 2 * g, device=z0.device, dtype=z0.dtype)
    for oy in (0, 1):
        for ox in (0, 1):
            if oy == 0 and ox == 0:
                z = z0
            else:
                xsh = xp[:, :, oy * half:oy * half + S, ox * half:ox * half + S]
                z = unit_maps(net(xsh), ['concat'], net.names)['concat']
            out[:, :, oy::2, ox::2] = z[:, :, :g, :g]
    return out


def box(x, r):
    """mean filter of radius r on [H,W] (integral image via avg_pool with count_include_pad=False)."""
    return F.avg_pool2d(x[None, None], 2 * r + 1, 1, r, count_include_pad=False)[0, 0]


def guided_filter(I, p, r, eps):
    """He et al. 2010 guided filter, grey guide I [H,W] in [0,1], input p [H,W]: edge-aware smoothing of p."""
    mI, mp = box(I, r), box(p, r)
    cov = box(I * p, r) - mI * mp
    var = box(I * I, r) - mI * mI
    a = cov / (var + eps)
    b = mp - a * mI
    return box(a, r) * I + box(b, r)


def superpixel_pool(score, rgb_np, n_segments, compactness):
    """average the full-resolution score inside SLIC superpixels of the query image."""
    from skimage.segmentation import slic
    seg = slic(rgb_np, n_segments=n_segments, compactness=compactness, start_label=0)
    lab = torch.from_numpy(seg.astype(np.int64)).to(score.device).reshape(-1)
    n = int(lab.max()) + 1
    s = torch.bincount(lab, weights=score.reshape(-1).double(), minlength=n)
    c = torch.bincount(lab, minlength=n).clamp(min=1)
    return (s / c)[lab].reshape(score.shape).to(score.dtype)


def same_area(score, frac):
    """mask of the top `frac` share of pixels of a refined score map (the vote cut's chosen area)."""
    if frac <= 0:
        return torch.zeros_like(score, dtype=torch.bool)
    v = score.reshape(-1).float()
    k = max(1, int(round(frac * v.numel())))
    t = torch.topk(v, k).values[-1]
    return score >= t


@torch.no_grad()
def query_saliency(net, xq, size):
    """two label-free saliency maps of the query from the SAME frozen DINOv2 (no second model), on the token grid
    `size`: 'att' = last-layer CLS->patch attention (mean over heads), 'cls' = cos(final CLS, final patch tokens).
    'att' is None if this transformers build cannot return attentions."""
    h, w = size
    side = h * net.patch
    xb = F.interpolate(xq, (side, side), mode='bilinear', align_corners=False)
    att = None
    try:
        out = net.net(pixel_values=xb, output_attentions=True)
        a = out.attentions[-1][0]                                 # [heads, T, T]
        att = a[:, 0, -h * w:].mean(0).reshape(h, w)
    except Exception:
        out = net.net(pixel_values=xb)
    last = out.last_hidden_state[0]
    cls = F.normalize(last[0], dim=0)
    patches = F.normalize(last[-h * w:], dim=1)
    clsmap = (patches @ cls).reshape(h, w)
    return {'att': att, 'cls': clsmap}


def auc_pos_neg(score, pos, neg, cap=20000):
    """AUC that `score` ranks pos pixels above neg pixels (subsampled)."""
    p, n = score[pos], score[neg]
    if p.numel() == 0 or n.numel() == 0:
        return float('nan')
    g = torch.Generator(device='cpu').manual_seed(0)
    if p.numel() > cap:
        p = p[torch.randperm(p.numel(), generator=g)[:cap].to(p.device)]
    if n.numel() > cap:
        n = n[torch.randperm(n.numel(), generator=g)[:cap].to(n.device)]
    lab = torch.cat([torch.ones_like(p, dtype=torch.bool), torch.zeros_like(n, dtype=torch.bool)])
    return token_auc(torch.cat([p, n]).float(), lab)


def border_components(mask):
    """pixels of `mask` belonging to connected regions that touch the image border."""
    from scipy import ndimage
    m = mask.cpu().numpy()
    lab, n = ndimage.label(m, structure=np.ones((3, 3), dtype=int))
    if n == 0:
        return torch.zeros_like(mask)
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    edge = edge[edge > 0]
    return torch.from_numpy(np.isin(lab, edge)).to(mask.device)


def otsu_gate(sal_full, pred):
    """label-free gate: keep predicted pixels whose saliency is above the Otsu split of the query saliency."""
    t = otsu(sal_full.reshape(-1).float())
    return pred & (sal_full > t)


def rgb_to_lab(rgb):
    """[3,H,W] sRGB in [0,1] -> CIE Lab [3,H,W] (D65)."""
    c = torch.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    M = torch.tensor([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750],
                      [0.0193339, 0.1191920, 0.9503041]], device=rgb.device, dtype=rgb.dtype)
    xyz = torch.einsum('ij,jhw->ihw', M, c)
    xyz = xyz / torch.tensor([0.95047, 1.0, 1.08883], device=rgb.device, dtype=rgb.dtype)[:, None, None]
    f = torch.where(xyz > 0.008856, xyz.clamp(min=1e-8) ** (1 / 3), 7.787 * xyz + 16 / 116)
    L = 116 * f[1] - 16
    a = 500 * (f[0] - f[1])
    b = 200 * (f[1] - f[2])
    return torch.stack([L, a, b])


def gaussian_blur(x, sigma):
    """x [C,H,W]; separable Gaussian, reflect padding."""
    r = max(1, int(3 * sigma))
    t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-t ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    C = x.shape[0]
    y = F.pad(x[None], (r, r, 0, 0), mode='reflect')
    y = F.conv2d(y, k.view(1, 1, 1, -1).repeat(C, 1, 1, 1), groups=C)
    y = F.pad(y, (0, 0, r, r), mode='reflect')
    y = F.conv2d(y, k.view(1, 1, -1, 1).repeat(C, 1, 1, 1), groups=C)
    return y[0]


def edge_map(lab, sigma):
    """colour gradient magnitude (Sobel on the blurred Lab channels, summed), normalised by its image mean."""
    x = gaussian_blur(lab, sigma)[None]
    kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=lab.device, dtype=lab.dtype) / 8
    C = x.shape[1]
    gx = F.conv2d(F.pad(x, (1, 1, 1, 1), mode='reflect'), kx.view(1, 1, 3, 3).repeat(C, 1, 1, 1), groups=C)
    gy = F.conv2d(F.pad(x, (1, 1, 1, 1), mode='reflect'), kx.t().contiguous().view(1, 1, 3, 3).repeat(C, 1, 1, 1),
                  groups=C)
    e = torch.sqrt(gx ** 2 + gy ** 2).sum(1)[0]
    return e / e.mean().clamp(min=EPS)


def dilate(m, r):
    return F.max_pool2d(m, 2 * r + 1, 1, r)


def erode(m, r):
    return 1 - F.max_pool2d(1 - m, 2 * r + 1, 1, r)


@torch.no_grad()
def boundary_criteria(cands, lab, E, Zq_grid, cfg):
    """cands [N,H,W] float masks (nested, support-anchored). Returns per-candidate image-boundary evidence:
       edge  = mean colour-gradient strength on the candidate's boundary
       ccol  = Fisher contrast of Lab colour between an inner band and an outer ring (width cfg.ring px)
       cfeat = 1 - cos(mean DINOv2 token of the inner band, of the outer ring), on the token grid."""
    m = cands[:, None]
    bd = (m - erode(m, 1))[:, 0]                                     # 1-px boundary
    inner = (m - erode(m, cfg.ring))[:, 0]
    ring = (dilate(m, cfg.ring) - m)[:, 0]
    nb = bd.sum((1, 2))
    edge = (bd * E[None]).sum((1, 2)) / nb.clamp(min=1)
    edge[nb < 1] = -1e9

    def stats(w):
        n = w.sum((1, 2)).clamp(min=1)
        mu = torch.einsum('nhw,chw->nc', w, lab) / n[:, None]
        ex2 = torch.einsum('nhw,chw->nc', w, lab ** 2) / n[:, None]
        return mu, (ex2 - mu ** 2).clamp(min=0), n
    mi, vi, ni = stats(inner)
    mr, vr, nr = stats(ring)
    ccol = ((mi - mr) ** 2 / (vi + vr + 1.0)).sum(1)
    bad = (ni < 2) | (nr < 2)
    ccol[bad] = -1e9
    h, w = Zq_grid.shape[-2:]
    gi = F.adaptive_avg_pool2d(inner[:, None], (h, w))[:, 0].reshape(cands.shape[0], -1)
    gr = F.adaptive_avg_pool2d(ring[:, None], (h, w))[:, 0].reshape(cands.shape[0], -1)
    Z = Zq_grid.reshape(Zq_grid.shape[0], -1).t()                    # [hw, C]
    fi = F.normalize(gi @ Z, dim=1)
    fr = F.normalize(gr @ Z, dim=1)
    cfeat = 1 - (fi * fr).sum(1)
    cfeat[(gi.sum(1) < 1e-3) | (gr.sum(1) < 1e-3)] = -1e9
    return {'edge': edge, 'ccol': ccol, 'cfeat': cfeat}


RULES_B = ['vote', 'pka', 'cyc', 'vote+pka', 'vote+cyc', 'pka+cyc', 'vote+pka+cyc', 'vote+ccol']
PRIMARY_B = 'vote+pka'


@torch.no_grad()
def pka_scores(Zq, Zs, ys, Bq, k, q_cap, s_cap, seed):
    """Platonic kernel alignment of each joint labelling [support mask ; candidate] with the k-NN-restricted
    cosine kernel of the joint token set. Bq [N, nq] token-level candidate masks."""
    dev = Zq.device
    qi = subsample(Zq.shape[0], q_cap, seed, dev)
    si = subsample(Zs.shape[0], s_cap, seed + 1, dev)
    Z = torch.cat([Zs[si], Zq[qi]])
    n = Z.shape[0]
    Kf = Z @ Z.t()
    idx = Kf.clone().fill_diagonal_(-2).topk(min(k, n - 1), 1).indices
    M = torch.zeros(n, n, device=dev, dtype=torch.bool).scatter_(1, idx, True)
    M = M | M.t()
    K = torch.where(M, Kf, torch.zeros_like(Kf))
    ls = (ys[si] >= 0.5).float()
    L = torch.cat([ls[None].expand(Bq.shape[0], -1), Bq[:, qi]], 1)          # [N, n]
    Lc = L - L.mean(1, keepdim=True)
    return ((Lc @ K) * Lc).sum(1) / (Lc * Lc).sum(1).clamp(min=EPS)


@torch.no_grad()
def pka_terms(Zq, Zs, ys, Bq, ks, q_cap, s_cap, seed):
    """decomposed Platonic kernel alignment for each k in ks -> dict name -> [N] numpy."""
    dev = Zq.device
    qi = subsample(Zq.shape[0], q_cap, seed, dev)
    si = subsample(Zs.shape[0], s_cap, seed + 1, dev)
    Z = torch.cat([Zs[si], Zq[qi]])
    n, ns = Z.shape[0], len(si)
    Kf = Z @ Z.t()
    order = Kf.clone().fill_diagonal_(-2).topk(min(max(ks), n - 1), 1).indices
    ls = (ys[si] >= 0.5).float()
    Lq = Bq[:, qi]
    L = torch.cat([ls[None].expand(Bq.shape[0], -1), Lq], 1)
    Lc = L - L.mean(1, keepdim=True)
    den = (Lc * Lc).sum(1).clamp(min=EPS)
    Ls_, Lq_ = Lc[:, :ns], Lc[:, ns:]
    lsc = ls - ls.mean()
    lqc = Lq - Lq.mean(1, keepdim=True)
    out = {}
    for k in ks:
        M = torch.zeros(n, n, device=dev, dtype=torch.bool).scatter_(1, order[:, :min(k, n - 1)], True)
        M = M | M.t()
        K = torch.where(M, Kf, torch.zeros_like(Kf))
        Kss, Ksq, Kqq = K[:ns, :ns], K[:ns, ns:], K[ns:, ns:]
        ss = ((Ls_ @ Kss) * Ls_).sum(1)
        sq = 2 * ((Ls_ @ Ksq) * Lq_).sum(1)
        qq = ((Lq_ @ Kqq) * Lq_).sum(1)
        out[f'pka{k}'] = (ss + sq + qq) / den
        out[f'sq{k}'] = sq / den
        out[f'qq{k}'] = qq / den
        out[f'xal{k}'] = (lsc @ Ksq * lqc).sum(1) / (lsc.norm() * lqc.norm(dim=1)).clamp(min=EPS)
        out[f'qal{k}'] = ((lqc @ Kqq) * lqc).sum(1) / (lqc * lqc).sum(1).clamp(min=EPS)
    return {kk: v.float().cpu().numpy() for kk, v in out.items()}


@torch.no_grad()
def cycle_scores(Zq, Zs, ys, Bq, n_shot):
    """query prototypes of each candidate -> direction -> segment the support at cut 0 -> mean support IoU."""
    cnt_f = Bq.sum(1, keepdim=True).clamp(min=1)
    cnt_b = (1 - Bq).sum(1, keepdim=True).clamp(min=1)
    Pf = F.normalize(Bq @ Zq / cnt_f, dim=1)
    Pb = F.normalize((1 - Bq) @ Zq / cnt_b, dim=1)
    U = (Pf - Pb) @ Zs.t() > 0                                                # [N, ns]
    g = (ys >= 0.5)[None].expand_as(U)
    U = U.reshape(U.shape[0], n_shot, -1)
    g = g.reshape(g.shape[0], n_shot, -1)
    iou = (U & g).sum(2).float() / (U | g).sum(2).float().clamp(min=1)
    return iou.mean(1)


def choose(crit, rule):
    """index of the chosen candidate; every criterion -> ranks (0 = best); vote = rank sum of its ncut and
    cross-kNN halves (as in the locked rule); combinations give each named part equal weight."""
    r = {k: ranks(v) for k, v in crit.items()}
    parts = {'vote': (r['ncut'] + r['xknn']) / 2, 'pka': r['pka'], 'cyc': r['cyc'], 'ccol': r['ccol']}
    total = sum(parts[p] for p in rule.split('+'))
    return int(total.argmin())


@torch.no_grad()
def query_eig(Wq):
    """full eigendecomposition of the symmetrised query graph, eigenvalues descending."""
    Ws = 0.5 * (Wq + Wq.t())
    ev, U = torch.linalg.eigh(Ws.double())
    return ev.flip(0).float(), U.flip(1).float()


def variants(cfg):
    return ['a0'] + [f'm{cfg.hard_m}'] + [f'a{a:g}' for a in cfg.alphas]


def bimodality(v):
    vv = v.reshape(-1).float()
    t = otsu(vv)
    lo, hi = vv <= t, vv > t
    if not lo.any() or not hi.any():
        return 0.0, t
    w0 = lo.float().mean()
    return float(w0 * (1 - w0) * (vv[hi].mean() - vv[lo].mean()) ** 2 / vv.var().clamp(min=EPS)), t


# ---------------------------------------------------------------- offline analysis (numpy only)
def load_dump(path):
    z = np.load(path)
    dump = {}
    for name in z.files:
        key, f = name.split('|')
        dump.setdefault(key, {})[f] = z[name]
    out = {}
    for key, d in dump.items():
        n = len(d['cls'])
        out[key] = [{f: d[f][i] for f in d} for i in range(n)]
    return out


def np_ranks(x):
    r = np.empty(len(x))
    r[np.argsort(-x, kind='stable')] = np.arange(len(x))
    return r


def spearman(a, b):
    return float(np.corrcoef(np_ranks(a), np_ranks(b))[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else 0.0


def vote_rank(e):
    return (np_ranks(e['ncut']) + np_ranks(e['xknn'])) / 2


def pick(e, rule):
    """rule: '+'-joined parts; 'vote' or any dumped criterion name; equal-weight rank sum; argmin."""
    tot = 0
    for p in rule.split('+'):
        tot = tot + (vote_rank(e) if p == 'vote' else np_ranks(e[p]))
    return int(np.argmin(tot))


def constrained(e, crit, mode):
    """vote's candidate, then move by crit only to larger (grow) or smaller (shrink) candidates."""
    iv = pick(e, 'vote')
    r = vote_rank(e) + np_ranks(e[crit])
    allowed = np.arange(len(r)) >= iv if mode == 'grow' else np.arange(len(r)) <= iv
    r = np.where(allowed, r, np.inf)
    return int(np.argmin(r))


def interior_gate(e, crit):
    ip = int(np.argmax(e[crit]))
    return pick(e, 'vote+' + crit) if 0 < ip < len(e[crit]) - 1 else pick(e, 'vote')


def class_miou(eps, idx):
    I, U = {}, {}
    for e, i in zip(eps, idx):
        I[e['cls']] = I.get(e['cls'], 0) + e['I'][i]
        U[e['cls']] = U.get(e['cls'], 0) + e['U'][i]
    return 100 * float(np.mean([I[c] / max(U[c], 1) for c in I]))


def cand_iou(e, i):
    return float(e['I'][i] / max(e['U'][i], 1))


def auc(score, lab):
    score, lab = np.asarray(score, float), np.asarray(lab, bool)
    if lab.all() or (~lab).all():
        return float('nan')
    r = np_ranks(-score) + 1
    return float((r[lab].sum() - lab.sum() * (lab.sum() + 1) / 2) / (lab.sum() * (~lab).sum()))


def table(dump, rows, fn, title, fmt='{:>9.2f}'):
    keys = list(dump)
    print(f'\n=== {title}')
    print(f'{"":22s}' + ''.join(f'{k.replace("shot", ""):>13s}' for k in keys) + f'{"TGT 1":>9s}{"TGT 5":>9s}')
    for name, spec in rows:
        vals = [fn(dump[k], spec) for k in keys]
        t1 = [v for k, v in zip(keys, vals) if not k.startswith('pascal') and k.endswith('/1shot')]
        t5 = [v for k, v in zip(keys, vals) if not k.startswith('pascal') and k.endswith('/5shot')]
        print(f'{name:22s}' + ''.join(f'{v:>13.2f}' for v in vals)
              + f'{np.nanmean(t1) if t1 else float("nan"):>9.2f}{np.nanmean(t5) if t5 else float("nan"):>9.2f}')


def analyse(dump, cfg):
    ks = cfg.pka_ks
    k0 = 10 if 10 in ks else ks[0]
    P = f'pka{k0}'
    miou = lambda eps, f: class_miou(eps, [f(e) for e in eps])
    # A: decomposition
    rows = [('vote (v3)', lambda e: pick(e, 'vote')), ('CAND_ORACLE (O)', lambda e: int(np.argmax(e['I'] / np.maximum(e['U'], 1))))]
    for t in ['pka', 'sq', 'qq', 'xal', 'qal']:
        rows.append((f'{t}{k0} alone', lambda e, t=t: pick(e, f'{t}{k0}')))
    for t in ['pka', 'sq', 'qq', 'xal', 'qal']:
        for k in ks:
            rows.append((f'vote+{t}{k}', lambda e, t=t, k=k: pick(e, f'vote+{t}{k}')))
    table(dump, rows, miou, 'A  DECOMPOSITION, mIoU (class-accumulated, as pka_cut). sq / xal = cross-image (PRH) term, '
          'qq / qal = within-query term')
    # B: bias
    crits = ['ncut', 'xknn', P, f'sq{k0}', f'qq{k0}', f'xal{k0}', f'qal{k0}', 'cyc', 'ccol']
    table(dump, [(c, c) for c in crits], lambda eps, c: float(np.mean([spearman(e[c], e['area']) for e in eps])),
          'B1 BIAS: mean Spearman(criterion, candidate area) over episodes (+ = prefers big, - = small)')
    pos = [('vote', lambda e: pick(e, 'vote')), ('oracle', lambda e: int(np.argmax(e['I'] / np.maximum(e['U'], 1))))] + \
          [(c, lambda e, c=c: int(np.argmax(e[c]))) for c in [P, f'sq{k0}', f'qq{k0}', f'xal{k0}', f'qal{k0}']]
    table(dump, pos, lambda eps, f: float(np.mean([f(e) for e in eps])),
          'B2 mean chosen candidate index (0 = smallest area 0.5%, 39 = largest 90%)')
    table(dump, pos, lambda eps, f: 100 * float(np.mean([f(e) in (0, 39) for e in eps])),
          'B3 % episodes whose argmax is at the END of the candidate range (0 or 39)')
    # C: complementarity
    def switch(eps, _):
        idx = []
        for e in eps:
            a, b2 = pick(e, 'vote'), pick(e, 'vote+' + P)
            idx.append(a if cand_iou(e, a) >= cand_iou(e, b2) else b2)
        return class_miou(eps, idx)
    keys = list(dump)
    print('\n=== C1 SWITCH CEILING: mIoU of vote, vote+pka, and the per-episode better of the two (O)')
    print(f'{"run":16s}{"vote":>8s}{"v+pka":>8s}{"best(O)":>9s}{"helps":>7s}{"hurts":>7s}  (episodes, |dIoU| > 0.02)')
    feats_all, lab_all = [], []
    for k in keys:
        eps = dump[k]
        iv = [pick(e, 'vote') for e in eps]
        ip = [pick(e, 'vote+' + P) for e in eps]
        d = np.array([cand_iou(e, b2) - cand_iou(e, a) for e, a, b2 in zip(eps, iv, ip)])
        print(f'{k:16s}{class_miou(eps, iv):>8.2f}{class_miou(eps, ip):>8.2f}{switch(eps, None):>9.2f}'
              f'{int((d > .02).sum()):>7d}{int((d < -.02).sum()):>7d}')
        for e, a, b2, dd in zip(eps, iv, ip, d):
            if abs(dd) <= .02:
                continue
            pk = e[P]
            srt = np.sort(pk)
            am = int(np.argmax(pk))
            feats_all.append({'run': k,
                              'interior': float(0 < am < 39),
                              'margin': float((srt[-1] - srt[-2]) / (np.ptp(pk) + EPS)),
                              'log_area_ratio': float(np.log2(e['area'][b2] / max(e['area'][a], 1e-6))),
                              'grows': float(e['area'][b2] > e['area'][a]),
                              'vote_area': float(e['area'][a]),
                              'agree_vote_pka': spearman(-vote_rank(e), pk),
                              'agree_sq_qq': spearman(e[f'sq{k0}'], e[f'qq{k0}']),
                              'xal_peak_interior': float(0 < int(np.argmax(e[f'xal{k0}'])) < 39)})
            lab_all.append(dd > 0)
    print('\n=== C2 LABEL-FREE PREDICTORS of "vote+pka helps" (episodes where it changes IoU by > 0.02). AUC > 0.5 = '
          'higher value -> helps')
    names = [n for n in feats_all[0] if n != 'run'] if feats_all else []
    groups = {'ALL': None, 'TGT 1': '/1shot', 'TGT 5': '/5shot'}
    print(f'{"feature":20s}' + ''.join(f'{g:>9s}' for g in groups) + '   n(helps/hurts) ALL')
    lab_all = np.array(lab_all)
    for n in names:
        vals = []
        for g, suf in groups.items():
            m = np.array([suf is None or (f['run'].endswith(suf) and not f['run'].startswith('pascal'))
                          for f in feats_all])
            vals.append(auc([f[n] for f, mm in zip(feats_all, m) if mm], lab_all[m]))
        print(f'{n:20s}' + ''.join(f'{v:>9.3f}' for v in vals) + f'   {int(lab_all.sum())}/{int((~lab_all).sum())}')
    # D: structured rules
    rows = [('vote (v3)', lambda e: pick(e, 'vote')), ('vote+' + P, lambda e: pick(e, 'vote+' + P)),
            (f'vote+{P} GROW only', lambda e: constrained(e, P, 'grow')),
            (f'vote+{P} SHRINK only', lambda e: constrained(e, P, 'shrink')),
            (f'vote+{P} if interior', lambda e: interior_gate(e, P)),
            (f'vote+xal{k0} GROW only', lambda e: constrained(e, f'xal{k0}', 'grow')),
            (f'vote+xal{k0} if inter.', lambda e: interior_gate(e, f'xal{k0}')),
            (f'vote+sq{k0} GROW only', lambda e: constrained(e, f'sq{k0}', 'grow'))]
    table(dump, rows, miou, 'D  STRUCTURED RULES (exploratory; confirm any choice on --seeds 1 with the rule fixed)')
    # per-run size error of the structured rules
    print('\n=== D2 halo / core episodes (area > 1.4x / < 0.7x true), vote -> vote+pka -> GROW only')
    for k in keys:
        eps = dump[k]
        def hc(f):
            r = np.array([e['area'][f(e)] / max(e['true_frac'], 1e-6) for e in eps])
            return int((r > 1.4).sum()), int((r < 0.7).sum())
        a, b2, c = hc(lambda e: pick(e, 'vote')), hc(lambda e: pick(e, 'vote+' + P)), hc(lambda e: constrained(e, P, 'grow'))
        print(f'{k:16s} halo {a[0]:>3d}->{b2[0]:>3d}->{c[0]:>3d}   core {a[1]:>3d}->{b2[1]:>3d}->{c[1]:>3d}')



def miou_from(eps, pre):
    I, U = {}, {}
    for e in eps:
        c = int(e['cls'])
        I[c] = I.get(c, 0) + float(e[pre + '_I'])
        U[c] = U.get(c, 0) + float(e[pre + '_U'])
    return 100 * float(np.mean([I[c] / max(U[c], 1) for c in I]))


def analyse_spec(dump, cfg):
    runs = list(dump)
    ms = variants(cfg)
    P = cfg.primary
    hdr = f'{"":22s}' + ''.join(f'{k.replace("shot", ""):>13s}' for k in runs) + f'{"TGT 1":>9s}{"TGT 5":>9s}'

    def line(name, vals):
        t1 = [v for k, v in zip(runs, vals) if not k.startswith('pascal') and k.endswith('/1shot')]
        t5 = [v for k, v in zip(runs, vals) if not k.startswith('pascal') and k.endswith('/5shot')]
        print(f'{name:22s}' + ''.join(f'{v:>13.2f}' for v in vals) +
              f'{np.mean(t1) if t1 else float("nan"):>9.2f}{np.mean(t5) if t5 else float("nan"):>9.2f}')
    print(f'\n=== mIoU (class-accumulated). a0 = recipe v3; mK = hard projection (reference); aX = soft filter '
          f'(I + X L)^-1. PRIMARY = {P} {cfg.primary_tag} (declared before the run); xfer = size from v3 vote, shape from the variant. (O) = uses the query mask')
    print(hdr)
    for tag in ('vote', 'xfer', 'otsu', 'oracle'):
        for m in ms:
            nm = f'{m} {tag}' + (' (O)' if tag == 'oracle' else '') + \
                 ('  <- v3' if (m == 'a0' and tag == 'vote') else '') + ('  <- PRIMARY' if (m == P and tag == cfg.primary_tag) else '')
            line(nm, [miou_from(dump[k], f'{m}_{tag}') for k in runs])
    print('  reference (50 ep, seed 0): v3 67.5/73.1; m16 68.4/73.0; per-episode best m (O) 74.6/78.5; RSRM (its paper) 68.4/73.1')
    print('\n=== score diagnostics: median bimodality | median token AUC of the filtered score [AUC uses the mask]')
    print(hdr)
    for m in ms:
        line(f'{m} bimod', [float(np.median([e[f'{m}_bimod'] for e in dump[k]])) for k in runs])
    for m in ms:
        line(f'{m} AUC', [float(np.nanmedian([e[f'{m}_auc'] for e in dump[k]])) for k in runs])
    print('\n=== SIZE: median log2(predicted / true fg) of the vote pick | halo (>1.4x) / core (<0.7x) episodes')
    print(f'{"run":16s}' + ''.join(f'{m:>16s}' for m in ms))
    for k in runs:
        cells = []
        for m in ms:
            r = np.array([e[f'{m}_vote_area'] / max(e['true_frac'], 1e-6) for e in dump[k]])
            cells.append(f'{np.median(np.log2(np.maximum(r, 1e-6))):+.2f} {int((r > 1.4).sum()):>2d}/{int((r < 0.7).sum()):<2d}')
        print(f'{k:16s}' + ''.join(f'{c:>16s}' for c in cells))
    print(f'\n=== PER-EPISODE: episodes where {P} {cfg.primary_tag} beats / loses to v3 by > 0.02 IoU')
    for k in runs:
        d = np.array([e[f'{P}_{cfg.primary_tag}_I'] / max(e[f'{P}_{cfg.primary_tag}_U'], 1) - e['a0_vote_I'] / max(e['a0_vote_U'], 1)
                      for e in dump[k]])
        print(f'{k:16s} better {int((d > .02).sum()):>3d}   worse {int((d < -.02).sum()):>3d}   mean dIoU {100 * d.mean():+.2f}')


# ---------------------------------------------------------------- Procrustes variants
def _apply(Zs, xs, V, R_rows):
    """R_rows: [ns, r, r] or [r, r] rotation(s) for each support token inside the PCA subspace."""
    if R_rows.dim() == 2:
        rot = xs @ R_rows
    else:
        rot = torch.bmm(xs[:, None], R_rows)[:, 0]
    return F.normalize(Zs + (rot - xs) @ V.t(), dim=1)


def proc_glob(Zs, Zq, cfg, seed):
    m, V = pca_basis(torch.cat([Zs, Zq]), cfg.proc_r, seed)
    xs, xq = (Zs - m) @ V, (Zq - m) @ V
    ia, ib = mutual_nn_pairs(Zs, Zq)
    R = procrustes(xs[ia], xq[ib]) if ia.numel() >= 3 else torch.eye(V.shape[1], device=Zs.device)
    fit = float(F.cosine_similarity(xs[ia] @ R, xq[ib], dim=1).mean()) if ia.numel() >= 3 else float('nan')
    return _apply(Zs, xs, V, R), {'m': m, 'V': V, 'xs': xs, 'xq': xq, 'ia': ia, 'ib': ib, 'R': R,
                                  'fit': fit, 'mnn_rate': ia.numel() / Zq.shape[0]}


def pseudo_labels(vm):
    t = otsu(vm)
    hi, lo = vm > t, vm <= t
    fg = hi & (vm >= vm[hi].median()) if hi.any() else hi
    bg = lo & (vm <= vm[lo].median()) if lo.any() else lo
    return fg, bg


def proc_cls(Zs, Zq, ys, G, fg_q, bg_q, cfg):
    xs, xq, V = G['xs'], G['xq'], G['V']
    fs = ys >= 0.5
    X, Y = [], []
    for ms_, mq_ in ((fs, fg_q), (~fs, bg_q)):
        if ms_.sum() < 2 or mq_.sum() < 2:
            continue
        si, qi = torch.nonzero(ms_).reshape(-1), torch.nonzero(mq_).reshape(-1)
        a, b = mutual_nn_pairs(Zs[si], Zq[qi])
        X.append(xs[si[a]])
        Y.append(xq[qi[b]])
        w = max(1, int(cfg.cls_proto_w * max(a.numel(), 1)))      # prototype pair, weighted
        X.append(xs[si].mean(0, keepdim=True).expand(w, -1))
        Y.append(xq[qi].mean(0, keepdim=True).expand(w, -1))
    if not X:
        return _apply(Zs, xs, V, G['R'])
    X, Y = torch.cat(X), torch.cat(Y)
    R = procrustes(X, Y) if X.shape[0] >= 3 else G['R']
    return _apply(Zs, xs, V, R)


def proc_loc(Zs, G, cfg, seed):
    xs, xq, V, ia, ib = G['xs'], G['xq'], G['V'], G['ia'], G['ib']
    C = spherical_kmeans(Zs, cfg.loc_k, seed=seed)
    lab = (Zs @ C.t()).argmax(1)
    Rs = G['R'][None].expand(C.shape[0], -1, -1).clone()
    if ia.numel() >= 3:
        for c in range(C.shape[0]):
            sel = lab[ia] == c
            if sel.sum() < 3:
                continue
            X = torch.cat([xs[ia[sel]], cfg.loc_shrink * xs[ia]])
            Y = torch.cat([xq[ib[sel]], cfg.loc_shrink * xq[ib]])
            Rs[c] = procrustes(X, Y)
    return _apply(Zs, xs, V, Rs[lab])



def analyse_proc(dump, cfg):
    runs = list(dump)
    hdr = f'{"":24s}' + ''.join(f'{k.replace("shot", ""):>13s}' for k in runs) + f'{"TGT 1":>9s}{"TGT 5":>9s}'

    def line(name, vals):
        t1 = [v for k, v in zip(runs, vals) if not k.startswith('pascal') and k.endswith('/1shot')]
        t5 = [v for k, v in zip(runs, vals) if not k.startswith('pascal') and k.endswith('/5shot')]
        print(f'{name:24s}' + ''.join(f'{v:>13.2f}' for v in vals) +
              f'{np.nanmean(t1) if t1 else float("nan"):>9.2f}{np.nanmean(t5) if t5 else float("nan"):>9.2f}')
    V_ = ['none', 'glob', 'cls', 'loc']
    print(f'\n=== mIoU (class-accumulated). glob = current v3. vote = v3 cut; xfer = a{cfg.alpha:g} query-graph shape at '
          f'v3 size (current best); oracle (O) = best of the 40 candidates')
    print(hdr)
    for tag in ('vote', 'xfer', 'oracle'):
        for v_ in V_:
            line(f'{v_} {tag}' + (' (O)' if tag == 'oracle' else '') + ('  <- v3' if (v_, tag) == ('glob', 'vote') else '')
                 + ('  <- current best' if (v_, tag) == ('glob', 'xfer') else ''),
                 [miou_from(dump[k], f'{v_}_{tag}') for k in runs])
    print('\n=== DIRECTION [L]: median cos(d_s, d_q) after alignment | median token AUC of the v3 score')
    print(hdr)
    for met in ('cos_dir', 'auc'):
        for v_ in V_:
            line(f'{v_} {met}', [float(np.nanmedian([e[f'{v_}_{met}'] for e in dump[k]])) for k in runs])
    print('\n=== SIGNAL (label-free, glob fit): Spearman over episodes with v3 IoU and with cos_dir [L]; median value')
    print(f'{"":24s}' + ''.join(f'{k.replace("shot", ""):>13s}' for k in runs))
    for sig in ('fit', 'mnn_rate'):
        x = {k: np.array([e[sig] for e in dump[k]], float) for k in runs}
        iou = {k: np.array([e['glob_vote_I'] / max(e['glob_vote_U'], 1) for e in dump[k]]) for k in runs}
        cd = {k: np.array([e['glob_cos_dir'] for e in dump[k]], float) for k in runs}
        print(f'{sig + " ~ IoU":24s}' + ''.join(f'{spearman(x[k], iou[k]) if np.std(x[k]) > 0 else float("nan"):>13.2f}' for k in runs))
        print(f'{sig + " ~ cos_dir":24s}' + ''.join(f'{spearman(x[k], cd[k]) if np.std(x[k]) > 0 else float("nan"):>13.2f}' for k in runs))
        print(f'{sig + " median":24s}' + ''.join(f'{np.nanmedian(x[k]):>13.3f}' for k in runs))
    print('  10 episodes per run: per-domain numbers move by several points; read for direction only.')



# ---------------------------------------------------------------- size estimators
def platt(s, y, iters=50):
    """2-parameter logistic fit p = sigmoid(a s + b) by Newton (ridge 1e-3)."""
    s, y = s.double(), y.double()
    a, b = torch.ones((), dtype=s.dtype, device=s.device), torch.zeros((), dtype=s.dtype, device=s.device)
    sd = s.std().clamp(min=1e-6)
    a = a / sd
    for _ in range(iters):
        p = torch.sigmoid(a * s + b)
        g = torch.stack([((p - y) * s).sum() + 1e-3 * a, (p - y).sum()])
        w = (p * (1 - p)).clamp(min=1e-9)
        H = torch.stack([torch.stack([(w * s * s).sum() + 1e-3, (w * s).sum()]),
                         torch.stack([(w * s).sum(), w.sum() + 1e-9])])
        step = torch.linalg.solve(H, g)
        a, b = a - step[0], b - step[1]
    return float(a), float(b)


def em_prior(s_q, s_s, y_s, iters=200):
    a, b = platt(s_s, y_s)
    pq = torch.sigmoid(a * s_q.double() + b)
    ps = torch.sigmoid(a * s_s.double() + b)
    pi_s = float(ps.mean().clamp(1e-4, 1 - 1e-4))
    pi = pi_s
    for _ in range(iters):
        num = pq * pi / pi_s
        adj = num / (num + (1 - pq) * (1 - pi) / (1 - pi_s))
        new = float(adj.mean())
        if abs(new - pi) < 1e-6:
            pi = new
            break
        pi = new
    return min(max(pi, 0.005), 0.9)


def bbe_prior(s_q, s_p, delta=0.1, gamma=0.01, n_grid=200):
    if s_p.numel() < 2:
        return float('nan')
    allv = torch.cat([s_q, s_p]).float()
    cs = torch.quantile(allv, torch.linspace(0, 1, n_grid, device=allv.device))
    qu = (s_q.float()[None] >= cs[:, None]).float().mean(1)
    qp = (s_p.float()[None] >= cs[:, None]).float().mean(1)
    pen = math.sqrt(math.log(4 / delta) / (2 * s_q.numel())) + (1 + gamma) * math.sqrt(math.log(4 / delta) / (2 * s_p.numel()))
    ok = qp > 0
    obj = torch.where(ok, (qu + pen) / qp.clamp(min=1e-9), torch.full_like(qu, float('inf')))
    c = int(obj.argmin())
    pi = float(qu[c] / qp[c].clamp(min=1e-9))
    return min(max(pi, 0.005), 0.9)


LOG_LEVELS = np.log(np.array(LEVELS))


def nearest_idx(pi):
    return int(np.abs(LOG_LEVELS - math.log(max(pi, 1e-4))).argmin())


def band_vote(tot, pi, lo=0.9, hi=1.3):
    L = np.array(LEVELS)
    ok = (L >= lo * pi) & (L <= hi * pi)
    if not ok.any():
        return nearest_idx(pi)
    t = tot.detach().cpu().numpy().copy()
    t[~ok] = np.inf
    return int(t.argmin())



def analyse_size(dump, cfg):
    runs = list(dump)
    hdr = f'{"":24s}' + ''.join(f'{k.replace("shot", ""):>13s}' for k in runs) + f'{"TGT 1":>9s}{"TGT 5":>9s}'

    def line(name, vals):
        t1 = [v for k, v in zip(runs, vals) if not k.startswith('pascal') and k.endswith('/1shot')]
        t5 = [v for k, v in zip(runs, vals) if not k.startswith('pascal') and k.endswith('/5shot')]
        print(f'{name:24s}' + ''.join(f'{v:>13.2f}' for v in vals) +
              f'{np.nanmean(t1) if t1 else float("nan"):>9.2f}{np.nanmean(t5) if t5 else float("nan"):>9.2f}')
    print('\n=== mIoU (class-accumulated). Every row: mask SHAPE from the a10 query-graph candidates (xfer). glob vote = '
          'current best; PRIMARY = cls em_band (declared before the run). (O) = uses the query mask')
    print(hdr)
    for tag in ('vote', 'em', 'em_band', 'bbe', 'bbe_band', 'osize', 'oracle'):
        for v_ in ('glob', 'cls'):
            nm = f'{v_} {tag}' + (' (O)' if tag in ('osize', 'oracle') else '') + \
                 ('  <- current best' if (v_, tag) == ('glob', 'vote') else '') + ('  <- PRIMARY' if (v_, tag) == ('cls', 'em_band') else '')
            line(nm, [miou_from(dump[k], f'{v_}_{tag}') for k in runs])
    print('\n=== SIZE ESTIMATE vs TRUE token fraction: median |log2(est/true)| (lower = better) | Spearman(est, true)')
    print(hdr)
    for v_ in ('glob', 'cls'):
        for est in ('vote', 'em', 'bbe'):
            err, rho = [], []
            for k in runs:
                e = np.array([x[f'{v_}_pi_{est}'] for x in dump[k]], float)
                t = np.array([x['true_tok'] for x in dump[k]], float)
                m = np.isfinite(e) & (t > 0)
                err.append(float(np.median(np.abs(np.log2(np.maximum(e[m], 1e-4) / np.maximum(t[m], 1e-4))))) if m.any() else float('nan'))
                rho.append(spearman(e[m], t[m]) if m.sum() > 4 and np.std(e[m]) > 0 else float('nan'))
            line(f'{v_} {est} |log2 err|', err)
            line(f'{v_} {est} spearman', rho)
    print('\n=== DIRECTION [L]: median cos(d_s, d_q) | token AUC of the v3 score')
    print(hdr)
    for met in ('cos_dir', 'auc'):
        for v_ in ('glob', 'cls'):
            line(f'{v_} {met}', [float(np.nanmedian([e[f'{v_}_{met}'] for e in dump[k]])) for k in runs])
    print('  RePRI (Boudiaf 2021): size estimates within about -10%..+30% (|log2| <= ~0.15..0.38) keep most of the oracle gain.')



def proc_wpro(Zs, Zq, ys, G, vm, cfg):
    xs, xq, V, ia, ib = G['xs'], G['xq'], G['V'], G['ia'], G['ib']
    if ia.numel() < 3:
        return _apply(Zs, xs, V, G['R'])
    vm = vm.reshape(-1).float()
    t = otsu(vm)
    pq = torch.sigmoid((vm[ib] - t) / (cfg.wpro_temp * vm.std().clamp(min=1e-6)))
    yi = (ys[ia] >= 0.5).float()
    w = yi * pq + (1 - yi) * (1 - pq)
    wf, wb = w * yi, w * (1 - yi)
    if wf.sum() > 0 and wb.sum() > 0:
        w = wf / wf.sum() + wb / wb.sum()
    sw = w.clamp(min=0).sqrt()[:, None]
    R = procrustes(xs[ia] * sw, xq[ib] * sw)
    return _apply(Zs, xs, V, R)



def quant_estimates(s_q, s_s, y_s):
    a, b = platt(s_s, y_s)
    pq = torch.sigmoid(a * s_q.double() + b)
    ps = torch.sigmoid(a * s_s.double() + b)
    yb = y_s >= 0.5
    cc = float((pq > 0.5).double().mean())
    tpr = float((ps[yb] > 0.5).double().mean()) if yb.any() else 1.0
    fpr = float((ps[~yb] > 0.5).double().mean()) if (~yb).any() else 0.0
    acc = (cc - fpr) / (tpr - fpr) if tpr - fpr > 0.05 else cc
    return {'pcc': float(pq.mean()), 'cc': cc, 'acc': acc}


def fied_size(U, v):
    v = v.reshape(-1).float()
    vc = v - v.mean()
    best, bc = None, -1.0
    for j in range(1, 6):
        e = U[:, j]
        c = float((e - e.mean()) @ vc / ((e - e.mean()).norm() * vc.norm()).clamp(min=EPS))
        if abs(c) > bc:
            bc, best = abs(c), e * (1 if c >= 0 else -1)
    return float((best > otsu(best)).float().mean())


def km_size(Zq, v, k, seed):
    C = spherical_kmeans(Zq, k, seed=seed)
    lab = (Zq @ C.t()).argmax(1)
    v = v.reshape(-1).float()
    t = otsu(v)
    fg = torch.zeros_like(v, dtype=torch.bool)
    for c in range(C.shape[0]):
        m = lab == c
        if m.any() and v[m].mean() > t:
            fg |= m
    return float(fg.float().mean())


def knn_kernel(Z, k):
    S = Z @ Z.t()
    Sh = S.clone().fill_diagonal_(-2)
    idx = Sh.topk(k, 1).indices
    M = torch.zeros_like(S, dtype=torch.bool).scatter_(1, idx, True)
    M = M | M.t()
    return torch.where(M, S, torch.zeros_like(S))


def spec_size(B, K):
    lc = B - B.mean(1, keepdim=True)
    q = ((lc @ K) * lc).sum(1) / (lc * lc).sum(1).clamp(min=EPS)
    return float(LEVELS[int(q.argmax())])


def gmm_size(x, iters=100):
    x = x.reshape(-1).double()
    t = otsu(x.float()).double()
    w = float((x > t).double().mean().clamp(0.01, 0.99))
    m1, m0 = x[x > t].mean() if (x > t).any() else x.max(), x[x <= t].mean() if (x <= t).any() else x.min()
    s1 = s0 = x.std().clamp(min=1e-6)
    for _ in range(iters):
        l1 = w * torch.exp(-0.5 * ((x - m1) / s1) ** 2) / s1
        l0 = (1 - w) * torch.exp(-0.5 * ((x - m0) / s0) ** 2) / s0
        r = l1 / (l1 + l0).clamp(min=1e-300)
        w = float(r.mean().clamp(1e-3, 1 - 1e-3))
        m1, m0 = (r * x).sum() / r.sum(), ((1 - r) * x).sum() / (1 - r).sum()
        s1 = ((r * (x - m1) ** 2).sum() / r.sum()).sqrt().clamp(min=1e-4)
        s0 = (((1 - r) * (x - m0) ** 2).sum() / (1 - r).sum()).sqrt().clamp(min=1e-4)
    if m1 < m0:
        w = 1 - w
    return min(max(w, 0.005), 0.9)



EST = ['vote', 'ncut', 'xknn', 'sfrac', 'em', 'pcc', 'cc', 'acc', 'bbe', 'xk', 'xk_cc', 'mnn',
       'spec5', 'spec10', 'otsu', 'otsu10', 'gmm', 'gmm10', 'fied', 'km2', 'km4']
QONLY = ['spec5', 'spec10', 'otsu', 'otsu10', 'gmm', 'gmm10', 'fied', 'km2', 'km4']


def _gm(*xs):
    return np.exp(np.mean([np.log(np.maximum(x, 1e-4)) for x in xs], 0))


def analyse_bank(dump, cfg):
    """vectorised offline scoring of every size rule. nearest = candidate whose area is nearest the estimate;
    band = v3 vote restricted to [0.9, 1.3] x estimate (nearest if empty)."""
    import itertools
    runs = list(dump)
    L = np.array(LEVELS)
    logL = np.log(L)
    tgt1 = [i for i, k in enumerate(runs) if not k.startswith('pascal') and k.endswith('/1shot')]
    tgt5 = [i for i, k in enumerate(runs) if not k.startswith('pascal') and k.endswith('/5shot')]
    hdr = f'{"":40s}' + ''.join(f'{k.replace("shot", ""):>11s}' for k in runs) + f'{"TGT 1":>8s}{"TGT 5":>8s}'
    D = {}
    for al in ('glob', 'wpro'):
        for k in runs:
            eps = dump[k]
            D[(al, k)] = {
                'cls': np.array([int(e['cls']) for e in eps]),
                'I': np.stack([e[f'{al}_I'] for e in eps]), 'U': np.stack([e[f'{al}_U'] for e in eps]),
                'tot': np.stack([e[f'{al}_tot'] for e in eps]),
                'E': {n: np.array([float(e[f'{al}_pi_{n}']) for e in eps]) for n in EST},
                'true': np.array([float(e['true_tok']) for e in eps])}

    def cmiou(d, idx):
        r = np.arange(len(idx))
        I, U = d['I'][r, idx], d['U'][r, idx]
        cl = d['cls']
        u = np.unique(cl)
        return 100 * float(np.mean([I[cl == c].sum() / max(U[cl == c].sum(), 1) for c in u]))

    def nearest(pi):
        pi = np.where(np.isfinite(pi), pi, np.nan)
        out = np.abs(logL[None] - np.log(np.maximum(np.nan_to_num(pi, nan=0.1), 1e-4))[:, None]).argmin(1)
        return out

    def band(d, pi):
        pi = np.nan_to_num(pi, nan=0.1)
        ok = (L[None] >= 0.9 * pi[:, None]) & (L[None] <= 1.3 * pi[:, None])
        t = np.where(ok, d['tot'], np.inf)
        idx = t.argmin(1)
        none = ~ok.any(1)
        idx[none] = nearest(pi[none])
        return idx

    def score(al, fn, mode):
        vals = []
        for k in runs:
            d = D[(al, k)]
            pi = fn(d['E'], int(k.split('/')[1][:-4]))
            idx = nearest(pi) if mode == 'nearest' else band(d, pi)
            vals.append(cmiou(d, idx))
        return vals

    def tg(vals):
        return float(np.mean([vals[i] for i in tgt1])), float(np.mean([vals[i] for i in tgt5]))

    def line(name, vals):
        t1, t5 = tg(vals)
        print(f'{name:40s}' + ''.join(f'{v:>11.2f}' for v in vals) + f'{t1:>8.2f}{t5:>8.2f}')
    for al in ('glob', 'wpro'):
        print(f'\n=== [{al}] SINGLE ESTIMATORS: mIoU (class-accumulated; shape = a10 xfer). glob vote = current best')
        print(hdr)
        line('vote (v3 index)', [cmiou(D[(al, k)], D[(al, k)]['tot'].argmin(1)) for k in runs])
        for mode in ('nearest', 'band'):
            for n in EST:
                if n == 'vote' and mode == 'nearest':
                    continue
                line(f'{mode} {n}' + (' [query-only]' if n in QONLY else ''), score(al, lambda E, K, n=n: E[n], mode))
        line('true size (O)', [cmiou(D[(al, k)], nearest(D[(al, k)]['true'])) for k in runs])
        line('best candidate (O)', [cmiou(D[(al, k)], (D[(al, k)]['I'] / np.maximum(D[(al, k)]['U'], 1)).argmax(1))
                                    for k in runs])
    # exhaustive combinations (glob), ranked: SELECTED ON THIS DATA -> must be confirmed on seed 1
    results = []
    for mode in ('nearest', 'band'):
        for a_, b_ in itertools.combinations(EST, 2):
            v = score('glob', lambda E, K, a_=a_, b_=b_: _gm(E[a_], E[b_]), mode)
            results.append((f'{mode} gm({a_},{b_})', v))
        for trip in itertools.combinations(EST, 3):
            v = score('glob', lambda E, K, t=trip: np.nanmedian(np.stack([E[x] for x in t]), 0), mode)
            results.append((f'{mode} med({",".join(trip)})', v))
        for n1 in EST:
            for n5 in EST:
                v = score('glob', lambda E, K, n1=n1, n5=n5: E[n1] if K == 1 else E[n5], mode)
                results.append((f'{mode} 1shot:{n1} / 5shot:{n5}', v))
    print(f'\n=== [glob] COMBINATIONS: {len(results)} rules searched (pairs: geometric mean; triples: median; per-shot '
          f'switch). TOP 15 by mean of TGT 1 and TGT 5. SELECTED ON THIS DATA: optimistic, confirm on seed 1')
    print(hdr)
    for name, v in sorted(results, key=lambda r: -sum(tg(r[1])))[:15]:
        line(name, v)
    print('--- TOP 8 by TGT 1 alone')
    for name, v in sorted(results, key=lambda r: -tg(r[1])[0])[:8]:
        line(name, v)
    print('--- TOP 8 by TGT 5 alone')
    for name, v in sorted(results, key=lambda r: -tg(r[1])[1])[:8]:
        line(name, v)
    print('\n=== [glob] SIZE ERROR median |log2(est/true)| (RePRI band ~0.15..0.38)')
    print(hdr)
    for n in EST:
        line(f'{n}' + (' [query-only]' if n in QONLY else ''),
             [float(np.nanmedian(np.abs(np.log2(np.maximum(D[('glob', k)]['E'][n], 1e-4) /
                                                 np.maximum(D[('glob', k)]['true'], 1e-4))))) for k in runs])
    print('--- Spearman(estimate, true size)')
    for n in EST:
        vals = []
        for k in runs:
            e, t = D[('glob', k)]['E'][n], D[('glob', k)]['true']
            m = np.isfinite(e)
            vals.append(spearman(e[m], t[m]) if m.sum() > 4 and np.std(e[m]) > 0 else float('nan'))
        line(n, vals)
    print('--- Spearman between estimators\' ERRORS, ISIC 1-shot (independent errors can cancel in a combination)')
    k = 'isic/1shot' if 'isic/1shot' in runs else runs[0]
    errs = {n: np.log2(np.maximum(D[('glob', k)]['E'][n], 1e-4) / np.maximum(D[('glob', k)]['true'], 1e-4)) for n in EST}
    print(f'{"":10s}' + ''.join(f'{n:>8s}' for n in EST))
    for n in EST:
        print(f'{n:10s}' + ''.join(f'{(spearman(errs[n], errs[m]) if np.std(errs[n]) > 0 and np.std(errs[m]) > 0 else float("nan")):>8.2f}'
                                   for m in EST))
    print('\n=== DIRECTION [L]: median cos(d_s, d_q) | token AUC of the v3 score')
    print(hdr)
    for met in ('cos_dir', 'auc'):
        for al in ('glob', 'wpro'):
            line(f'{al} {met}', [float(np.nanmedian([e[f'{al}_{met}'] for e in dump[k]])) for k in runs])
    print('  50 episodes per run, seed 0. Combination rankings are selected on these episodes: fix one rule, confirm on seed 1.')


TARGETS = ['fss', 'deepglobe', 'isic', 'lung']
TNAME = {'fss': 'FSS-1000', 'deepglobe': 'DeepGlobe', 'isic': 'ISIC', 'lung': 'ChestXray', 'pascal': 'Pascal'}
VARIANTS = ['glob', 'wpro', 'fix1', 'fix2', 'fix3', 'fix4', 'fix5', 'fixall', 'bay', 'bayu', 'glob_fill', 'bayu_fill', 'raw_last', 'raw_hyper', 'raw_nn',
            'bayu_nr', 'bayu_nr_fill', 'bayu_3j', 'bayu_3j_fill', 'bayu_seg', 'bayu_seg_fill',
            'bayu_segsize', 'bayu_segsize_fill', 'bayu_seg128', 'bayu_seg128_fill', 'bayu_segvote', 'bayu_segvote_fill',
            'bayu_dir', 'bayu_dir_fill', 'bayu_rs', 'bayu_rs_fill', 'bayu_rsd', 'bayu_rsd_fill',
            'bayu_qo', 'bayu_qo_fill', 'bayu_ps', 'bayu_ps_fill', 'bayu_ml', 'bayu_ml_fill',
            'bayu_L6', 'bayu_L6_fill', 'bayu_L12', 'bayu_L12_fill', 'bayu_mlsoft', 'bayu_mlsoft_fill',
            'bayu_sp', 'bayu_sp_fill', 'bayu_loo', 'bayu_loo_fill', 'bayu_loosp', 'bayu_loosp_fill',
            'bayu_rr3', 'bayu_rr3_fill', 'bayu_rrb', 'bayu_rrb_fill', 'bayu_aem', 'bayu_aem_fill',
            'bayu_aem1', 'bayu_aem1_fill', 'bayu_aem4', 'bayu_aem4_fill', 'bayu_aemc', 'bayu_aemc_fill',
            'bayu_aemb', 'bayu_aemb_fill', 'bayu_aemw', 'bayu_aemw_fill', 'bayu_aemr', 'bayu_aemr_fill',
            'bayu_aemorc', 'bayu_aemorc_fill', 'bayu_pd', 'bayu_pd_fill',
            'bayu_aemm', 'bayu_aemm_fill', 'bayu_aemq', 'bayu_aemq_fill', 'bayu_mlaem', 'bayu_mlaem_fill',
            'bayu_mode', 'bayu_mode_fill', 'bayu_modes', 'bayu_modes_fill', 'bayu_aemmode', 'bayu_aemmode_fill',
            'bayu_aemx0', 'bayu_aemx0_fill', 'bayu_aemlin', 'bayu_aemlin_fill',
            'bayu_aems', 'bayu_aems_fill', 'bayu_aemlins', 'bayu_aemlins_fill',
            'bayu_lcut', 'bayu_lcut_fill', 'bayu_kprior', 'bayu_kprior_fill', 'bayu_lk', 'bayu_lk_fill']
SP_ITERS = 2
AEM_ITERS = 2
PS_MIN = 10       # bayu_aems / bayu_aemlins: fewest kept pairs for a support image to get its own map (fixed a priori)


MODE_PROM = 0.03   # a mode = local maximum of the normalised judge weight over size with prominence >= 0.03
MODE_RING = 3      # boundary ring width in pixels at 112 x 112 (scaled to the image)


def _ring_drop(Gf, mask, H, W):
    """score drop across a mask's boundary: mean of Gf in a thin ring inside minus a thin ring outside, over Gf's
    standard deviation. Within-image evidence only."""
    r = max(1, int(round(MODE_RING * max(H, W) / 112)))
    m = mask.float()[None, None]
    dil = F.max_pool2d(m, 2 * r + 1, stride=1, padding=r)[0, 0] > 0.5
    ero = -F.max_pool2d(-m, 2 * r + 1, stride=1, padding=r)[0, 0] > 0.5
    inn, out = mask & ~ero, dil & ~mask
    if int(inn.sum()) == 0 or int(out.sum()) == 0:
        return -9.0
    return float((Gf[inn].mean() - Gf[out].mean()) / Gf.std().clamp(min=1e-9))


def mode_cut(v10, Gf, fr, wa, wb, rule, H, W):
    """bayu's size, chosen between the modes of its judge weight instead of averaged across them. Modes: peaks of
    the normalised weight over the 40 candidate sizes; each mode's size = bayu's consensus inside its basin.
      'ncut'  the mode holding most of the normalised-cut judge's weight (within-image evidence)
      'ncut+' the normalised-cut mode if it also has the sharper boundary than the support-kNN mode; otherwise the
              mode with the most combined weight"""
    from scipy.signal import find_peaks
    w = wa + wb
    wn = w / w.sum()
    pk, _ = find_peaks(np.r_[0, wn, 0], prominence=MODE_PROM)
    pk = pk - 1
    if len(pk) == 0:
        pk = np.array([int(np.argmax(wn))])
    edges = [0] + [int(pk[i] + np.argmin(wn[pk[i]:pk[i + 1] + 1])) for i in range(len(pk) - 1)] + [len(wn)]
    C = []
    for i in range(len(pk)):
        a, b = edges[i], edges[i + 1]
        f = float(bay_size(fr[a:b], w[a:b]))
        t = torch.quantile(v10, float(np.clip(1 - f, 0, 1)))
        C.append(dict(t=t, na=wa[a:b].sum() / wa.sum(), nb=wb[a:b].sum() / max(wb.sum(), 1e-12), m=Gf > t))
    ca = max(C, key=lambda c: c['na'])
    if rule == 'ncut':
        return ca['t']
    cb = max(C, key=lambda c: c['nb'])
    if ca is cb or _ring_drop(Gf, ca['m'], H, W) >= _ring_drop(Gf, cb['m'], H, W):
        return ca['t']
    return max(C, key=lambda c: c['na'] + c['nb'])['t']


def cut_labels(v10, f):
    """query tokens inside bayu's cut: the top round(f * N) of the smoothed score"""
    k = max(1, min(v10.numel() - 1, int(round(f * v10.numel()))))
    lab = torch.zeros(v10.numel(), dtype=torch.bool, device=v10.device)
    lab[torch.argsort(v10, descending=True)[:k]] = True
    return lab
# arm -> (rounds, pair rule). 'hard': keep pairs whose two ends agree with the cut; 'conf': same, query end far from the
# cut; 'bal': same, equal fg / bg pair counts (most confident kept); 'soft': all pairs, weighted by agreement
# probability; 'rematch': mutual NN re-matched inside the predicted classes; 'oracle': TRUE query labels (diagnostic).
AEM_ARMS = {'bayu_aem': (AEM_ITERS, 'hard'), 'bayu_aem1': (1, 'hard'), 'bayu_aem4': (4, 'hard'),
            'bayu_aemc': (2, 'conf'), 'bayu_aemb': (2, 'bal'), 'bayu_aemw': (2, 'soft'),
            'bayu_aemr': (2, 'rematch'), 'bayu_aemorc': (2, 'oracle'),
            'bayu_aemm': (2, 'marg'), 'bayu_aemq': (2, 'margw')}
SIZE_DUMP = None   # size dump (round 21): a list -> one record per episode for bayu_aemlins, else off
HC_GROUPS = None   # round 23 (--hc): hypercolumn of block GROUPS, e.g. [[1,2,3,4],[5,6,7,8],[9,10,11,12]];
                   # each block unit-normalised, averaged within its group, renormalised, groups concatenated
FEAT_DUMP = None   # feature dump (round 24): a list -> aligned support / query tokens per episode, else off
FEAT_PCA = 128     # feature dump: PCA dimensions (per episode, joint support + query)
BLOCK_DUMP = None  # per-block dump (round 23): a list -> one record per episode, else off
DUMP_NOW = [False] # set only around the method arm's own run_bay calls
LAST_BAY = {}      # the last run_bay call's size evidence (filled only while SIZE_DUMP is a list)
PAIR_DUMP = []   # bayu_pd: one record per episode (see pair_record)


@torch.no_grad()
def pair_record(z, Zq, Zs, ys, G, v10, f, mq, size, n_shot):
    """everything needed to design and score a pair rule offline. Pairs = the mutual-NN pairs Procrustes is fitted on.
    Per pair: indices, cosine, ratio-test gaps on both sides, whether the same pair is also a mutual NN in each single
    layer, the query end's rank under bayu's smoothed score (cut = rank < k), labels (support; TRUE query, to measure),
    and the 32-d PCA coordinates of both ends. Per episode: support class means in PCA space, bayu's rotation, and on a
    half-resolution grid of query tokens the terms that give the prototype score for ANY rotation R:
        score(R) = base + ((mf - mb) @ R) . zV        (exact up to the per-token renormalisation in _apply)"""
    f16 = lambda t: t.detach().float().cpu().numpy().astype(np.float16)
    ia, ib = G['ia'], G['ib']
    N = Zq.shape[0]
    ysb = ys >= 0.5
    yq = down_mask(mq[None].float(), size).reshape(-1) >= 0.5
    sim = (Zs[ia] * Zq[ib]).sum(1)
    tq = (Zq[ib] @ Zs.t()).topk(2, dim=1).values
    ts = (Zs[ia] @ Zq.t()).topk(2, dim=1).values
    C = z.shape[1] // 3
    inl = []
    for l in range(3):
        zl = F.normalize(z[:, l * C:(l + 1) * C], dim=1)
        Zql, Zsl = tok(zl[:1]), tok(zl[1:])
        a_l, b_l = mutual_nn_pairs(Zsl, Zql)
        keys = a_l.long() * N + b_l.long()
        inl.append(torch.isin(ia.long() * N + ib.long(), keys))
    order = torch.argsort(v10, descending=True)
    rank = torch.empty_like(order)
    rank[order] = torch.arange(N, device=order.device)
    h, w = int(size[0]), int(size[1])
    gy, gx = torch.meshgrid(torch.arange(0, h, 2, device=Zq.device), torch.arange(0, w, 2, device=Zq.device), indexing='ij')
    sub = (gy * w + gx).reshape(-1)
    mf, mb = G['xs'][ysb].mean(0), G['xs'][~ysb].mean(0)
    pf, pb = protos_flat(Zs, ys)
    zV = Zq[sub] @ G['V']
    base = Zq[sub] @ (pf - pb) - zV @ (mf - mb)
    return dict(ia=ia.cpu().numpy().astype(np.int32), ib=ib.cpu().numpy().astype(np.int32), sim=f16(sim),
                gap_q=f16(tq[:, 0] - tq[:, 1]), gap_s=f16(ts[:, 0] - ts[:, 1]),
                in_l6=inl[0].cpu().numpy(), in_l9=inl[1].cpu().numpy(), in_l12=inl[2].cpu().numpy(),
                rank_q=rank[ib].cpu().numpy().astype(np.int32), k=int(round(f * N)), N=N, h=h, w=w, n_shot=n_shot,
                ys_p=ysb[ia].cpu().numpy(), yq_p=yq[ib].cpu().numpy(), xs_p=f16(G['xs'][ia]), xq_p=f16(G['xq'][ib]),
                mf=f16(mf), mb=f16(mb), R0=f16(G['R']), zV=f16(zV), base=f16(base), gt_sub=yq[sub].cpu().numpy(),
                v10_sub=f16(v10[sub]), f=float(f), sub_rank=rank[sub].cpu().numpy().astype(np.int32))


GT_Q = {}   # the driver may put the query mask here for DIAGNOSTICS ONLY (purity, AUC, the oracle arm)


def tok_auc(s, y):
    s, y = s.float(), y.bool()
    p, n = int(y.sum()), int((~y).sum())
    if p == 0 or n == 0:
        return float('nan')
    r = torch.empty_like(s)
    r[torch.argsort(s)] = torch.arange(1, s.numel() + 1, device=s.device, dtype=s.dtype)
    return float((r[y].sum() - p * (p + 1) / 2) / (p * n))
SP_STATE = {}


@torch.no_grad()
def loo_ratio(Zq_, Zs_, ys_, yq_, cfg, seed):
    """bayu on a support image treated as the query (token level, same steps as run_bay with union=True), compared
    with that support's TRUE mask: returns best size / bayu size, or None if the mask is empty or full."""
    yq = yq_ >= 0.5
    if int(yq.sum()) == 0 or int(yq.sum()) == yq.numel():
        return None
    Wq_, _, _ = build_graph(Zq_, 'pmi', cfg.ncut_k, cfg.tau)
    mu_, U_ = query_eig(Wq_)
    Zs2, _ = proc_glob(Zs_, Zq_, cfg, seed)
    plain = Zq_ @ Zs2.t()
    d_m, _ = m_direction(Zq_, Zs2, ys_, plain, cfg)
    a_q, Ns, yh = knn_from_sim(plain, ys_, cfg.xknn_k)
    v = fused_scores(Zq_, Zs2, ys_, d_m, plain, cfg, seed)['dir+pix'].reshape(-1).float()
    v10 = U_ @ ((U_.t() @ v) / (1 + cfg.alpha * (1 - mu_)))
    _, B = level_sets(v, LEVELS)
    _, B10 = level_sets(v10, LEVELS)
    hw = Zq_.shape[0]
    g = 1.0 - float(np.prod([1.0 - float(((a <= 0.1) | (a >= 0.9)).float().mean()) for a in
                             (knn_from_sim(plain[:, j * hw:(j + 1) * hw], ys_[j * hw:(j + 1) * hw], cfg.xknn_k)[0]
                              for j in range(Zs2.shape[0] // hw))]))
    w = (torch.exp(-ranks(crit_ncut(B, Wq_)) / 2) + g * torch.exp(-ranks(crit_xknn(B, a_q, Ns, yh)) / 2)).cpu().numpy()
    f = bay_size(B10.float().mean(1).cpu().numpy(), w)
    inter = (B10.bool() & yq[None]).sum(1).float()
    union = (B10.bool() | yq[None]).sum(1).float()
    fb = float(B10.float().mean(1)[int(torch.argmax(inter / union.clamp(min=1)))])
    return fb / max(f, 1e-6)


@torch.no_grad()
def readout_agreement(Zq, Zs2, ys, v10, Gf, size, cfg, seed, R=112):
    """for each of bayu's 40 candidates (Gf thresholded at v10's LEVELS quantiles): mean over six readouts of the
    best IoU with that readout's own 40-size mask family (all at RxR)."""
    ysb = ys >= 0.5
    plain = Zq @ Zs2.t()
    pf, pb = protos_flat(Zs2, ys)
    dm, _ = m_direction(Zq, Zs2, ys, plain, cfg)
    sc = {'dir': Zq @ dm, 'proto': Zq @ pf - Zq @ pb}
    Mf, Mb = {'glob': Zq @ pf}, {'glob': Zq @ pb}
    if ysb.sum() >= 9 and (~ysb).sum() >= 18:
        Cf_ = spherical_kmeans(Zs2[ysb], 9, seed=seed)
        Cb_ = spherical_kmeans(Zs2[~ysb], 18, seed=seed + 1)
        Mf['reg'], Mb['reg'] = (Zq @ Cf_.t()).max(1).values, (Zq @ Cb_.t()).max(1).values
    else:
        Mf['reg'], Mb['reg'] = Mf['glob'], Mb['glob']
    Mf['pix'], Mb['pix'] = masked_max(plain, ysb), masked_max(plain, ~ysb)
    sc['reg'] = Mf['reg'] - Mb['reg']
    sc['pix'] = Mf['pix'] - Mb['pix']
    om = []
    for m_ in ('glob', 'reg', 'pix'):
        P = Mf[m_] > Mb[m_]
        om.append(float(Mf[m_][P].mean() - Mf[m_][~P].mean()) if P.any() and (~P).any() else 0.0)
    om = torch.softmax(torch.tensor(om), 0).tolist()
    sc['hpm'] = sum(o_ * (Mf[m_] - Mb[m_]) for o_, m_ in zip(om, ('glob', 'reg', 'pix')))
    rq = plain.topk(min(10, plain.shape[1]), 1).values.mean(1, keepdim=True)
    rs = plain.topk(min(10, plain.shape[0]), 0).values.mean(0, keepdim=True)
    cs = 2 * plain - rq - rs
    sc['csls'] = masked_topk_mean(cs, ysb, 5) - masked_topk_mean(cs, ~ysb, 5)
    q = torch.tensor([1 - f for f in LEVELS], device=v10.device, dtype=torch.float32)
    G = F.adaptive_avg_pool2d(Gf.float()[None, None], (R, R))[0, 0]
    C = (G.reshape(1, -1) > torch.quantile(v10.float(), q)[:, None]).float()
    ag = torch.zeros(len(LEVELS), device=v10.device)
    for s_ in sc.values():
        u = F.interpolate(s_.float().reshape(1, 1, *size), (R, R), mode='bilinear', align_corners=True).reshape(-1)
        Rm = (u[None] > torch.quantile(u, q)[:, None]).float()
        inter = C @ Rm.t()
        uni = C.sum(1)[:, None] + Rm.sum(1)[None] - inter
        ag += (inter / uni.clamp(min=1)).max(1).values
    return (ag / len(sc)).cpu().numpy()


DIAG = {}   # per-episode diagnostics of the last predict() call (read and cleared by the screen driver)
POST_ON = [False]   # SAM3 step (model/sam3_lead.py): when on, predict() keeps the size posterior of bayu_aemlins
POST = {}           # that posterior for the last episode: guided score Gf, smoothed score v10, level shares fr, weights w
RAW_VARIANTS = ['raw_last', 'raw_hyper', 'raw_nn']   # baselines: the frozen backbone with NO method on top
FIXES = {'fix1': {'align'}, 'fix2': {'judge'}, 'fix3': {'pershot'}, 'fix4': {'ncutraw'}, 'fix5': {'levels'},
         'fixall': {'align', 'judge', 'pershot', 'ncutraw', 'levels'}}
LEVELS98 = list(np.geomspace(0.005, 0.98, 40))
BAY_GRID = np.geomspace(0.005, 0.95, 200)


def bay_size(fracs, w):
    """consensus size: the f in BAY_GRID that best agrees (ratio min/max) with the candidate sizes, weighted."""
    a = np.asarray(fracs, float)
    w = np.asarray(w, float) / np.sum(w)
    return float(BAY_GRID[int(np.argmax([(w * np.minimum(f, a) / np.maximum(f, a)).sum() for f in BAY_GRID]))])


def fill_holes(mask, max_frac):
    """fill background holes inside the predicted mask: background components (4-connected) that do not touch the
    image border and cover at most max_frac of the image. Chosen on Pascal (token-level screen: max_frac 0.05)."""
    from scipy import ndimage
    m = mask.cpu().numpy().astype(bool)
    bg, n = ndimage.label(~m)
    if n == 0:
        return mask
    sz = np.bincount(bg.ravel())
    border = np.unique(np.concatenate([bg[0], bg[-1], bg[:, 0], bg[:, -1]]))
    hole = np.zeros(n + 1, dtype=bool)
    hole[1:] = sz[1:] <= max_frac * m.size
    hole[border] = False
    hole[0] = False
    return torch.from_numpy(m | hole[bg]).to(mask.device)


def proc_pershot(Zs, Zq, cfg, seed):
    """fix3: each support image gets its own Procrustes to the query (its own PCA-32 on equal token counts)."""
    hw = Zq.shape[0]
    n = Zs.shape[0] // hw
    return torch.cat([proc_glob(Zs[j * hw:(j + 1) * hw], Zq, cfg, seed + 7919 * j)[0] for j in range(n)])


@torch.no_grad()
def raw_proto_mask(z, ms, H, W):
    """the plain training-free baseline: masked-average fg / bg prototypes from the support (PANet-style, nothing
    learned, no alignment, no graph, no size rule); each query token takes the nearer prototype by cosine, the score
    cos(fg) - cos(bg) is upsampled bilinearly to the image and cut at 0."""
    size = z.shape[-2:]
    Zq, Zs = tok(z[:1]), tok(z[1:])
    pf, pb = protos_flat(Zs, down_mask(ms, size).reshape(-1))
    return upsample((Zq @ pf - Zq @ pb).reshape(size), (H, W)) > 0


@torch.no_grad()
def raw_predict(net, x, ms, H, W, cfg, z_big=None):
    """baselines without the method, only those listed in cfg.variants:
      raw_last   last block (ViT-B block 12 / ResNet layer4) at the backbone's native input (DINOv2 392px -> 28x28),
                 two support prototypes, nearer prototype wins -- 'the frozen backbone alone'
      raw_hyper  the method's own features (hypercolumn 6/9/12 at 784px -> 56x56), same two-prototype read-out
                 -- isolates what the method adds beyond its features
      raw_nn     the method's features, nearest support token: max cos to support fg minus max cos to support bg > 0"""
    out = {}
    if 'raw_last' in cfg.variants:
        S0 = net_input_size(net)
        xs = F.interpolate(x, (S0, S0), mode='bilinear', align_corners=False)
        out['raw_last'] = raw_proto_mask(F.normalize(net(xs)['late'].float(), dim=1), ms, H, W)
    if 'raw_hyper' in cfg.variants or 'raw_nn' in cfg.variants:
        z = z_big if z_big is not None else concat_features(net, x, 'big', cfg.scale)
        if 'raw_hyper' in cfg.variants:
            out['raw_hyper'] = raw_proto_mask(z, ms, H, W)
        if 'raw_nn' in cfg.variants:
            size = z.shape[-2:]
            Zq, Zs = tok(z[:1]), tok(z[1:])
            fg = down_mask(ms, size).reshape(-1) >= 0.5
            sim = Zq @ Zs.t()
            out['raw_nn'] = upsample((masked_max(sim, fg) - masked_max(sim, ~fg)).reshape(size), (H, W)) > 0
    return out


def predict(net, x, ms, H, W, cfg, ep_seed):
    """locked method -> {variant: bool mask [H,W]}"""
    if getattr(cfg, 'raw_only', False):
        return raw_predict(net, x, ms, H, W, cfg)
    rgb_mean = torch.tensor([0.485, 0.456, 0.406], device=x.device)[:, None, None]
    rgb_std = torch.tensor([0.229, 0.224, 0.225], device=x.device)[:, None, None]
    grey = (x[0] * rgb_std + rgb_mean).clamp(0, 1).mean(0)
    if MATCH_TAPS:
        z_graph, z = split_features(net, x, cfg.scale)
    else:
        z = concat_features(net, x, 'big', cfg.scale)
        z_graph = z
    size = z.shape[-2:]
    Zq, Zs = tok(z[:1]), tok(z[1:])
    ys = down_mask(ms, size).reshape(-1)
    ys_all = ys
    ys_area = down_mask_area(ms, size).reshape(-1)
    Wq, Wq_raw, _ = build_graph(tok(z_graph[:1]), 'pmi', cfg.ncut_k, cfg.tau)   # query graph: default taps
    mu, U = query_eig(Wq)

    seg_cache = {}

    def segments(k):
        """query tokens -> segment index: spherical k-means on the query's own features (k centroids). The
        dynamics probe found the query's own structure near perfect (kNN on its own mask: AUC >= 98.5 in every
        domain) while support -> query transfer is noisy per token (DeepGlobe 67.6, Pascal 88.7)."""
        if k not in seg_cache:
            C = spherical_kmeans(Zq, k, seed=ep_seed)
            seg_cache[k] = (Zq @ C.t()).argmax(1)
        return seg_cache[k]

    def seg_mix(v, src=None, k=None):
        """each token's score mixed with the mean of `src` (default: the score itself) over its query segment, both
        z-scored: the support's evidence is pooled over a whole query segment instead of read token by token."""
        lab = segments(k or cfg.seg_k)
        src = v if src is None else src.float()
        n = int(lab.max()) + 1
        mean = torch.zeros(n, device=v.device).index_add_(0, lab, src) / torch.bincount(lab, minlength=n).clamp(min=1)
        return (1 - cfg.seg_mix) * zs(v) + cfg.seg_mix * zs(mean[lab])

    def judge_bank(B, B10, v10, a_q, Ns, yh, Zs2, ys_):
        """size dump (round 22): every judge formulation, evaluated on the same 40 candidates, higher = better.
        B = level sets of the raw score (what bayu judges), B10 = level sets of the smoothed score (what is cut)."""
        c = lambda t: t.float().cpu().numpy().astype(np.float32)
        ap = prior_correct(a_q, yh)
        J = {}
        for tag, BB in (('raw', B), ('sm', B10)):
            J[f'ncut_{tag}'] = c(crit_ncut(BB, Wq))                  # current (Sinkhorn graph, equal degrees)
            J[f'ncutdeg_{tag}'] = c(crit_ncut(BB, Wq_raw))           # true degrees
            J[f'cond_{tag}'] = c(crit_cond(BB, Wq_raw))              # conductance
            J[f'modul_{tag}'] = c(crit_modularity(BB, Wq_raw))       # Newman modularity
            J[f'assoc_{tag}'] = c(crit_assoc(BB, Wq_raw))            # one-sided association
            J[f'knn_{tag}'] = c(crit_xknn(BB, a_q, Ns, yh))          # current support-kNN
            J[f'knnp_{tag}'] = c(crit_xknn(BB, ap, Ns, yh))          # prior-corrected votes
            qs, ss = crit_xknn_parts(BB, a_q, Ns, yh)
            qp, _ = crit_xknn_parts(BB, ap, Ns, yh)
            J[f'knnq_{tag}'], J[f'knns_{tag}'], J[f'knnpq_{tag}'] = c(qs), c(ss), c(qp)
            J[f'cyc_{tag}'] = c(cycle_scores(Zq, Zs2, ys_, BB, ms.shape[0]))   # query candidate -> segment support
        for a_ in (0.05, 0.15, 0.3):
            J[f'lcut{int(a_ * 100):02d}'] = c(crit_lcut(v10, Wq_raw, LEVELS, a_))
        return J

    def run_bay(Zs2, union=False, raw_ncut=False, judges3=False, seg=None, reseed=0, nopix=False, qo=False, ysx=None,
                vin=None, ret=False, fscale=1.0, mode_rule=None, lcut=False, kprior=False):
        """seg: None, or {'k': segments, 'src': 'v' (pool the score) | 'aq' (pool the support kNN vote),
        'size_only': True -> the pooled score decides only the SIZE; the shape is cut from the original score}."""
        """glob's score and candidates; the size is bay's consensus, the cut a threshold on v10.
        union: cross-kNN weighted by g = 1 - prod_i (1 - decisiveness of support image i) (bayu)."""
        ys = ys_all if ysx is None else ysx                 # ysx: labels of a subset of the supports (per-support runs)
        plain = Zq @ Zs2.t()
        d_m, _ = m_direction(Zq, Zs2, ys, plain, cfg)
        a_q, Ns, yh = knn_from_sim(plain, ys, cfg.xknn_k)
        v = fused_scores(Zq, Zs2, ys, d_m, plain, cfg, ep_seed)['dir+pix'].reshape(-1).float()
        sm = lambda s: U @ ((U.t() @ s) / (1 + cfg.alpha * (1 - mu)))
        # trace probe (seed 0, 100 episodes): the top / bottom tokens of the smoothed score are purer seeds than the
        # mutual-NN seeds in every domain (fg purity DG 55.6 -> 63.8, ISIC 73.6 -> 93.6, Pascal 65.2 -> 78.2), and
        # once the direction is right the pixel term costs a lot (true seed labels: DG 76.6 without it vs 62.8 with).
        d_cur = d_m
        if reseed:
            fq0, bq0 = query_seeds(Zq, Zs2, ys, plain, cfg)
            nf, nb = max(int(fq0.sum()), 1), max(int(bq0.sum()), 1)
            pf_s, pb_s = protos_flat(Zs2, ys)
            for _ in range(reseed):
                o = torch.argsort(sm(v))
                fgr = torch.zeros_like(fq0)
                bgr = torch.zeros_like(bq0)
                fgr[o[-nf:]] = True
                bgr[o[:nb]] = True
                d_cur = dir_from_seeds(Zq, fgr, bgr, pf_s, pb_s)
                v = fused_scores(Zq, Zs2, ys, d_cur, plain, cfg, ep_seed)['dir+pix'].reshape(-1).float()
        if nopix:
            v = (Zq @ d_cur).float()
        if vin is not None:                                 # an externally built score (self-prototype arm)
            v = vin.float()
        v_size = v
        if seg is not None:
            v_size = seg_mix(v, a_q if seg.get('src') == 'aq' else None, seg.get('k'))
            if not seg.get('size_only'):
                v = v_size
        v10 = sm(v)
        v10s = v10 if v_size is v else sm(v_size)
        _, B = level_sets(v_size, LEVELS)
        _, B10 = level_sets(v10s, LEVELS)
        fr = B10.float().mean(1)
        if qo:
            # query-only size evidence: level sets of the leading non-trivial eigenvectors of the query graph (its own
            # natural partitions; no support involved except to orient each one by its correlation with the score).
            # Same judges, one consensus over all candidates; the shape is still cut from v10.
            extra = []
            for k_ in range(1, 1 + cfg.qo_k):
                e = U[:, k_]
                if float(((e - e.mean()) * (v10 - v10.mean())).sum()) < 0:
                    e = -e
                extra.append(level_sets(e, LEVELS)[1])
            B = torch.cat([B] + extra)
            fr = torch.cat([fr] + [Be.mean(1) for Be in extra])
        rn = ranks(crit_lcut(v10, Wq_raw, LEVELS)) if lcut else ranks(crit_ncut(B, Wq_raw if raw_ncut else Wq))
        rx = ranks(crit_xknn(B, prior_correct(a_q, yh) if kprior else a_q, Ns, yh))
        rn2 = ranks(crit_ncut(B, Wq_raw)) if judges3 else None
        g = 1.0
        if union:
            hw = Zq.shape[0]
            g = 1.0 - float(np.prod([1.0 - float(((a <= 0.1) | (a >= 0.9)).float().mean()) for a in
                                     (knn_from_sim(plain[:, j * hw:(j + 1) * hw], ys[j * hw:(j + 1) * hw], cfg.xknn_k)[0]
                                      for j in range(Zs2.shape[0] // hw))]))
        w = torch.exp(-rn / 2) + g * torch.exp(-rx / 2)
        if judges3:
            w = w + torch.exp(-rn2 / 2)                     # both ncut judges: Sinkhorn graph and raw weights
        w = w.cpu().numpy()
        f = bay_size(fr.cpu().numpy(), w)
        f = float(np.clip(f * fscale, BAY_GRID[0], BAY_GRID[-1]))   # fscale: size correction (leave-one-out arm)
        t = torch.quantile(v10, float(np.clip(1 - f, 0, 1)))
        Gf = guided_filter(grey, upsample(v10.reshape(size), (H, W)), cfg.gf_r, cfg.gf_eps)
        if isinstance(SIZE_DUMP, list) and DUMP_NOW[0]:  # size dump: everything the size decision saw (no labels here)
            h16 = lambda q: q.detach().float().cpu().numpy().astype(np.float16)
            LAST_BAY.clear()
            LAST_BAY.update(v=h16(v), v10=h16(v10), a_q=h16(a_q), fr=fr.cpu().numpy().astype(np.float32),
                            cn=crit_ncut(B, Wq_raw if raw_ncut else Wq).float().cpu().numpy(),
                            cx=crit_xknn(B, a_q, Ns, yh).float().cpu().numpy(), rn=rn.float().cpu().numpy(),
                            rx=rx.float().cpu().numpy(), g=float(g), w=np.asarray(w, np.float32), f=float(f), t=float(t),
                            pi_s=float(yh.float().mean()), pi_each=[float(q_) for q_ in
                                yh.float().reshape(ms.shape[0], -1).mean(1)],
                            J=judge_bank(B, B10, v10, a_q, Ns, yh, Zs2, ys),
                            Gf100=h16(F.interpolate(Gf[None, None].float(), (100, 100), mode='area')[0, 0]),
                            grey100=h16(F.interpolate(grey[None, None].float(), (100, 100), mode='area')[0, 0]),
                            size=tuple(int(q) for q in size), HW=(int(H), int(W)), n_shot=int(ms.shape[0]))
        if mode_rule is not None:                       # bayu_mode / bayu_modes: choose between weight modes
            t = mode_cut(v10, Gf, fr.cpu().numpy(), torch.exp(-rn / 2).cpu().numpy(), (g * torch.exp(-rx / 2)).cpu().numpy(),
                         mode_rule, H, W)
        if ret == 'pool':                                  # SAM3 step: the size posterior this decision used
            return dict(m=Gf > t, v10=v10, fr=fr, w=w, f=float(f), g=float(g), Gf=Gf)
        if ret == 'cands':
            return Gf > t, v10, w, Gf
        if ret:
            return Gf > t, v, v10, f
        return Gf > t

    def run(Zs2, fx=frozenset()):
        y = ys_area if 'align' in fx else ys
        levels = LEVELS98 if 'levels' in fx else LEVELS
        plain = Zq @ Zs2.t()
        d_m, _ = m_direction(Zq, Zs2, y, plain, cfg)
        a_q, Ns, yh = knn_from_sim(plain, y, cfg.xknn_k)
        v = fused_scores(Zq, Zs2, y, d_m, plain, cfg, ep_seed)['dir+pix']
        coef = U.t() @ v.reshape(-1).float()
        v10 = U @ (coef / (1 + cfg.alpha * (1 - mu)))
        _, B = level_sets(v10 if 'judge' in fx else v, levels)
        tot = (ranks(crit_ncut(B, Wq_raw if 'ncutraw' in fx else Wq)) + ranks(crit_xknn(B, a_q, Ns, yh))) / 2
        iv = int(tot.argmin())
        _, B10 = level_sets(v10, levels)
        frac = float(B10[iv].float().mean())
        up = upsample_c if 'align' in fx else upsample
        Gf = guided_filter(grey, up(v10.reshape(size), (H, W)), cfg.gf_r, cfg.gf_eps).reshape(-1)
        k = max(1, int(round(frac * Gf.numel())))
        pred = torch.zeros_like(Gf, dtype=torch.bool)
        pred[torch.topk(Gf, k).indices] = True
        return pred.reshape(H, W), v10

    out = {}
    Zs_g, Gp = proc_glob(Zs, Zq, cfg, ep_seed)
    out['glob'], vm = run(Zs_g)
    if 'bay' in cfg.variants:
        out['bay'] = run_bay(Zs_g)
    if 'bayu' in cfg.variants or 'bayu_fill' in cfg.variants:
        out['bayu'] = run_bay(Zs_g, union=True)
    if 'bayu_fill' in cfg.variants:
        out['bayu_fill'] = fill_holes(out['bayu'], cfg.fill_frac)
    # bayu_nr: bayu with the ncut judge on the RAW kNN weights (true degrees). On the Sinkhorn graph every degree is 1,
    # so ncut becomes a ratio cut, which prefers balanced sizes; the dynamics probe found bayu's sizes compressed toward
    # the middle (log-size slope 0.27 DeepGlobe, 0.52 ISIC, 0.47 Pascal). Smoothing keeps the Sinkhorn graph.
    if 'bayu_nr' in cfg.variants or 'bayu_nr_fill' in cfg.variants:
        out['bayu_nr'] = run_bay(Zs_g, union=True, raw_ncut=True)
    if 'bayu_nr_fill' in cfg.variants:
        out['bayu_nr_fill'] = fill_holes(out['bayu_nr'], cfg.fill_frac)
    # bayu_3j: three judges, ncut on the Sinkhorn graph AND on the raw weights, plus cross-kNN (no new setting). Screen
    # (seed 0, 50 episodes): the raw-weight ncut alone helps ISIC (+2.65 / +1.88) but hurts DeepGlobe 1-shot (-2.45).
    if 'bayu_3j' in cfg.variants or 'bayu_3j_fill' in cfg.variants:
        out['bayu_3j'] = run_bay(Zs_g, union=True, judges3=True)
    if 'bayu_3j_fill' in cfg.variants:
        out['bayu_3j_fill'] = fill_holes(out['bayu_3j'], cfg.fill_frac)
    # bayu_seg: bayu on the score pooled over query segments (seg_k = 64, seg_mix = 0.5, fixed a priori).
    if 'bayu_seg' in cfg.variants or 'bayu_seg_fill' in cfg.variants:
        out['bayu_seg'] = run_bay(Zs_g, union=True, seg={'k': cfg.seg_k})
    if 'bayu_seg_fill' in cfg.variants:
        out['bayu_seg_fill'] = fill_holes(out['bayu_seg'], cfg.fill_frac)
    # Screen 2 (seed 0, 50 episodes): bayu_seg helped Pascal / ISIC (+3.56 / +2.50 1-shot) and cost FSS / Lung
    # (-2.58 / -0.55). Three ways to keep the gain without the cost:
    #   bayu_segsize  the pooled score decides only the SIZE; the shape is cut from the original (sharp) score
    #   bayu_seg128   finer segments (128): less blurring across object boundaries
    #   bayu_segvote  pool the support's kNN vote (share of a token's 10 support neighbours that are fg) per segment
    # bayu_qo: query-only candidates join bayu's consensus. bayu_ps (5-shot): bayu once per support image plus the
    # pooled bayu, combined by a vote weighted by each mask's agreement (mean IoU) with the others, so a misleading
    # support is outvoted (seed 1 structure probe: 24-26% of DeepGlobe 1-shot episodes are inverted by their support).
    if 'bayu_qo' in cfg.variants or 'bayu_qo_fill' in cfg.variants:
        out['bayu_qo'] = run_bay(Zs_g, union=True, qo=True)
    if 'bayu_qo_fill' in cfg.variants:
        out['bayu_qo_fill'] = fill_holes(out['bayu_qo'], cfg.fill_frac)
    if 'bayu_ps' in cfg.variants or 'bayu_ps_fill' in cfg.variants:
        pooled = out['bayu'] if 'bayu' in out else run_bay(Zs_g, union=True)
        hwq = Zq.shape[0]
        n_s = Zs_g.shape[0] // hwq
        if n_s == 1:
            out['bayu_ps'] = pooled
        else:
            masks = [run_bay(Zs_g[j * hwq:(j + 1) * hwq], union=True, ysx=ys_all[j * hwq:(j + 1) * hwq]) for j in range(n_s)]
            Mk = torch.stack(masks + [pooled]).float().reshape(n_s + 1, -1)
            inter = Mk @ Mk.t()
            area = Mk.sum(1)
            iou_m = inter / (area[:, None] + area[None] - inter).clamp(min=1)
            wts = (iou_m.sum(1) - 1) / n_s                       # mean IoU with the other masks
            out['bayu_ps'] = ((wts[:, None] * Mk).sum(0) / wts.sum().clamp(min=1e-8) > 0.5).reshape(pooled.shape)
    if 'bayu_ps_fill' in cfg.variants:
        out['bayu_ps_fill'] = fill_holes(out['bayu_ps'], cfg.fill_frac)
    # bayu_ml: the front end (Procrustes, seeds, direction, dir+pix score) run on block 6, block 12 and the hypercolumn
    # separately; all their candidates go to ONE bayu consensus with the SAME judges (ncut on the query graph,
    # cross-kNN on the hypercolumn), so masks from different layers compete on equal terms. The shape is cut from the
    # layer whose candidates carried most of the judges' weight. Dynamics probe (seed 0, 200 ep): blocks 6 and 12 fail
    # on different episodes (rank corr. Lung 0.24, Pascal 0.70, DG 0.76); best layer per episode: DG 67.5 -> 73.8,
    # Pascal 88.7 -> 93.2 support-prototype AUC; no fixed layer works (block 12: Lung 89.1).
    ML_ARMS = ('bayu_ml', 'bayu_L6', 'bayu_L12', 'bayu_mlsoft')
    if any(a_ in cfg.variants or a_ + '_fill' in cfg.variants for a_ in ML_ARMS + ('bayu_mlaem',)):
        S0 = net_input_size(net)
        xb = F.interpolate(x, (int(S0 * cfg.scale),) * 2, mode='bilinear', align_corners=False)
        lm = unit_maps(net(xb), ['early', 'late'], net.names)
        zl = {'L6': lm[net.names['early']], 'L12': lm[net.names['late']]}
        for k_ in zl:
            if zl[k_].shape[-2:] != size:
                zl[k_] = F.normalize(F.interpolate(zl[k_], size, mode='bilinear', align_corners=True), dim=1)
        sm_ = lambda s: U @ ((U.t() @ s) / (1 + cfg.alpha * (1 - mu)))
        scores, feats_l = {}, {}
        for name_, (Zq_l, (Zs2_l, G_l)) in (('hyper', (Zq, (Zs_g, Gp))),
                                            *[(k_, (tok(zl[k_][:1]), proc_glob(tok(zl[k_][1:]), tok(zl[k_][:1]), cfg, ep_seed)))
                                              for k_ in ('L6', 'L12')]):
            feats_l[name_] = (Zq_l, Zs2_l, G_l)
            pl = Zq_l @ Zs2_l.t()
            dl, _ = m_direction(Zq_l, Zs2_l, ys, pl, cfg)
            scores[name_] = fused_scores(Zq_l, Zs2_l, ys, dl, pl, cfg, ep_seed)['dir+pix'].reshape(-1).float()
        # one set of judges for every layer: ncut on the query graph, cross-kNN on the hypercolumn
        plain_h = Zq @ Zs_g.t()
        a_q, Ns, yh = knn_from_sim(plain_h, ys, cfg.xknn_k)
        hwq = Zq.shape[0]
        g = 1.0 - float(np.prod([1.0 - float(((a <= 0.1) | (a >= 0.9)).float().mean()) for a in
                                 (knn_from_sim(plain_h[:, j * hwq:(j + 1) * hwq], ys[j * hwq:(j + 1) * hwq], cfg.xknn_k)[0]
                                  for j in range(Zs_g.shape[0] // hwq))]))
        v10s, Bs, frs = {}, {}, {}
        for name_, vl in scores.items():
            v10s[name_] = sm_(vl)
            Bs[name_] = level_sets(vl, LEVELS)[1]
            frs[name_] = level_sets(v10s[name_], LEVELS)[1].float().mean(1)

        def ml_cut(layers, soft=False):
            """one bayu consensus over the candidates of `layers`; shape from the winning layer (or, soft, from the
            weight-share blend of the layers' z-scored smoothed scores)."""
            Ball = torch.cat([Bs[l_] for l_ in layers])
            frall = torch.cat([frs[l_] for l_ in layers])
            owner = np.concatenate([[i_] * Bs[l_].shape[0] for i_, l_ in enumerate(layers)])
            wv = (torch.exp(-ranks(crit_ncut(Ball, Wq)) / 2) + g * torch.exp(-ranks(crit_xknn(Ball, a_q, Ns, yh)) / 2)).cpu().numpy()
            f_ = bay_size(frall.cpu().numpy(), wv)
            share = np.array([wv[owner == i_].sum() for i_ in range(len(layers))])
            share = share / share.sum()
            if soft:
                vv = sum(float(share[i_]) * zs(v10s[l_]) for i_, l_ in enumerate(layers))
            else:
                vv = v10s[layers[int(np.argmax(share))]]
            Gf_ = guided_filter(grey, upsample(vv.reshape(size), (H, W)), cfg.gf_r, cfg.gf_eps)
            return Gf_ > torch.quantile(vv, float(np.clip(1 - f_, 0, 1))), share, f_

        three = ['hyper', 'L6', 'L12']
        m_, share, f_ml = ml_cut(three)
        out['bayu_ml'] = m_
        DIAG.update({f'ml_share_{l_}': float(s_) for l_, s_ in zip(three, share)})
        DIAG['ml_win'] = three[int(np.argmax(share))]
        DIAG['ml_frac'] = float(f_ml)
        out['bayu_mlsoft'] = ml_cut(three, soft=True)[0]
        single = {l_: ml_cut([l_]) for l_ in three}
        out['bayu_L6'] = single['L6'][0]
        out['bayu_L12'] = single['L12'][0]
        # label-free per-layer reliability signals (round 8), stored for an offline selection study:
        #   cyc / cycauc  CYCLE: the layer's own query mask -> query prototypes in that layer -> segment the SUPPORT
        #                 (aligned, cut at 0) -> IoU with the support mask (mean over shots) / token AUC on the support
        #   fit, mnn      Procrustes fit and mutual-NN rate of that layer's support -> query alignment
        #   agree         mean IoU of the layer's mask with the other two layers' masks
        #   bimod         bimodality of the layer's smoothed score (Otsu between-class share of variance)
        pm = {l_: single[l_][0].reshape(-1).float() for l_ in three}
        n_shot_ = Zs_g.shape[0] // hwq
        ysb_ = ys >= 0.5
        for l_ in three:
            Zq_l, Zs2_l, G_l = feats_l[l_]
            f_l = single[l_][2]
            tm = v10s[l_] > torch.quantile(v10s[l_], float(np.clip(1 - f_l, 0, 1)))
            if tm.any() and (~tm).any():
                d_c = F.normalize(Zq_l[tm].mean(0), dim=0) - F.normalize(Zq_l[~tm].mean(0), dim=0)
                su = Zs2_l @ d_c
                pr = (su > 0).reshape(n_shot_, -1)
                gtt = ysb_.reshape(n_shot_, -1)
                DIAG[f'cyc_{l_}'] = float(((pr & gtt).sum(1).float() / (pr | gtt).sum(1).float().clamp(min=1)).mean())
                DIAG[f'cycauc_{l_}'] = token_auc(su.float(), ysb_)
            else:
                DIAG[f'cyc_{l_}'], DIAG[f'cycauc_{l_}'] = 0.0, 0.5
            DIAG[f'fit_{l_}'] = float(G_l['fit'])
            DIAG[f'mnn_{l_}'] = float(G_l['mnn_rate'])
            others = [o_ for o_ in three if o_ != l_]
            DIAG[f'agree_{l_}'] = float(np.mean([float((pm[l_] * pm[o_]).sum() / ((pm[l_] + pm[o_]) > 0).float().sum().clamp(min=1))
                                                 for o_ in others]))
            DIAG[f'bimod_{l_}'] = float(bimodality(v10s[l_])[0])
            DIAG[f'frac_{l_}'] = float(f_l)
        for a_ in ML_ARMS:
            if a_ + '_fill' in cfg.variants:
                out[a_ + '_fill'] = fill_holes(out[a_], cfg.fill_frac)
        # ---- bayu_mlaem: alignment-EM inside bayu_ml. The hypercolumn runs alignment-EM exactly as bayu_aem (2 rounds,
        # pairs that agree with the cut); its final cut then cleans the pairs of block 6 and block 12 too (one Procrustes
        # refit each), and the pooled-layer size consensus of bayu_ml runs on the three re-aligned scores, with the
        # judges' support kNN taken from the re-aligned hypercolumn. Two passing pieces combined; nothing new tuned.
        if 'bayu_mlaem' in cfg.variants or 'bayu_mlaem_fill' in cfg.variants:
            ysb_ = ys >= 0.5
            _, _, v10_, f_ = run_bay(Zs_g, union=True, ret=True)
            Zs_h = Zs_g
            for _ in range(AEM_ITERS):
                yq_hat = cut_labels(v10_, f_)
                ok = ysb_[Gp['ia']] == yq_hat[Gp['ib']]
                if int(ok.sum()) < 3:
                    break
                Zs_h = _apply(Zs, Gp['xs'], Gp['V'], procrustes(Gp['xs'][Gp['ia'][ok]], Gp['xq'][Gp['ib'][ok]]))
                _, _, v10_, f_ = run_bay(Zs_h, union=True, ret=True)
            yq_hat = cut_labels(v10_, f_)
            scores2, sup2 = {}, {'hyper': Zs_h}
            for k_ in ('L6', 'L12'):
                Zq_l, Zs2_l, G_l = feats_l[k_]
                Zs_raw = tok(zl[k_][1:])
                ok = ysb_[G_l['ia']] == yq_hat[G_l['ib']]
                sup2[k_] = (_apply(Zs_raw, G_l['xs'], G_l['V'], procrustes(G_l['xs'][G_l['ia'][ok]], G_l['xq'][G_l['ib'][ok]]))
                            if int(ok.sum()) >= 3 else Zs2_l)
            for name_ in three:
                Zq_l = feats_l[name_][0]
                pl = Zq_l @ sup2[name_].t()
                dl, _ = m_direction(Zq_l, sup2[name_], ys, pl, cfg)
                scores2[name_] = fused_scores(Zq_l, sup2[name_], ys, dl, pl, cfg, ep_seed)['dir+pix'].reshape(-1).float()
            plain2 = Zq @ Zs_h.t()
            a2, N2, y2 = knn_from_sim(plain2, ys, cfg.xknn_k)
            g2 = 1.0 - float(np.prod([1.0 - float(((a <= 0.1) | (a >= 0.9)).float().mean()) for a in
                                      (knn_from_sim(plain2[:, j * hwq:(j + 1) * hwq], ys[j * hwq:(j + 1) * hwq], cfg.xknn_k)[0]
                                       for j in range(Zs_h.shape[0] // hwq))]))
            v2 = {l_: sm_(scores2[l_]) for l_ in three}
            B2 = torch.cat([level_sets(scores2[l_], LEVELS)[1] for l_ in three])
            fr2 = torch.cat([level_sets(v2[l_], LEVELS)[1].float().mean(1) for l_ in three])
            own2 = np.concatenate([[i_] * len(LEVELS) for i_ in range(3)])
            w2 = (torch.exp(-ranks(crit_ncut(B2, Wq)) / 2) + g2 * torch.exp(-ranks(crit_xknn(B2, a2, N2, y2)) / 2)).cpu().numpy()
            f2 = bay_size(fr2.cpu().numpy(), w2)
            sh2 = np.array([w2[own2 == i_].sum() for i_ in range(3)])
            vv = v2[three[int(np.argmax(sh2))]]
            Gf2 = guided_filter(grey, upsample(vv.reshape(size), (H, W)), cfg.gf_r, cfg.gf_eps)
            out['bayu_mlaem'] = Gf2 > torch.quantile(vv, float(np.clip(1 - f2, 0, 1)))
            DIAG['mlaem_win'] = three[int(np.argmax(sh2))]
            if 'bayu_mlaem_fill' in cfg.variants:
                out['bayu_mlaem_fill'] = fill_holes(out['bayu_mlaem'], cfg.fill_frac)
    # trace arms: bayu_dir = mutual-NN seeds, direction only (no pixel term); bayu_rs = seeds re-taken once from the
    # top / bottom tokens of the smoothed score (same counts), dir+pix; bayu_rsd = re-seeded, direction only.
    for name, kw in (('bayu_dir', {'nopix': True}), ('bayu_rs', {'reseed': 1}), ('bayu_rsd', {'reseed': 1, 'nopix': True})):
        if name in cfg.variants or name + '_fill' in cfg.variants:
            out[name] = run_bay(Zs_g, union=True, **kw)
        if name + '_fill' in cfg.variants:
            out[name + '_fill'] = fill_holes(out[name], cfg.fill_frac)
    # ---- bayu_sp: iterative self-prototyping (EM-style; idea of Fan et al. 2022, Self-Support FSS, training-free).
    # Cut the query with bayu, build foreground / background prototypes from the QUERY's own tokens inside / outside the
    # cut, score the query with that direction (no support -> query shift), mix it 50/50 (z-scored) with the support
    # score, re-run bayu's size consensus; repeat SP_ITERS times. Settings fixed a priori, not tuned.
    if any(a_ in cfg.variants for a_ in ('bayu_sp', 'bayu_sp_fill', 'bayu_loosp', 'bayu_loosp_fill')):
        m_, v0, v10_, f_ = run_bay(Zs_g, union=True, ret=True)
        for _ in range(SP_ITERS):
            k_ = max(1, min(Zq.shape[0] - 1, int(round(f_ * Zq.shape[0]))))
            o_ = torch.argsort(v10_, descending=True)
            inn = torch.zeros(Zq.shape[0], dtype=torch.bool, device=Zq.device)
            inn[o_[:k_]] = True
            dq = F.normalize(Zq[inn].mean(0) - Zq[~inn].mean(0), dim=0)
            vq_ = (Zq @ dq).float()
            vmix = 0.5 * zs(v0) + 0.5 * zs(vq_)
            m_, _, v10_, f_ = run_bay(Zs_g, union=True, ret=True, vin=vmix)
        out['bayu_sp'] = m_
        if 'bayu_sp_fill' in cfg.variants:
            out['bayu_sp_fill'] = fill_holes(m_, cfg.fill_frac)
        SP_STATE.update(vin=vmix)
    # ---- bayu_loo (5-shot): leave-one-out size calibration on the supports. Each support in turn is treated as the
    # query and segmented from the others with the same bayu; its TRUE mask is known, so the ratio
    # (best size / bayu size) is measured; the geometric mean over the supports (clipped to [0.5, 2]) rescales bayu's
    # size on the real query. At 1-shot there is no labelled image to leave out: bayu_loo = bayu.
    if any(a_ in cfg.variants for a_ in ('bayu_loo', 'bayu_loo_fill', 'bayu_loosp', 'bayu_loosp_fill')):
        n_sh = ms.shape[0]
        scale = 1.0
        if n_sh > 1:
            hw_ = Zq.shape[0]
            Zall = torch.cat([Zq, Zs])
            ratios = []
            for j in range(n_sh):
                keep = [i for i in range(n_sh) if i != j]
                r_ = loo_ratio(Zall[(1 + j) * hw_:(2 + j) * hw_], torch.cat([Zall[(1 + i) * hw_:(2 + i) * hw_] for i in keep]),
                               down_mask(ms[keep], size).reshape(-1), down_mask(ms[j:j + 1], size).reshape(-1), cfg, ep_seed)
                if r_ is not None:
                    ratios.append(r_)
            if ratios:
                scale = float(np.clip(np.exp(np.mean(np.log(ratios))), 0.5, 2.0))
        DIAG['loo_scale'] = scale
        out['bayu_loo'] = run_bay(Zs_g, union=True, fscale=scale)
        if 'bayu_loo_fill' in cfg.variants:
            out['bayu_loo_fill'] = fill_holes(out['bayu_loo'], cfg.fill_frac)
        if 'bayu_loosp' in cfg.variants or 'bayu_loosp_fill' in cfg.variants:
            out['bayu_loosp'] = run_bay(Zs_g, union=True, fscale=scale, vin=SP_STATE['vin'])
            if 'bayu_loosp_fill' in cfg.variants:
                out['bayu_loosp_fill'] = fill_holes(out['bayu_loosp'], cfg.fill_frac)
    # ---- bayu_aem: alignment-EM. Procrustes is refitted only on the support -> query pairs that agree with the current
    # cut: a pair is kept if its support token's label equals its query token's side of bayu's cut. With the true
    # query labels this kind of pair cleaning lifted DG prototype AUC from 68 to 79 (gap probe); here the query side
    # comes from bayu's own cut. Re-score, re-cut, AEM_ITERS rounds. The pairs themselves (mutual NN) are not re-matched.
    # Round 11 variants (AEM_ARMS) change one thing each: the number of rounds, which pairs are kept, how they are
    # weighted, or whether pairs are re-matched inside the predicted classes; bayu_aemorc uses the TRUE query labels
    # (diagnostic ceiling only, never a method).
    aem_wanted = [a_ for a_ in AEM_ARMS if a_ in cfg.variants or a_ + '_fill' in cfg.variants]
    if aem_wanted:
        ysb_ = ys >= 0.5
        yq_true = (down_mask(GT_Q['mq'][None].float(), size).reshape(-1) >= 0.5) if 'mq' in GT_Q else None
        m0, _, v10_0, f_0 = run_bay(Zs_g, union=True, ret=True)
        for arm in aem_wanted:
            iters, mode = AEM_ARMS[arm]
            m_, v10_, f_ = m0, v10_0, f_0
            ia_, ib_ = Gp['ia'], Gp['ib']
            Zs_e = Zs_g
            kept, pur = float('nan'), float('nan')
            for _ in range(iters):
                k_ = max(1, min(Zq.shape[0] - 1, int(round(f_ * Zq.shape[0]))))
                order_ = torch.argsort(v10_, descending=True)
                rank_ = torch.empty_like(order_)
                rank_[order_] = torch.arange(order_.numel(), device=order_.device)
                yq_hat = rank_ < k_
                X_, Y_, w_ = None, None, None
                if mode == 'rematch':
                    Xs_, Ys_, same_ = [], [], []
                    for sm_, qm_ in ((ysb_, yq_hat), (~ysb_, ~yq_hat)):
                        if sm_.sum() < 2 or qm_.sum() < 2:
                            continue
                        si, qi = torch.nonzero(sm_).reshape(-1), torch.nonzero(qm_).reshape(-1)
                        a2, b2 = mutual_nn_pairs(Zs[si], Zq[qi])
                        Xs_.append(Gp['xs'][si[a2]])
                        Ys_.append(Gp['xq'][qi[b2]])
                        if yq_true is not None:
                            same_.append(ysb_[si[a2]] == yq_true[qi[b2]])
                    if Xs_:
                        X_, Y_ = torch.cat(Xs_), torch.cat(Ys_)
                        kept = float(X_.shape[0] / max(ia_.numel(), 1))
                        if same_:
                            pur = float(torch.cat(same_).float().mean())
                else:
                    if mode == 'oracle':
                        if yq_true is None:
                            break
                        ok = ysb_[ia_] == yq_true[ib_]
                    else:
                        ok = ysb_[ia_] == yq_hat[ib_]
                    if mode == 'conf':                    # keep only query ends far from the cut (outer halves)
                        r_ = rank_[ib_]
                        far = torch.where(yq_hat[ib_], r_ < k_ // 2, r_ >= k_ + (Zq.shape[0] - k_) // 2)
                        ok = ok & far
                    if mode == 'bal':                     # as many background pairs as foreground pairs
                        fgp = torch.nonzero(ok & ysb_[ia_]).reshape(-1)
                        bgp = torch.nonzero(ok & ~ysb_[ia_]).reshape(-1)
                        n_ = min(fgp.numel(), bgp.numel())
                        if n_ >= 2:
                            conf = lambda idx: (rank_[ib_[idx]].float() - k_).abs()
                            fgp = fgp[torch.argsort(conf(fgp), descending=True)[:n_]]
                            bgp = bgp[torch.argsort(conf(bgp), descending=True)[:n_]]
                            ok = torch.zeros_like(ok)
                            ok[torch.cat([fgp, bgp])] = True
                    if mode in ('marg', 'margw'):         # margin of the query end from the cut: 0 at the cut, 1 at the extreme
                        r_ = rank_[ib_].float()
                        mg = torch.where(yq_hat[ib_], (k_ - r_) / max(k_, 1), (r_ - k_) / max(Zq.shape[0] - k_, 1))
                        if mode == 'margw':               # agreeing pairs, weighted by margin^4 (pair dump: Pascal 89.55)
                            w_ = torch.where(ok, mg.clamp(min=0) ** 4 + 1e-6, torch.zeros_like(mg))
                            X_, Y_ = Gp['xs'][ia_], Gp['xq'][ib_]
                            kept = float((w_ > 1e-3).float().mean())
                            if yq_true is not None:
                                pur = float((w_ * (ysb_[ia_] == yq_true[ib_]).float()).sum() / w_.sum().clamp(min=1e-8))
                        else:                             # margin > 0.5, at least 50 agreeing pairs per class (Pascal 89.58)
                            keep_ = ok & (mg > 0.5)
                            for cls_ in (True, False):
                                c_ = ok & (ysb_[ia_] == cls_)
                                if int((keep_ & c_).sum()) < 50 and int(c_.sum()) > 0:
                                    idx_ = torch.nonzero(c_).reshape(-1)
                                    keep_[idx_[torch.argsort(mg[idx_], descending=True)[:50]]] = True
                            ok = keep_
                    if mode == 'margw':
                        pass
                    elif mode == 'soft':                  # every pair, weighted by how surely the cut agrees with it
                        sd = v10_.std().clamp(min=1e-6)
                        thr = v10_[order_[k_ - 1]]
                        pq = torch.sigmoid((v10_[ib_] - thr) / sd)
                        w_ = torch.where(ysb_[ia_], pq, 1 - pq)
                        X_, Y_ = Gp['xs'][ia_], Gp['xq'][ib_]
                        kept = float(w_.mean())
                        if yq_true is not None:
                            pur = float((w_ * (ysb_[ia_] == yq_true[ib_]).float()).sum() / w_.sum().clamp(min=1e-8))
                    else:
                        kept = float(ok.float().mean()) if ok.numel() else float('nan')
                        if int(ok.sum()) >= 3:
                            X_, Y_ = Gp['xs'][ia_[ok]], Gp['xq'][ib_[ok]]
                        if yq_true is not None and int(ok.sum()) > 0:
                            pur = float((ysb_[ia_[ok]] == yq_true[ib_[ok]]).float().mean())
                if X_ is None or X_.shape[0] < 3:
                    break
                if w_ is not None:
                    sw = w_.clamp(min=0).sqrt()[:, None]
                    R_ = procrustes(X_ * sw, Y_ * sw)
                else:
                    R_ = procrustes(X_, Y_)
                Zs_e = _apply(Zs, Gp['xs'], Gp['V'], R_)
                m_, _, v10_, f_ = run_bay(Zs_e, union=True, ret=True)
            DIAG[f'{arm}_kept'] = kept
            DIAG[f'{arm}_pur'] = pur
            DIAG[f'{arm}_f'] = f_
            if yq_true is not None:
                pf_, pb_ = protos_flat(Zs_e, ys)
                DIAG[f'{arm}_pauc'] = tok_auc((Zq @ (pf_ - pb_)).float(), yq_true)
                DIAG[f'{arm}_vauc'] = tok_auc(v10_, yq_true)
            if arm == 'bayu_aem':
                DIAG['aem_kept'] = kept
            out[arm] = m_
            if arm + '_fill' in cfg.variants:
                out[arm + '_fill'] = fill_holes(m_, cfg.fill_frac)
        if yq_true is not None:
            ia_, ib_ = Gp['ia'], Gp['ib']
            DIAG['pairs_pur0'] = float((ysb_[ia_] == yq_true[ib_]).float().mean()) if ia_.numel() else float('nan')
            pf_, pb_ = protos_flat(Zs_g, ys)
            DIAG['pauc0'] = tok_auc((Zq @ (pf_ - pb_)).float(), yq_true)
            DIAG['vauc0'] = tok_auc(v10_0, yq_true)
    # ---- bayu_mode / bayu_modes (round 14): bayu's size chosen between the modes of its judge weight. Offline (DG / ISIC
    # 1-shot, seed 0): the two judges favour different modes in > 50% of episodes; on ISIC the normalised cut (query
    # graph only) is right and the support kNN is wrong. mode: follow the normalised cut; modes: follow it only if its
    # mode also has the sharper boundary. The same with alignment-EM: bayu_aemmode.
    for name_, rule_ in (('bayu_mode', 'ncut'), ('bayu_modes', 'ncut+')):
        if name_ in cfg.variants or name_ + '_fill' in cfg.variants:
            out[name_] = run_bay(Zs_g, union=True, mode_rule=rule_)
            if name_ + '_fill' in cfg.variants:
                out[name_ + '_fill'] = fill_holes(out[name_], cfg.fill_frac)
    if 'bayu_aemmode' in cfg.variants or 'bayu_aemmode_fill' in cfg.variants:
        ysb_ = ys >= 0.5
        _, _, v10_, f_ = run_bay(Zs_g, union=True, ret=True)
        Zs_h = Zs_g
        for _ in range(AEM_ITERS):
            yq_hat = cut_labels(v10_, f_)
            ok = ysb_[Gp['ia']] == yq_hat[Gp['ib']]
            if int(ok.sum()) < 3:
                break
            Zs_h = _apply(Zs, Gp['xs'], Gp['V'], procrustes(Gp['xs'][Gp['ia'][ok]], Gp['xq'][Gp['ib'][ok]]))
            _, _, v10_, f_ = run_bay(Zs_h, union=True, ret=True)
        out['bayu_aemmode'] = run_bay(Zs_h, union=True, mode_rule='ncut+')
        if 'bayu_aemmode_fill' in cfg.variants:
            out['bayu_aemmode_fill'] = fill_holes(out['bayu_aemmode'], cfg.fill_frac)
    # ---- bayu_aemlin (round 15): alignment-EM exactly as bayu_aem (2 rounds, pairs that agree with bayu's cut), but each
    # refit is a ridge linear map pulled toward the identity (ridge_map) instead of an orthogonal rotation. Offline (pair
    # dump, 1-shot, IoU at the true size before smoothing): rotation 65.4 -> linear 66.0 mean, Pascal 53.9 -> 55.3; with
    # perfect pairs 68.3 -> 69.0. bayu_aemx0 = the same loop with procrustes: must equal bayu_aem (consistency check).
    # bayu_aems / bayu_aemlins (round 16): the same loop, but with n > 1 supports each support image gets its OWN map,
    # fitted on its own kept pairs (the pairs and the cut are those of bayu_aem; only the refit is split by image). A
    # support with fewer than PS_MIN kept pairs uses the pooled map. With one support they equal bayu_aem / bayu_aemlin.
    n_img = ms.shape[0]
    img_of = torch.arange(Zs.shape[0], device=Zs.device) // (Zs.shape[0] // n_img)
    # round 22: the method (bayu_aemlins) with redesigned judges, each also alone: lcut = normalised cut of the whole
    # query graph replaced by the conductance of a sweep cut seeded from the score (personalised PageRank, alpha 0.15);
    # kprior = support-kNN votes corrected for the support's class proportions. Nothing tuned.
    for arm_, lin_, per_, jo_ in (('bayu_aemx0', False, False, {}), ('bayu_aemlin', True, False, {}),
                                  ('bayu_aems', False, True, {}), ('bayu_aemlins', True, True, {}),
                                  ('bayu_lcut', True, True, {'lcut': True}), ('bayu_kprior', True, True, {'kprior': True}),
                                  ('bayu_lk', True, True, {'lcut': True, 'kprior': True})):
        if not (arm_ in cfg.variants or arm_ + '_fill' in cfg.variants):
            continue
        ysb_ = ys >= 0.5
        DUMP_NOW[0] = arm_ == 'bayu_aemlins'
        LAST_BAY.clear()
        m_, _, v10_, f_ = run_bay(Zs_g, union=True, ret=True, **jo_)
        Zs_last = Zs_g
        fit_ = ridge_map if lin_ else procrustes
        for _ in range(AEM_ITERS):
            yq_hat = cut_labels(v10_, f_)
            ok = ysb_[Gp['ia']] == yq_hat[Gp['ib']]
            if int(ok.sum()) < 3:
                break
            X_, Y_ = Gp['xs'][Gp['ia'][ok]], Gp['xq'][Gp['ib'][ok]]
            M_ = fit_(X_, Y_)
            if per_ and n_img > 1:
                own = img_of[Gp['ia'][ok]]
                Ms = M_[None].expand(n_img, -1, -1).clone()
                for i_ in range(n_img):
                    sel = own == i_
                    if int(sel.sum()) >= PS_MIN:
                        Ms[i_] = fit_(X_[sel], Y_[sel])
                M_ = Ms[img_of]
            Zs_last = _apply(Zs, Gp['xs'], Gp['V'], M_)
            m_, _, v10_, f_ = run_bay(Zs_last, union=True, ret=True, **jo_)
        DUMP_NOW[0] = False
        if arm_ == 'bayu_aemlins' and POST_ON[0]:          # SAM3 step: the final run's posterior, same alignment
            pool_ = run_bay(Zs_last, union=True, ret='pool', **jo_)
            POST.clear()
            POST.update(Gf=pool_['Gf'].float(), v10=pool_['v10'].float().reshape(-1), fr=pool_['fr'].float(),
                        w=np.asarray(pool_['w'], np.float64), same=int(bool((pool_['m'] == m_).all())))
        if arm_ == 'bayu_aemlins' and isinstance(FEAT_DUMP, list):
            FEAT_DUMP.append(feat_record(Zq, Zs_last, ys, v10_, m_, size, ms.shape[0]))
        out[arm_] = m_
        if arm_ == 'bayu_aemlins' and isinstance(SIZE_DUMP, list) and LAST_BAY:
            rec_ = dict(LAST_BAY)
            if 'mq' in GT_Q:                              # the TRUE query mask, stored only to MEASURE offline
                mq_ = GT_Q['mq'][None].float()
                rec_['gt_tok'] = down_mask(mq_, size).reshape(-1).cpu().numpy().astype(np.float16)
                rec_['gt100'] = (F.interpolate(mq_[None], (100, 100), mode='area')[0, 0] >= 0.5).cpu().numpy()
            rec_['pred100'] = (F.interpolate(m_[None, None].float(), (100, 100), mode='area')[0, 0] >= 0.5).cpu().numpy()
            SIZE_DUMP.append(rec_)
        if arm_ + '_fill' in cfg.variants:
            out[arm_ + '_fill'] = fill_holes(m_, cfg.fill_frac)
    # ---- bayu_pd: bayu's own mask, plus a PAIR DUMP for offline design of the pair rule of alignment-EM. Needs the
    # query mask from the driver (GT_Q), which is stored to MEASURE pair purity and AUC offline, never used to predict.
    if 'bayu_pd' in cfg.variants or 'bayu_pd_fill' in cfg.variants:
        m0, _, v10_0, f0 = run_bay(Zs_g, union=True, ret=True)
        out['bayu_pd'] = m0
        if 'bayu_pd_fill' in cfg.variants:
            out['bayu_pd_fill'] = fill_holes(m0, cfg.fill_frac)
        if 'mq' in GT_Q:
            PAIR_DUMP.append(pair_record(z, Zq, Zs, ys, Gp, v10_0, f0, GT_Q['mq'], size, ms.shape[0]))
    # ---- bayu_rr3 / bayu_rrb: re-rank bayu's own candidates with cross-readout agreement. Six readouts of the same
    # aligned support (direction, global prototype, regional prototypes, pixel max, their hybrid, CSLS) each give a
    # family of masks at bayu's 40 sizes; a candidate's agreement = mean over readouts of its best IoU with that family.
    # rr3: the most-agreed of bayu's top 3 candidates. rrb: Borda (bayu rank + agreement rank) over bayu's top 10.
    # Measured offline (DG / ISIC 1-shot, seed 0, 100 episodes): +2.4 mean; settings fixed before this arm was written.
    if any(a_ in cfg.variants for a_ in ('bayu_rr3', 'bayu_rr3_fill', 'bayu_rrb', 'bayu_rrb_fill')):
        _, v10_, w_, Gf_ = run_bay(Zs_g, union=True, ret='cands')
        ag = readout_agreement(Zq, Zs_g, ys, v10_, Gf_, size, cfg, ep_seed)
        thr_ = torch.quantile(v10_, torch.tensor([1 - f for f in LEVELS], device=v10_.device, dtype=v10_.dtype))
        o_ = np.argsort(-w_, kind='stable')
        t3 = o_[:3]
        c3 = int(t3[np.argmax(ag[t3])])
        t10 = o_[:10]
        rank = lambda a: np.argsort(np.argsort(-a, kind='stable'), kind='stable')
        cb = int(t10[np.argmax(-(rank(w_[t10]) + rank(ag[t10])))])
        DIAG['rr3_pos'] = int(np.where(o_ == c3)[0][0])
        DIAG['rrb_pos'] = int(np.where(o_ == cb)[0][0])
        for name, c_ in (('bayu_rr3', c3), ('bayu_rrb', cb)):
            if name in cfg.variants or name + '_fill' in cfg.variants:
                out[name] = Gf_ > thr_[c_]
            if name + '_fill' in cfg.variants:
                out[name + '_fill'] = fill_holes(out[name], cfg.fill_frac)
    for name, spec in (('bayu_segsize', {'k': cfg.seg_k, 'size_only': True}), ('bayu_seg128', {'k': 128}),
                       ('bayu_segvote', {'k': cfg.seg_k, 'src': 'aq'})):
        if name in cfg.variants or name + '_fill' in cfg.variants:
            out[name] = run_bay(Zs_g, union=True, seg=spec)
        if name + '_fill' in cfg.variants:
            out[name + '_fill'] = fill_holes(out[name], cfg.fill_frac)
    if 'glob_fill' in cfg.variants:
        out['glob_fill'] = fill_holes(out['glob'], cfg.fill_frac)
    if 'wpro' in cfg.variants:
        out['wpro'], _ = run(proc_wpro(Zs, Zq, ys, Gp, vm, cfg))
    Zs_p = None
    for name in cfg.variants:
        if name not in FIXES:
            continue
        fx = FIXES[name]
        if 'pershot' in fx and Zs.shape[0] > Zq.shape[0]:
            Zs_p = proc_pershot(Zs, Zq, cfg, ep_seed) if Zs_p is None else Zs_p
            Zs2 = Zs_p
        else:
            Zs2 = Zs_g
        out[name], _ = run(Zs2, fx)
    out.update(raw_predict(net, x, ms, H, W, cfg, z))
    if isinstance(BLOCK_DUMP, list) and 'bayu_aemlins' in out:
        BLOCK_DUMP.append(block_record(net, x, ms, cfg, ep_seed, size, ys, U, mu, out['bayu_aemlins'], Zq, Zs_g))
    return out


@torch.no_grad()
def feat_record(Zq, Zs, ys, v10, m, size, n_shot, pool=2):
    """round 24: the method's final aligned support tokens and the query tokens, pooled 2x2 on the token grid
    (56x56 -> 28x28 for DINOv2), unit-normalised, then reduced to FEAT_PCA dimensions by a PCA fitted on the joint
    pooled support + query tokens of this episode; plus support labels, the method's smoothed score and mask fraction,
    and the TRUE query mask (only to measure offline). For offline design of relational (PRH) scores."""
    h, w = size
    def pool_tok(T, nimg):
        g = T.reshape(nimg, h, w, -1).permute(0, 3, 1, 2)
        return F.normalize(F.avg_pool2d(g.float(), pool).permute(0, 2, 3, 1).reshape(-1, T.shape[1]), dim=1)
    q, sp = pool_tok(Zq, 1), pool_tok(Zs, n_shot)
    X = torch.cat([sp, q])
    mu = X.mean(0, keepdim=True)
    U_, S_, Vt = torch.linalg.svd((X - mu).double(), full_matrices=False)
    r = min(FEAT_PCA, Vt.shape[0])
    P = ((X - mu).double() @ Vt[:r].t()).float()
    ev = (S_ ** 2 / (S_ ** 2).sum())[:r].sum()
    gp = lambda v, nimg: F.avg_pool2d(v.reshape(nimg, 1, h, w).float(), pool).reshape(-1)
    rec = dict(sq=P[:sp.shape[0]].cpu().numpy().astype(np.float16), qq=P[sp.shape[0]:].cpu().numpy().astype(np.float16),
               ys=gp(ys.float(), n_shot).cpu().numpy().astype(np.float16), v10=gp(v10, 1).cpu().numpy().astype(np.float16),
               frac=float(m.float().mean()), grid=(h // pool, w // pool), n_shot=int(n_shot), pca_var=float(ev))
    if 'mq' in GT_Q:
        rec['gt'] = gp(down_mask(GT_Q['mq'][None].float(), size).reshape(-1), 1).cpu().numpy().astype(np.float16)
    return rec


@torch.no_grad()
def block_record(net, x, ms, cfg, ep_seed, size, ys, U, mu, m_method, Zq_h, Zs_h):
    """round 23: the method's front end run on EACH single block (and on the hypercolumn, 'hyper'): Procrustes, seeds,
    dir+pix score, smoothed on the same query graph. Stored per block: the smoothed score (to measure offline with the
    query mask) and label-free reliability signals: mutual-NN rate, Procrustes fit, kNN decisiveness, cycle (the
    block's query cut at the method's size -> query prototypes -> segment the support, IoU with the support mask),
    score bimodality (Otsu between-class / total variance) and correlation with the hypercolumn score."""
    S = net_input_size(net)
    xb = F.interpolate(x, (int(S * cfg.scale),) * 2, mode='bilinear', align_corners=False)
    net.all_layers = True
    fa = net(xb)['all']
    net.all_layers = False
    n = U.shape[0]
    k = max(1, min(n - 1, int(round(float(F.interpolate(m_method[None, None].float(), size, mode='area').mean()) * n))))
    ysb = ys >= 0.5
    h16 = lambda q: q.detach().float().cpu().numpy().astype(np.float16)
    sm_ = lambda s_: U @ ((U.t() @ s_) / (1 + cfg.alpha * (1 - mu)))
    rec = {'blocks': {}, 'n_shot': int(ms.shape[0]), 'size': tuple(int(q) for q in size), 'k_method': k}
    feats = [('hyper', Zq_h, None, Zs_h)] + [(b + 1, None, f, None) for b, f in enumerate(fa)]
    v_hyper = None
    for name, Zq_b, fb, Zs2_b in feats:
        if fb is not None:
            zb = F.normalize(F.interpolate(fb.float(), size, mode='bilinear', align_corners=True), dim=1)
            Zq_b, Zs_b = tok(zb[:1]), tok(zb[1:])
            Zs2_b, G_b = proc_glob(Zs_b, Zq_b, cfg, ep_seed)
            mnn, fit = float(G_b['mnn_rate']), float(G_b['fit'])
        else:
            mnn, fit = float('nan'), float('nan')
        plain = Zq_b @ Zs2_b.t()
        d_b, _ = m_direction(Zq_b, Zs2_b, ys, plain, cfg)
        v_b = fused_scores(Zq_b, Zs2_b, ys, d_b, plain, cfg, ep_seed)['dir+pix'].reshape(-1).float()
        v10_b = sm_(v_b)
        if name == 'hyper':
            v_hyper = v10_b
        a_b = knn_from_sim(plain, ys, cfg.xknn_k)[0]
        top = torch.zeros(n, dtype=torch.bool, device=v10_b.device)
        top[torch.argsort(v10_b, descending=True)[:k]] = True
        cyc = float(cycle_scores(Zq_b, Zs2_b, ys, top[None].float(), int(ms.shape[0]))[0])
        vs = torch.sort(v10_b).values
        tv = float(((v10_b - v10_b.mean()) ** 2).mean().clamp(min=EPS))
        bv = max(float((i / n) * (1 - i / n) * (vs[i:].mean() - vs[:i].mean()) ** 2) for i in range(n // 50, n - n // 50, max(1, n // 100)))
        corr = float(torch.corrcoef(torch.stack([v10_b, v_hyper]))[0, 1]) if v_hyper is not None else 1.0
        rec['blocks'][name] = dict(v10=h16(v10_b), mnn=mnn, fit=fit,
                                   dec=float(((a_b <= 0.1) | (a_b >= 0.9)).float().mean()), cyc=cyc,
                                   bimod=bv / tv, corr_hyper=corr)
    if 'mq' in GT_Q:                                      # TRUE query mask, only to MEASURE offline
        rec['gt_tok'] = h16(down_mask(GT_Q['mq'][None].float(), size).reshape(-1))
    return rec


def run_name(cfg, dom, shot, seed):
    return f'{cfg.backbone}_{cfg.layers}_{dom}_{shot}shot_s{seed}'


def metrics_from(acc):
    miou = 100 * float(np.mean([acc['cI'][c] / max(acc['cU'][c], 1) for c in acc['cI']]))
    fb = 50 * (acc['fI'] / max(acc['fU'], 1) + acc['bI'] / max(acc['bU'], 1))
    return miou, fb


def evaluate(cfg):
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'[backbone] loading {cfg.backbone} ({cfg.layers} layers)', flush=True)
    net = build_backbone(cfg.backbone, cfg).to(dev).eval()
    net.all_layers = cfg.layers == 'all'
    tf = transforms.Compose([transforms.Resize((cfg.img_size, cfg.img_size)), transforms.ToTensor(),
                             transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    rdir = os.path.join(cfg.out, 'results')
    os.makedirs(rdir, exist_ok=True)
    for seed in cfg.seeds:
        for dom in cfg.domains:
            for shot in cfg.shots:
                name = run_name(cfg, dom, shot, seed)
                path = os.path.join(rdir, name + '.json')
                if os.path.exists(path) and not cfg.overwrite:
                    print(f'[skip] {name} (done)', flush=True)
                    continue
                ds = build_dataset(dom, cfg, tf, shot)
                fix_randseed(seed)
                idxs = episode_indices(dom, len(ds), cfg.max_episodes)
                acc = {v: {'cI': {}, 'cU': {}, 'fI': 0, 'fU': 0, 'bI': 0, 'bU': 0} for v in cfg.variants}
                t0 = time.time()
                for i_ep, idx in enumerate(idxs):
                    b = ds[idx]
                    x = torch.cat([b['query_img'][None], b['support_imgs']]).to(dev)
                    mq, ms = b['query_mask'].to(dev), b['support_masks'].to(dev)
                    vq = b['query_valid'].to(dev).bool() if 'query_valid' in b else torch.ones_like(mq, dtype=torch.bool)
                    H, W = mq.shape
                    gt = mq.bool()
                    preds = predict(net, x, ms, H, W, cfg, seed * 100003 + i_ep)
                    c = int(b['class_id'])
                    for v, p in preds.items():
                        a = acc[v]
                        I = int((p & gt & vq).sum())
                        U_ = int(((p | gt) & vq).sum())
                        a['cI'][c] = a['cI'].get(c, 0) + I
                        a['cU'][c] = a['cU'].get(c, 0) + U_
                        a['fI'] += I
                        a['fU'] += U_
                        a['bI'] += int((~p & ~gt & vq).sum())
                        a['bU'] += int(((~p | ~gt) & vq).sum())
                    if (i_ep + 1) % cfg.log_every == 0 or i_ep + 1 == len(idxs):
                        el = time.time() - t0
                        m, f = metrics_from(acc['glob'])
                        print(f'  {name} [{i_ep + 1}/{len(idxs)}] mIoU {m:.2f} FB-IoU {f:.2f} '
                              f'({el:.0f}s, eta {el / (i_ep + 1) * (len(idxs) - i_ep - 1) / 60:.0f} min)', flush=True)
                res = {'backbone': cfg.backbone, 'layers': cfg.layers, 'domain': dom, 'shot': shot, 'seed': seed,
                       'episodes': len(idxs), 'seconds': time.time() - t0, 'variants': {}}
                for v in cfg.variants:
                    m, f = metrics_from(acc[v])
                    res['variants'][v] = {'miou': m, 'fbiou': f, 'n_classes': len(acc[v]['cI']),
                                          'class_I': {str(k): int(val) for k, val in acc[v]['cI'].items()},
                                          'class_U': {str(k): int(val) for k, val in acc[v]['cU'].items()}}
                with open(path + '.tmp', 'w') as fh:
                    json.dump(res, fh)
                os.replace(path + '.tmp', path)
                print(f'[done] {name}: ' + '  '.join(f'{v} mIoU {res["variants"][v]["miou"]:.2f} / FB {res["variants"][v]["fbiou"]:.2f}'
                                                       for v in cfg.variants), flush=True)
    summarize(cfg.out)
    compare(cfg.out)


def summarize(out):
    rows = []
    for pth in sorted(glob.glob(os.path.join(out, 'results', '*.json'))):
        with open(pth) as fh:
            r = json.load(fh)
        for v, m in r['variants'].items():
            rows.append((r['backbone'], r['layers'], v, r['domain'], r['shot'], r['seed'], m['miou'], m['fbiou'], r['episodes']))
    if not rows:
        print('[summary] no finished runs yet')
        return
    print('\n' + '=' * 100 + '\nSUMMARY: mean +- std over finished seeds (n). Avg = mean of the four target domains '
          '(printed only when all four have a result). Primary = glob.')
    for bb, ly, v in sorted({(r[0], r[1], r[2]) for r in rows}, key=lambda t: (t[0], t[1], t[2] != 'glob', t[2])):
        sel = [r for r in rows if r[:3] == (bb, ly, v)]
        print(f'\n--- {bb} | {ly} layers | {v}' + ('  (PRIMARY)' if v == 'glob' else '  (secondary)'))
        for metric, col in (('mIoU', 6), ('FB-IoU', 7)):
            print(f'{metric:8s}' + ''.join(f'{TNAME[d] + " " + str(s) + "s":>20s}' for d in TARGETS for s in (1, 5))
                  + f'{"Avg 1s":>14s}{"Avg 5s":>14s}')
            cells, avg = [], {1: [], 5: []}
            for d in TARGETS:
                for s in (1, 5):
                    vals = [r[col] for r in sel if r[3] == d and r[4] == s]
                    if vals:
                        cells.append(f'{np.mean(vals):.2f}+-{np.std(vals):.2f} ({len(vals)})')
                        avg[s].append(np.mean(vals))
                    else:
                        cells.append('--')
            av = [f'{np.mean(avg[s]):.2f}' if len(avg[s]) == 4 else '--' for s in (1, 5)]
            print(f'{"":8s}' + ''.join(f'{c:>20s}' for c in cells) + f'{av[0]:>14s}{av[1]:>14s}')
        mi = {}
        for d in TARGETS:
            for s in (1, 5):
                vals = [r[6] for r in sel if r[3] == d and r[4] == s]
                mi[(d, s)] = f'{np.mean(vals):.2f}' if vals else '--'
        a1 = [float(mi[(d, 1)]) for d in TARGETS if mi[(d, 1)] != '--']
        a5 = [float(mi[(d, 5)]) for d in TARGETS if mi[(d, 5)] != '--']
        tex = ' & '.join(f'{mi[(d, 1)]} & {mi[(d, 5)]}' for d in TARGETS)
        tex += f' & {np.mean(a1):.2f}' if len(a1) == 4 else ' & --'
        tex += f' & {np.mean(a5):.2f}' if len(a5) == 4 else ' & --'
        print(f'LaTeX (mIoU; FSS-1000, DeepGlobe, ISIC, ChestXray, Avg):  Ours ({bb}) & {tex} \\\\')
    pas = [r for r in rows if r[3] == 'pascal']
    if pas:
        print('\n(Pascal rows are the source domain and are not in Avg.)')


def compare(out):
    """one table: every variant x run, target means, and P = passes vs glob (target mean up at both shots, no run
    down by more than 1 point)."""
    res = {}
    for pth in sorted(glob.glob(os.path.join(out, 'results', '*.json'))):
        with open(pth) as fh:
            r = json.load(fh)
        for v, m in r['variants'].items():
            res.setdefault(v, {})[(r['domain'], r['shot'])] = m['miou']
    if 'glob' not in res:
        print('[compare] no glob results yet')
        return
    keys = [(d, s) for d in TARGETS for s in (1, 5) if (d, s) in res['glob']]
    def tg(row):
        return [np.mean([row[k] for k in keys if k[1] == s]) if any(k[1] == s for k in keys) else float('nan')
                for s in (1, 5)]
    print('\n=== COMPARE (mIoU). P = passes vs glob: target mean up at both shots, no run down by more than 1')
    print(f'{"":10s}' + ''.join(f'{TNAME[d][:9] + " " + str(s):>13s}' for d, s in keys) + f'{"TGT 1":>9s}{"TGT 5":>9s}')
    base = res['glob']
    for v in ['glob'] + [x for x in VARIANTS if x != 'glob' and x in res]:
        row = res[v]
        if not all(k in row for k in keys):
            continue
        t, tb = tg(row), tg(base)
        ok = v != 'glob' and all(a >= b for a, b in zip(t, tb) if a == a) and any(a > b for a, b in zip(t, tb) if a == a) \
            and min(row[k] - base[k] for k in keys) >= -1.0
        print(f'{v:10s}' + ''.join(f'{row[k]:>13.2f}' for k in keys) + f'{t[0]:>9.2f}{t[1]:>9.2f}' + ('  P' if ok else ''))
        if v != 'glob':
            print(f'{"  delta":10s}' + ''.join(f'{row[k] - base[k]:>+13.2f}' for k in keys))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backbone', default='dinov2', choices=['dinov2', 'dinov3', 'dinov3_timm', 'resnet50'])
    ap.add_argument('--layers', default='three', choices=['three', 'all'], help='three = locked; all = ablation')
    ap.add_argument('--dinov2_path', default='facebook/dinov2-base')
    ap.add_argument('--dinov3_path', default='facebook/dinov3-vitb16-pretrain-lvd1689m')
    ap.add_argument('--qo_k', type=int, default=4,
                    help='bayu_qo: query-only candidates from the leading non-trivial eigenvectors of the query graph')
    ap.add_argument('--seg_k', type=int, default=64,
                    help='bayu_seg: query segments (spherical k-means on the query tokens), fixed a priori')
    ap.add_argument('--seg_mix', type=float, default=0.5,
                    help='bayu_seg: weight of the segment-mean score against the token score (z-scored), fixed a priori')
    ap.add_argument('--fill_frac', type=float, default=0.05,
                    help='glob_fill / bayu_fill: largest hole filled, as a share of the image (chosen on Pascal)')
    ap.add_argument('--timm_name', default='vit_base_patch16_dinov3.lvd1689m',
                    help='timm model for --backbone dinov3_timm (no HF token needed)')
    ap.add_argument('--scale', type=float, default=2.0)
    ap.add_argument('--domains', nargs='+', default=TARGETS)
    ap.add_argument('--deepglobe_root', default='/kaggle/input/datasets/rushalisharif/deepglobe-data/deepglobe')
    ap.add_argument('--isic_root', default='/kaggle/input/datasets/rushalisharif/isic-data')
    ap.add_argument('--lung_root', default='/kaggle/working/lung_abcd')
    ap.add_argument('--fss_root', default='/kaggle/input/datasets/rushalisharif/fss-data')
    ap.add_argument('--fss_split', default='')
    ap.add_argument('--pascal_root', default='/kaggle/input/datasets/rushalisharif/pascal-patnet/VOC2012')
    ap.add_argument('--splits_dir', default='/kaggle/working/PATNet-master/data/splits/pascal')
    ap.add_argument('--pascal_classes', nargs='+', type=int, default=[16, 17, 18, 19, 20])
    ap.add_argument('--shots', nargs='+', type=int, default=[1, 5])
    ap.add_argument('--seeds', nargs='+', type=int, default=[0])
    ap.add_argument('--episodes', type=int, default=1200, help='episodes per DeepGlobe / ISIC / Lung run')
    ap.add_argument('--max_episodes', type=int, default=0, help='0 = full protocol; >0 = quick check')
    ap.add_argument('--variants', nargs='+', default=['glob', 'fix1', 'fix2', 'fix3', 'fix4', 'fix5', 'fixall'],
                    choices=VARIANTS)
    ap.add_argument('--img_size', type=int, default=400)
    ap.add_argument('--mnn_conf', type=float, default=0.25)
    ap.add_argument('--proc_r', type=int, default=32)
    ap.add_argument('--tau', type=float, default=0.1)
    ap.add_argument('--ncut_k', type=int, default=10)
    ap.add_argument('--xknn_k', type=int, default=10)
    ap.add_argument('--topk', type=int, default=5)
    ap.add_argument('--n_regions', type=int, default=5)
    ap.add_argument('--gf_r', type=int, default=8)
    ap.add_argument('--gf_eps', type=float, default=1e-3)
    ap.add_argument('--alpha', type=float, default=10.0)
    ap.add_argument('--wpro_temp', type=float, default=0.5)
    ap.add_argument('--log_every', type=int, default=200)
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--summarize', action='store_true', help='only print the tables from finished runs')
    ap.add_argument('--out', default='/kaggle/working/cdfss_eval_fix')
    cfg = ap.parse_args()
    cfg.scores = ['dir+pix']
    if cfg.summarize:
        summarize(cfg.out)
        compare(cfg.out)
        return
    if 'glob' not in cfg.variants:
        cfg.variants = ['glob'] + cfg.variants
    evaluate(cfg)


def report_bnd(df, meters, rows):
    runs = list(dict.fromkeys(df.run))
    shots = sorted({k.split('/')[1] for k in runs})
    print(f'\n=== mIoU. vote = recipe v3 (locked); PRIMARY = {PRIMARY_B} (declared before the run); '
          'CAND_ORACLE = best of the 40 candidates (O); BEST_CUT = best continuous cut (O)')
    print(f'{"rule":14s}' + ''.join(f'{k.replace("shot", ""):>12s}' for k in runs) +
          ''.join(f'{"TGT " + s.replace("shot", ""):>9s}' for s in shots))
    for r in rows:
        vals = [meters[(k, r)].compute()[0] for k in runs]
        tg = [np.mean([meters[(k, r)].compute()[0] for k in runs if k.endswith(s) and not k.startswith('pascal/')])
              for s in shots]
        mark = '  <- PRIMARY' if r == PRIMARY_B else ('  <- v3' if r == 'vote' else '')
        print(f'{r:14s}' + ''.join(f'{v:12.2f}' for v in vals) + ''.join(f'{v:9.2f}' for v in tg) + mark)
    print('  reference (50 episodes, bnd_cut): vote 67.5/73.1, vote+ccol 67.5/73.8, CAND_ORACLE 76.4/81.4; RSRM 68.4/73.1; SCoRe 72.3/77.5')
    print('\n=== SIZE ERROR: median log2(predicted / true fg fraction) and its IQR, v3 vs PRIMARY (O)')
    print(f'{"run":16s}{"v3 med/IQR":>16s}{"PRIMARY med/IQR":>18s}{"halo eps v3->P":>16s}{"core eps v3->P":>16s}')
    for k in runs:
        g = df[df.run == k]
        out = []
        for r in ('vote', PRIMARY_B):
            lr = np.log2((g[f'frac_{r}'] + 1e-3) / (g.true_frac + 1e-3))
            out.append((lr.median(), lr.quantile(.75) - lr.quantile(.25), (lr > 0.5).sum(), (lr < -0.5).sum()))
        print(f'{k:16s}{out[0][0]:+8.2f}/{out[0][1]:5.2f}{out[1][0]:+10.2f}/{out[1][1]:5.2f}'
              f'{int(out[0][2]):>9d}->{int(out[1][2]):<5d}{int(out[0][3]):>9d}->{int(out[1][3]):<5d}')
    print('  halo = predicted area > 1.4x true; core = < 0.7x true (episode counts)')


def save_panels(keep, cfg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for k, items in keep.items():
        n = len(items)
        fig, ax = plt.subplots(n, 4, figsize=(9, 2.2 * n), squeeze=False)
        for r, (iou, d) in enumerate(items):
            for c, (name, m, val) in enumerate((('v3', d['v3'], iou), (PRIMARY_B, d['new'], d['iou_new']))):
                over = d['q'].astype(float) / 255
                fp, fn = m & ~d['gt'], ~m & d['gt']
                over[fp] = 0.5 * over[fp] + 0.5 * np.array([1, 0, 0])
                over[fn] = 0.5 * over[fn] + 0.5 * np.array([0, 0.4, 1])
                ax[r, c].imshow(over)
                ax[r, c].set_title(f'ep {d["ep"]} {name} IoU {100 * val:.1f}', fontsize=7)
            ax[r, 2].imshow(d['gt'], cmap='gray')
            ax[r, 2].set_title('query mask', fontsize=7)
            ax[r, 3].imshow(d['E'], cmap='magma', vmax=float(np.quantile(d['E'], 0.99)))
            ax[r, 3].set_title('colour edges', fontsize=7)
            for a in ax[r]:
                a.axis('off')
        fig.tight_layout()
        fig.savefig(os.path.join(cfg.out, f'panels_{k.replace("/", "_")}.png'), dpi=110)
        plt.close(fig)


def boundary_band(gt, r):
    g = gt.float()[None, None]
    dil = F.max_pool2d(g, 2 * r + 1, 1, r)
    ero = 1 - F.max_pool2d(1 - g, 2 * r + 1, 1, r)
    return (dil - ero)[0, 0] > 0


def ep_iou(pred, gt, valid):
    p, g = pred.bool() & valid.bool(), gt.bool() & valid.bool()
    u = (p | g).sum().item()
    return (p & g).sum().item() / u if u else float('nan')




if __name__ == '__main__':
    main()
