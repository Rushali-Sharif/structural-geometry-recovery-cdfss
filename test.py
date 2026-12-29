r""" SGR and V7: testing code (PATNet protocol)

Episodes come from PATNet's own loaders (data/*.py) and IoU from PATNet's own Evaluator / AverageMeter (common/), so
the benchmark is exactly PATNet's. The method (model/) is frozen and training-free: no checkpoint is trained and no
parameter is learned; every quantity is estimated per episode. The query mask is read only by the meters.

Arms:  bayu_aemlins_fill  SGR alone (model/sgr.py)
       bayu_s3v7_fill     V7 = SGR + SAM3, SGR's posterior chooses among SAM3's instances (model/v7.py; needs --sam3)

Usage (run from the repository root, PATNet reads data/splits relative to it):
    python test.py --datapath ../CDFSL --backbone dinov3_timm --scale 1.28 --match_taps 12 12 12 \
        --benchmark all --nshot 1 5 --seeds 0 --episodes 600 --sam3
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

from common.logger import AverageMeter                   # noqa: E402  (PATNet)
from common.evaluation import Evaluator                  # noqa: E402  (PATNet)
from common import utils                                 # noqa: E402  (PATNet)
from data.dataset import FSSDataset                      # noqa: E402  (PATNet)
import model                                             # noqa: E402  (SGR)
from model import v7                                     # noqa: E402  (SGR + SAM3)

BENCHMARKS = ['fss', 'deepglobe', 'isic', 'lung']


def episode_indices(dom, n_total, max_episodes):
    """DeepGlobe / ISIC / Lung draw a random episode per index, so the first n is an unbiased subset. FSS is ordered by
    class, so a cap on FSS is spread evenly over the whole 240-class list."""
    if max_episodes <= 0 or max_episodes >= n_total:
        return list(range(n_total))
    if dom == 'fss':
        return sorted(set(np.linspace(0, n_total - 1, max_episodes).round().astype(int).tolist()))
    return list(range(max_episodes))


def build_test_dataset(benchmark, datapath, nshot, episodes):
    """PATNet's dataset class for the benchmark; DeepGlobe / ISIC / Lung take the number of episodes."""
    cls = FSSDataset.datasets[benchmark]
    if benchmark == 'fss':
        return cls(datapath, fold=0, transform=FSSDataset.transform, split='test', shot=nshot)
    return cls(datapath, fold=0, transform=FSSDataset.transform, split='test', shot=nshot, num=episodes)


@torch.no_grad()
def test(net, dataset, nshot, cfg, seed, max_episodes, log_every, arms, s3=None):
    """one benchmark / shot / seed: PATNet's sampling order, every arm scored by PATNet's meters.
    s3: None (SGR only), or {'proc', 'amp'} for V7."""
    utils.fix_randseed(seed)                              # PATNet test.py: fix_randseed(0) before the loop
    meters = {v: AverageMeter(dataset) for v in arms}
    idxs = episode_indices(dataset.benchmark, len(dataset), max_episodes)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if dev.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    recs, secs, secs3 = [], [], []
    t0 = time.time()
    for i, idx in enumerate(idxs):
        batch = dataset[idx]                              # = PATNet's DataLoader with shuffle off, one episode
        q, s = batch['query_img'].to(dev), batch['support_imgs'].to(dev)
        ms = batch['support_masks'].to(dev)
        H, W = batch['query_mask'].shape
        if dev.type == 'cuda':
            torch.cuda.synchronize()
        tp = time.time()
        sgr_mask, post = model.sgr_episode(net, torch.cat([q[None], s]), ms, H, W, cfg, seed * 100003 + i)
        preds = {model.SGR_ARM: sgr_mask}
        if dev.type == 'cuda':
            torch.cuda.synchronize()
        secs.append(time.time() - tp)
        rec = {'ep': i, 'class_id': int(batch['class_id']), 'sec': secs[-1]}
        if s3 is not None:                                # V7: SAM3 proposes, SGR's posterior chooses
            t3 = time.time()
            preds[model.V7_ARM], info3 = v7.v7_episode(s3['proc'], q, s, ms, H, W, sgr_mask.bool(), post,
                                                       model.fill_holes, cfg.fill_frac, s3['amp'])
            if dev.type == 'cuda':
                torch.cuda.synchronize()
            secs3.append(time.time() - t3)
            rec.update(info3, sec_sam3=secs3[-1])
        eb = {'query_mask': batch['query_mask'][None].to(dev)}
        if 'query_ignore_idx' in batch:
            eb['query_ignore_idx'] = batch['query_ignore_idx'][None].to(dev)
        cid = batch['class_id'].view(1).to(dev)
        for v in arms:
            inter, union = Evaluator.classify_prediction(preds[v][None].float(), eb)
            meters[v].update(inter, union, cid, loss=None)
            rec[f'{v}/I'], rec[f'{v}/U'] = inter[1].item(), union[1].item()   # foreground; for paired comparisons
        recs.append(rec)
        if (i + 1) % log_every == 0 or i + 1 == len(idxs):
            m, f = meters[arms[-1]].compute_iou()
            print(f'  {dataset.benchmark} {nshot}-shot seed {seed} [{i + 1}/{len(idxs)}] '
                  f'{arms[-1]} mIoU {m.item():.2f} FB-IoU {f.item():.2f} ({time.time() - t0:.0f}s)', flush=True)
    if max_episodes > 0:
        # a screen samples only some classes (FSS: about one in five); PATNet's meter would count every unseen class
        # as IoU 0, so for screens the average is over the classes actually sampled. The full protocol samples every
        # class and uses PATNet's meter unchanged.
        for mt in meters.values():
            seen = (mt.union_buf[1] > 0).nonzero().flatten()
            mt.class_ids_interest = seen[torch.isin(seen, torch.as_tensor(list(dataset.class_ids), device=seen.device))]
    res = {v: [x.item() for x in meters[v].compute_iou()] for v in arms}
    cost = {'sec_median': float(np.median(secs)), 'sec_mean': float(np.mean(secs)), 'episodes': len(secs),
            'sam3_sec_median': float(np.median(secs3)) if secs3 else None,
            'sam3_sec_mean': float(np.mean(secs3)) if secs3 else None,
            'peak_gpu_gib': torch.cuda.max_memory_allocated() / 2**30 if dev.type == 'cuda' else None,
            'device': torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu'}
    print(f'  [cost] {dataset.benchmark} {nshot}-shot seed {seed}: SGR median {cost["sec_median"]:.2f} s/episode'
          + (f', SAM3 step median {cost["sam3_sec_median"]:.2f} s/episode' if secs3 else '') +
          f', peak GPU memory {cost["peak_gpu_gib"] or float("nan"):.2f} GiB ({cost["device"]})', flush=True)
    return res, cost, recs


def main():
    ap = argparse.ArgumentParser(description='SGR and V7, training-free CD-FSS (PATNet protocol)')
    ap.add_argument('--datapath', type=str, default='../CDFSL',
                    help='folder holding Deepglobe/, ISIC/, FSS-1000/, LungSegmentation/ (PATNet layout)')
    ap.add_argument('--benchmark', nargs='+', default=['all'], choices=BENCHMARKS + ['all'])
    ap.add_argument('--nshot', nargs='+', type=int, default=[1, 5])
    ap.add_argument('--seeds', nargs='+', type=int, default=[0], help='PATNet uses seed 0')
    ap.add_argument('--episodes', type=int, default=1200,
                    help="episodes per DeepGlobe / ISIC / Lung run (PATNet's code default is 600; the paper uses 600); "
                         "FSS-1000 always uses every test query")
    ap.add_argument('--max_episodes', type=int, default=0, help='0 = every episode; >0 = quick check')
    ap.add_argument('--backbone', default='dinov2', choices=['dinov2', 'resnet50', 'dinov3_timm', 'dinov3'],
                    help='the paper: dinov3_timm with --scale 1.28 --match_taps 12 12 12')
    ap.add_argument('--logpath', type=str, default='./logs')
    ap.add_argument('--log_every', type=int, default=100)
    ap.add_argument('--sam3', action='store_true', help='also run V7 (SGR + SAM3); needs SAM3 (scripts/install_sam3.sh)')
    ap.add_argument('--sam3_ckpt', default=None, help='local sam3.pt (default: download the gated facebook/sam3)')
    ap.add_argument('--sam3_amp', default='none', choices=['none', 'bf16', 'fp16'],
                    help='SAM3 precision (every reported run used none = fp32)')
    ap.add_argument('--sam3_noflash', action='store_true',
                    help="disable SAM3's forced flash-attention context (use if the decoder fails on your GPU)")
    model.add_method_args(ap)
    cfg = ap.parse_args()

    arms = [model.SGR_ARM] + ([model.V7_ARM] if cfg.sam3 else [])
    print(f'[features] backbone {cfg.backbone}, scale {cfg.scale}; matching blocks: {cfg.match_taps or "default hypercolumn"}; '
          f'arms {arms}', flush=True)
    benches = BENCHMARKS if 'all' in cfg.benchmark else cfg.benchmark
    os.makedirs(cfg.logpath, exist_ok=True)
    Evaluator.initialize()
    FSSDataset.initialize(img_size=cfg.img_size, datapath=cfg.datapath)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = model.build_backbone(cfg.backbone, cfg).to(dev).eval()
    s3 = None
    if cfg.sam3:
        t_ = time.time()
        s3 = {'proc': v7.load(cfg.sam3_ckpt, dev, noflash=cfg.sam3_noflash), 'amp': cfg.sam3_amp}
        print(f'[sam3] loaded in {time.time() - t_:.0f}s; every support gets its own canvas (K-shot: answers pooled)',
              flush=True)
    results = {}
    for seed in cfg.seeds:
        for bench in benches:
            for nshot in cfg.nshot:
                key = f'{cfg.backbone}_{bench}_{nshot}shot_s{seed}'
                path = os.path.join(cfg.logpath, key + '.json')
                if os.path.exists(path):
                    results[key] = json.load(open(path))
                    print(f'[skip] {key} (done; delete {path} to recompute)')
                    continue
                ds = build_test_dataset(bench, cfg.datapath, nshot, cfg.episodes)
                res, cost, recs = test(net, ds, nshot, cfg, seed, cfg.max_episodes, cfg.log_every, arms, s3)
                json.dump(res, open(path, 'w'), indent=1)
                json.dump(cost, open(path[:-5] + '_cost.json', 'w'), indent=1)
                np.savez_compressed(path[:-5] + '_episodes.npz', recs=np.array(recs, dtype=object))
                results[key] = res
                print(f'[done] {key}: ' + '  '.join(f'{v} mIoU {r[0]:.2f} / FB {r[1]:.2f}' for v, r in res.items()))
    print('\n' + '#' * 100 + f'\nmIoU (PATNet protocol) | backbone {cfg.backbone}')
    for seed in cfg.seeds:
        for nshot in cfg.nshot:
            hdr = ''.join(f'{b:>11s}' for b in benches)
            print(f'\nseed {seed}, {nshot}-shot{"":10s}' + hdr + f'{"mean":>9s}')
            for v in arms:
                vals = [results[f'{cfg.backbone}_{b}_{nshot}shot_s{seed}'].get(v, [float('nan')])[0] for b in benches]
                print(f'{v:28s}' + ''.join(f'{x:11.2f}' for x in vals) + f'{sum(vals) / len(vals):9.2f}')


if __name__ == '__main__':
    main()
