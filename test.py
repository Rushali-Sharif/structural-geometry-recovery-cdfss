r""" Training-free cross-domain few-shot segmentation: testing code (PATNet protocol)

Episodes come from PATNet's own loaders (data/*.py) and IoU from PATNet's own Evaluator / AverageMeter
(common/), so the benchmark is exactly PATNet's. The method (model/cdfss_method.py) is frozen and training-free:
no checkpoint is loaded and no parameter is learned; every quantity is estimated per episode.

Usage (run from the repository root, PATNet reads data/splits relative to it):
    python test.py --datapath ../CDFSL --benchmark deepglobe --nshot 1
    python test.py --datapath ../CDFSL --benchmark all --nshot 1 5 --variants glob bayu bayu_fill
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

from common.logger import Logger, AverageMeter          # noqa: E402  (PATNet)
from common.evaluation import Evaluator                  # noqa: E402  (PATNet)
from common import utils                                 # noqa: E402  (PATNet)
from data.dataset import FSSDataset                      # noqa: E402  (PATNet)
import model.cdfss_method as M                           # noqa: E402  (the method)

BENCHMARKS = ['fss', 'deepglobe', 'isic', 'lung']


def method_cfg(argv):
    """the method's own defaults and options (model/cdfss_method.py's argument parser), without running its main."""
    got = {}
    run = M.evaluate
    M.evaluate = lambda cfg: got.setdefault('cfg', cfg)
    old = sys.argv
    sys.argv = [old[0]] + argv
    try:
        M.main()
    finally:
        sys.argv, M.evaluate = old, run
    return got['cfg']


def build_test_dataset(benchmark, datapath, nshot, episodes):
    """PATNet's dataset class for the benchmark; DeepGlobe / ISIC / Lung take the number of episodes."""
    cls = FSSDataset.datasets[benchmark]
    if benchmark == 'fss':
        return cls(datapath, fold=0, transform=FSSDataset.transform, split='test', shot=nshot)
    return cls(datapath, fold=0, transform=FSSDataset.transform, split='test', shot=nshot, num=episodes)


@torch.no_grad()
def test(net, dataset, nshot, cfg, seed, max_episodes, log_every):
    """one benchmark / shot / seed: PATNet's sampling order, every variant scored by PATNet's meters."""
    utils.fix_randseed(seed)                              # PATNet test.py: fix_randseed(0) before the loop
    meters = {v: AverageMeter(dataset) for v in cfg.variants}
    idxs = M.episode_indices(dataset.benchmark, len(dataset), max_episodes)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if dev.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    recs, secs = [], []
    t0 = time.time()
    for i, idx in enumerate(idxs):
        batch = dataset[idx]                              # = PATNet's DataLoader with shuffle off, one episode
        q, s = batch['query_img'].to(dev), batch['support_imgs'].to(dev)
        ms = batch['support_masks'].to(dev)
        H, W = batch['query_mask'].shape
        if dev.type == 'cuda':
            torch.cuda.synchronize()
        tp = time.time()
        preds = M.predict(net, torch.cat([q[None], s]), ms, H, W, cfg, seed * 100003 + i)
        if dev.type == 'cuda':
            torch.cuda.synchronize()
        secs.append(time.time() - tp)
        rec = {'ep': i, 'class_id': int(batch['class_id']), 'sec': secs[-1]}
        eb = {'query_mask': batch['query_mask'][None].to(dev)}
        if 'query_ignore_idx' in batch:
            eb['query_ignore_idx'] = batch['query_ignore_idx'][None].to(dev)
        cid = batch['class_id'].view(1).to(dev)
        for v in cfg.variants:
            inter, union = Evaluator.classify_prediction(preds[v][None].float(), eb)
            meters[v].update(inter, union, cid, loss=None)
            rec[f'{v}/I'], rec[f'{v}/U'] = inter[1].item(), union[1].item()   # foreground; for paired comparisons
        recs.append(rec)
        if (i + 1) % log_every == 0 or i + 1 == len(idxs):
            m, f = meters[cfg.variants[0]].compute_iou()
            print(f'  {dataset.benchmark} {nshot}-shot seed {seed} [{i + 1}/{len(idxs)}] '
                  f'{cfg.variants[0]} mIoU {m.item():.2f} FB-IoU {f.item():.2f} ({time.time() - t0:.0f}s)', flush=True)
    if max_episodes > 0:
        # a screen samples only some classes (FSS: about one in five); PATNet's meter would count every unseen class
        # as IoU 0, so for screens the average is over the classes actually sampled. The full protocol samples every
        # class and uses PATNet's meter unchanged.
        for mt in meters.values():
            seen = (mt.union_buf[1] > 0).nonzero().flatten()
            mt.class_ids_interest = seen[torch.isin(seen, torch.as_tensor(list(dataset.class_ids), device=seen.device))]
    res = {v: [x.item() for x in meters[v].compute_iou()] for v in cfg.variants}
    cost = {'sec_median': float(np.median(secs)), 'sec_mean': float(np.mean(secs)), 'episodes': len(secs),
            'peak_gpu_gib': torch.cuda.max_memory_allocated() / 2**30 if dev.type == 'cuda' else None,
            'device': torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu'}
    print(f'  [cost] {dataset.benchmark} {nshot}-shot seed {seed}: predict() median {cost["sec_median"]:.2f} s/episode, '
          f'peak GPU memory {cost["peak_gpu_gib"] or float("nan"):.2f} GiB ({cost["device"]})', flush=True)
    return res, cost, recs


def main():
    ap = argparse.ArgumentParser(description='Training-free CD-FSS testing (PATNet protocol)')
    ap.add_argument('--datapath', type=str, default='../CDFSL',
                    help='folder holding Deepglobe/, ISIC/, FSS-1000/, LungSegmentation/ (PATNet layout)')
    ap.add_argument('--benchmark', nargs='+', default=['all'], choices=BENCHMARKS + ['all'])
    ap.add_argument('--nshot', nargs='+', type=int, default=[1, 5])
    ap.add_argument('--seeds', nargs='+', type=int, default=[0], help='PATNet uses seed 0')
    ap.add_argument('--episodes', type=int, default=1200,
                    help='episodes per DeepGlobe / ISIC / Lung run (PATNet code default 600; FSS always uses all 2400 test queries)')
    ap.add_argument('--max_episodes', type=int, default=0, help='0 = every episode; >0 = quick screen')
    ap.add_argument('--variants', nargs='+', default=['glob', 'bayu', 'bayu_fill'])
    ap.add_argument('--backbone', default='dinov2', choices=['dinov2', 'resnet50', 'dinov3_timm', 'dinov3'])
    ap.add_argument('--logpath', type=str, default='./logs')
    ap.add_argument('--log_every', type=int, default=100)
    ap.add_argument('--match_taps', nargs=3, type=int, default=None,
                    help='blocks for support-query matching (DINOv3 final: 12 12 12); the query graph keeps the default hypercolumn')
    a, method_args = ap.parse_known_args()

    cfg = method_cfg(method_args + ['--backbone', a.backbone, '--variants'] + a.variants)
    M.MATCH_TAPS = a.match_taps                           # set after the method's parser, which does not know it
    print(f'[features] backbone {a.backbone}, scale {cfg.scale}; matching blocks: {a.match_taps or "default hypercolumn"}', flush=True)
    benches = BENCHMARKS if 'all' in a.benchmark else a.benchmark
    os.makedirs(a.logpath, exist_ok=True)
    Evaluator.initialize()
    FSSDataset.initialize(img_size=cfg.img_size, datapath=a.datapath)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = M.build_backbone(a.backbone, cfg).to(dev).eval()
    net.all_layers = False
    results = {}
    for seed in a.seeds:
        for bench in benches:
            for nshot in a.nshot:
                key = f'{a.backbone}_{bench}_{nshot}shot_s{seed}'
                path = os.path.join(a.logpath, key + '.json')
                if os.path.exists(path):
                    results[key] = json.load(open(path))
                    print(f'[skip] {key} (done; delete {path} to recompute)')
                    continue
                ds = build_test_dataset(bench, a.datapath, nshot, a.episodes)
                res, cost, recs = test(net, ds, nshot, cfg, seed, a.max_episodes, a.log_every)
                json.dump(res, open(path, 'w'), indent=1)
                json.dump(cost, open(path[:-5] + '_cost.json', 'w'), indent=1)
                np.savez_compressed(path[:-5] + '_episodes.npz', recs=np.array(recs, dtype=object))
                results[key] = res
                print(f'[done] {key}: ' + '  '.join(f'{v} mIoU {r[0]:.2f} / FB {r[1]:.2f}' for v, r in res.items()))
    print('\n' + '#' * 100 + f'\nmIoU (PATNet protocol) | backbone {a.backbone}')
    for seed in a.seeds:
        for nshot in a.nshot:
            hdr = ''.join(f'{b:>11s}' for b in benches)
            print(f'\nseed {seed}, {nshot}-shot{"":10s}' + hdr + f'{"mean":>9s}')
            for v in cfg.variants:
                vals = [results[f'{a.backbone}_{b}_{nshot}shot_s{seed}'][v][0] for b in benches]
                print(f'{v:28s}' + ''.join(f'{x:11.2f}' for x in vals) + f'{sum(vals) / len(vals):9.2f}')


if __name__ == '__main__':
    main()
