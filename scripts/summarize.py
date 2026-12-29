"""Mean and SD over seeds of every finished run, per arm, benchmark and shot, as the paper reports them.

Usage: python scripts/summarize.py logs/v7_dinov3_timm_ep600_s*      (any folders written by test.py)
SD is the sample SD (n - 1). The average is the mean of the four benchmarks' seed means, printed only when all four have a result; the number
of seeds behind each cell is shown in brackets, so a cell with fewer seeds than the others stands out.
"""
import glob
import json
import os
import re
import sys

import numpy as np

BENCH = [('fss', 'FSS-1000'), ('deepglobe', 'DeepGlobe'), ('isic', 'ISIC'), ('lung', 'Chest X-ray')]
NAME = {'bayu_aemlins_fill': 'SGR', 'bayu_s3v7_fill': 'SGR + SAM3 (V7)'}
KEY = re.compile(r'^(?P<bb>.+)_(?P<bench>fss|deepglobe|isic|lung)_(?P<shot>\d+)shot_s(?P<seed>\d+)\.json$')


def main(folders):
    runs = {}                                            # (backbone, arm, bench, shot) -> {seed: mIoU}
    for d in folders:
        for p in glob.glob(os.path.join(d, '*.json')):
            m = KEY.match(os.path.basename(p))
            if not m:
                continue                                 # *_cost.json and other files
            for arm, (miou, _) in json.load(open(p)).items():
                runs.setdefault((m['bb'], arm, m['bench'], int(m['shot'])), {})[int(m['seed'])] = miou
    if not runs:
        sys.exit('no finished runs found in ' + ' '.join(folders))
    for bb in sorted({k[0] for k in runs}):
        print(f'\nbackbone {bb}: mIoU, mean +- SD over seeds [number of seeds]')
        print(f'{"":24s}{"shot":>5s}' + ''.join(f'{b:>20s}' for _, b in BENCH) + f'{"Average":>10s}   seeds')
        for arm in sorted({k[1] for k in runs if k[0] == bb}, key=lambda a: (a not in NAME, a)):
            for shot in sorted({k[3] for k in runs if k[0] == bb and k[1] == arm}):
                cells, means, seeds = [], [], set()
                for b, _ in BENCH:
                    v = runs.get((bb, arm, b, shot), {})
                    seeds |= set(v)
                    if v:
                        x = np.array(list(v.values()))
                        means.append(x.mean())
                        sd = f' +- {x.std(ddof=1):4.2f}' if len(x) > 1 else ''
                        cells.append(f'{x.mean():6.2f}{sd} [{len(x)}]')
                    else:
                        cells.append('--')
                avg = f'{np.mean(means):10.2f}' if len(means) == len(BENCH) else f'{"--":>10s}'
                print(f'{NAME.get(arm, arm):24s}{shot:>5d}' + ''.join(f'{c:>20s}' for c in cells) + avg +
                      '   ' + ' '.join(map(str, sorted(seeds))))


if __name__ == '__main__':
    main(sys.argv[1:] or sorted(glob.glob('logs/*')))
