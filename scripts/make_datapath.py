"""Build PATNet's --datapath folder (Deepglobe/, ISIC/, FSS-1000/, LungSegmentation/) from wherever the datasets live,
with symlinks; nothing is copied. Each source may be the dataset folder itself or any parent of it.

Example (the msu2550 Kaggle datasets):
  python scripts/make_datapath.py --out /kaggle/working/CDFSL \
      --deepglobe /kaggle/input/datasets/msu2550/deepglobe-vae \
      --isic      /kaggle/input/datasets/msu2550/isic-vae \
      --fss       /kaggle/input/datasets/msu2550/fss-vae \
      --lung_src  "/kaggle/input/datasets/nikhilpandey360/chest-xray-masks-and-labels/data/Lung Segmentation"
"""
import argparse
import glob
import os
import re

# a file or folder that sits directly inside each PATNet dataset root
MARKERS = {'Deepglobe': os.path.join('1', 'test', 'origin'),
           'ISIC': 'ISIC2018_Task1-2_Training_Input',
           'FSS-1000': 'bus'}                 # a test-split class folder (the eval uses the same marker)


def find_root(base, marker, max_depth=4):
    base = base.rstrip('/')
    for cur, dirs, _ in os.walk(base, followlinks=True):
        if os.path.exists(os.path.join(cur, marker)):
            return cur
        if cur[len(base):].count(os.sep) >= max_depth:
            dirs[:] = []
    raise FileNotFoundError(f'no "{marker}" under {base}')


def link(src, dst):
    if os.path.lexists(dst):
        print(f'  {dst} exists, kept')
        return
    os.symlink(os.path.abspath(src), dst)
    print(f'  {dst} -> {src}')


def build_lung(src, dst):
    """CXR_png/<stem>.png + masks/<stem>_mask.png: PATNet maps a mask to its image by dropping 9 characters
    ('_mask.png'), so every mask is linked under that name (the Montgomery masks have no suffix in the source)."""
    os.makedirs(os.path.join(dst, 'CXR_png'), exist_ok=True)
    os.makedirs(os.path.join(dst, 'masks'), exist_ok=True)
    ok = 0
    for m in glob.glob(os.path.join(src, 'masks', '*.png')):
        stem = re.sub(r'_mask$', '', os.path.splitext(os.path.basename(m))[0])
        img = os.path.join(src, 'CXR_png', stem + '.png')
        if not os.path.isfile(img):
            continue
        for s, d in ((m, os.path.join(dst, 'masks', stem + '_mask.png')), (img, os.path.join(dst, 'CXR_png', stem + '.png'))):
            if not os.path.lexists(d):
                os.symlink(os.path.abspath(s), d)
        ok += 1
    print(f'  {dst}: {ok} image / mask pairs')


ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True)
ap.add_argument('--deepglobe')
ap.add_argument('--isic')
ap.add_argument('--fss')
ap.add_argument('--lung_src', help="the source 'Lung Segmentation' folder (CXR_png/ + masks/)")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
for name, src in (('Deepglobe', a.deepglobe), ('ISIC', a.isic), ('FSS-1000', a.fss)):
    if src:
        link(find_root(src, MARKERS[name]), os.path.join(a.out, name))
if a.lung_src:
    build_lung(a.lung_src, os.path.join(a.out, 'LungSegmentation'))
print(f'datapath ready: {a.out} -> ' + ', '.join(sorted(os.listdir(a.out))))
