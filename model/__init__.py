"""Structural Geometry Recovery (SGR) for training-free CD-FSS, and V7 (SGR + SAM3).

    model/config.py     every setting and its provenance; the method's command-line options
    model/backbones.py  frozen DINOv3 / DINOv2 / ResNet-50 and the hypercolumn features
    model/align.py      mutual-NN pairs, PCA subspace, orthogonal map, ridge map
    model/score.py      the ranking score: seed direction + best match
    model/graph.py      the query graph and its low-pass filter
    model/size.py       40 nested candidates, query and support judges, expected-IoU size
    model/refine.py     guided filter to pixels, hole filling
    model/sgr.py        one episode of SGR (arm bayu_aemlins_fill) and its posterior
    model/v7.py         SAM3 proposes, SGR's posterior chooses (arm bayu_s3v7_fill)
"""
from .config import ARMS, SGR_ARM, V7_ARM, add_method_args
from .backbones import build_backbone
from .refine import fill_holes
from .sgr import sgr_episode

__all__ = ['ARMS', 'SGR_ARM', 'V7_ARM', 'add_method_args', 'build_backbone', 'fill_holes', 'sgr_episode']
