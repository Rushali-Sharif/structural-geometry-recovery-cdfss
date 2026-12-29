"""Small tensor helpers shared by the method's steps."""
import torch
import torch.nn.functional as F

from .config import EPS


def tok(z):
    """[B, C, h, w] -> [B*h*w, C]"""
    return z.permute(0, 2, 3, 1).reshape(-1, z.shape[1])


def down_mask(m, size):
    """soft mask on the token grid (bilinear, align_corners=True)."""
    return F.interpolate(m[:, None].float(), size, mode='bilinear', align_corners=True)[:, 0]


def upsample(score, size):
    return F.interpolate(score[None, None], size, mode='bilinear', align_corners=True)[0, 0]


def protos_flat(Z, y):
    """Z [n, C] tokens, y [n] soft foreground labels -> unit foreground / background prototypes."""
    g = Z.mean(0)
    fg = (Z * y[:, None]).sum(0) / y.sum().clamp(min=EPS)
    bg = (Z * (1 - y)[:, None]).sum(0) / (1 - y).sum().clamp(min=EPS)
    if y.sum() < EPS:
        fg = g
    if (1 - y).sum() < EPS:
        bg = g
    return F.normalize(fg, dim=0), F.normalize(bg, dim=0)


def zs(v):
    """z-score over the query's tokens."""
    return (v - v.mean()) / v.std().clamp(min=EPS)


def masked_max(sim, m):
    return sim[:, m].max(1).values if m.any() else torch.zeros(sim.shape[0], device=sim.device)


def ranks(x):
    """rank of each entry, 0 = largest."""
    r = torch.empty_like(x)
    r[torch.argsort(-x)] = torch.arange(x.numel(), device=x.device, dtype=x.dtype)
    return r
