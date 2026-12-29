"""From tokens to pixels: the guided filter that upsamples the score with the query as guide, and hole filling."""
import torch
import torch.nn.functional as F


def box(x, r):
    """mean filter of radius r on [H, W]."""
    return F.avg_pool2d(x[None, None], 2 * r + 1, 1, r, count_include_pad=False)[0, 0]


def guided_filter(I, p, r, eps):
    """He et al. 2010 guided filter, grey guide I [H, W] in [0, 1], input p [H, W]: edge-aware smoothing of p."""
    mI, mp = box(I, r), box(p, r)
    cov = box(I * p, r) - mI * mp
    var = box(I * I, r) - mI * mI
    a = cov / (var + eps)
    b = mp - a * mI
    return box(a, r) * I + box(b, r)


def fill_holes(mask, max_frac):
    """fill background holes inside the mask: background components (4-connected) that do not touch the image
    border and cover at most max_frac of the image."""
    from scipy import ndimage
    import numpy as np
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
