"""Calibration (Section 3.3): 40 nested size candidates, two judges, and the size that maximises the expected IoU
under their belief."""
import numpy as np
import torch

from .config import BAY_GRID, DECISIVE, EPS
from .score import knn_from_sim


def level_sets(s, fracs):
    """the nested candidates: for each share f, the tokens above the (1 - f) quantile of s."""
    v = s.reshape(-1).float()
    thr = torch.quantile(v, torch.tensor([1 - f for f in fracs], device=v.device, dtype=v.dtype))
    return thr, (v[None] > thr[:, None]).float()


def query_judge(B, W):
    """normalised cut of each candidate on the query graph (higher = better)."""
    d = W.sum(1)
    cut = ((B @ W) * (1 - B)).sum(1)
    return -(cut / (B @ d).clamp(min=EPS) + cut / ((1 - B) @ d).clamp(min=EPS))


def support_judge(B, a_q, Ns, yh):
    """agreement of each candidate with the support's nearest-neighbour votes (higher = better)."""
    nf, nb = B.sum(1).clamp(min=1), (1 - B).sum(1).clamp(min=1)
    q_side = 0.5 * ((B @ a_q) / nf + ((1 - B) @ (1 - a_q)) / nb)
    frac = B[:, Ns].mean(-1)
    fg, bg = yh.bool(), ~yh.bool()
    s_fg = frac[:, fg].mean(1) if fg.any() else torch.full_like(nf, 0.5)
    s_bg = (1 - frac[:, bg]).mean(1) if bg.any() else torch.full_like(nf, 0.5)
    return 0.5 * q_side + 0.25 * (s_fg + s_bg)


def decisiveness(sim, ys, k, n_query):
    """g = 1 - prod_k (1 - g_k): g_k is the share of query tokens whose nearest tokens in support image k vote
    decisively, so one decisive support suffices (Section 3.5)."""
    lo, hi = DECISIVE
    hw = n_query
    return 1.0 - float(np.prod([1.0 - float(((a <= lo) | (a >= hi)).float().mean()) for a in
                                (knn_from_sim(sim[:, j * hw:(j + 1) * hw], ys[j * hw:(j + 1) * hw], k)[0]
                                 for j in range(sim.shape[1] // hw))]))


def expected_iou_size(fracs, w):
    """the size f in BAY_GRID maximising sum_j w_j min(f, f_j) / max(f, f_j)."""
    a = np.asarray(fracs, float)
    w = np.asarray(w, float) / np.sum(w)
    return float(BAY_GRID[int(np.argmax([(w * np.minimum(f, a) / np.maximum(f, a)).sum() for f in BAY_GRID]))])


def cut_labels(v10, f):
    """the query tokens inside the cut: the top round(f * N) of the smoothed score."""
    k = max(1, min(v10.numel() - 1, int(round(f * v10.numel()))))
    lab = torch.zeros(v10.numel(), dtype=torch.bool, device=v10.device)
    lab[torch.argsort(v10, descending=True)[:k]] = True
    return lab
