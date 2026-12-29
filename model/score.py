"""The ranking score (Section 3.2): a direction from query tokens paired with confidently labelled
support tokens, plus a best-match term, both z-scored and averaged."""
import torch
import torch.nn.functional as F

from .ops import masked_max, protos_flat, zs


def mnn_from_sim(sim):
    ab = sim.argmax(1)
    ba = sim.argmax(0)
    ia = torch.nonzero(ba[ab] == torch.arange(sim.shape[0], device=sim.device)).reshape(-1)
    return ia, ab[ia]


def dir_from_seeds(Zq, fg_mask, bg_mask, pf_s, pb_s):
    """unit(mean of the foreground seeds) - unit(mean of the background seeds); an empty side falls back to its
    support prototype."""
    pf = F.normalize(Zq[fg_mask].mean(0), dim=0) if fg_mask.any() else pf_s
    pb = F.normalize(Zq[bg_mask].mean(0), dim=0) if bg_mask.any() else pb_s
    return pf - pb


def seed_direction(Zq, Zs, ys, sim, cfg):
    """the direction from the query tokens of the mutual-NN pairs whose support label is confident."""
    pf_s, pb_s = protos_flat(Zs, ys)
    ia, ib = mnn_from_sim(sim)
    lab = ys[ib]
    keep = (lab >= 1 - cfg.mnn_conf) | (lab <= cfg.mnn_conf)
    fg = torch.zeros(Zq.shape[0], dtype=torch.bool, device=Zq.device)
    bg = torch.zeros_like(fg)
    fg[ia[keep & (lab >= 0.5)]] = True
    bg[ia[keep & (lab < 0.5)]] = True
    return dir_from_seeds(Zq, fg, bg, pf_s, pb_s)


@torch.no_grad()
def ranking_score(Zq, ys, d, sim):
    """v = mean of z(<z_q, d>) and z(best match to support foreground - best match to background)."""
    fg_s = ys >= 0.5
    comp = {'dir': Zq @ d, 'pix': masked_max(sim, fg_s) - masked_max(sim, ~fg_s)}
    return torch.stack([zs(comp[p]) for p in ('dir', 'pix')]).mean(0)


def knn_from_sim(sim, ys, k):
    """support kNN votes: each query token's share of foreground among its k nearest support tokens (a_q), each
    support token's k nearest query tokens (Ns), and the hard support labels (yh)."""
    yh = (ys >= 0.5).float()
    a_q = yh[sim.topk(min(k, sim.shape[1]), dim=1).indices].mean(1)
    Ns = sim.t().topk(min(k, sim.shape[0]), dim=1).indices
    return a_q, Ns, yh
