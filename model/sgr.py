"""SGR: Structural Geometry Recovery, one episode (Section 3; arm bayu_aemlins_fill).

    rank       align the support to the query on mutual-NN pairs, score the query (direction + best match),
               smooth the score on the query's own graph                                     (Sections 3.1-3.2)
    calibrate  40 nested size candidates, weighed by a query judge and a support judge; the size maximises the
               expected IoU under that belief                                                (Section 3.3)
    re-align   alignment-EM: refit the map on the pairs that agree with the current cut (ridge map, one per support
               image), re-score, re-cut; two rounds                                          (Section 3.4)
    refine     guided filter to pixels, cut at the chosen size, small background holes filled

Nothing is trained; the query mask is never read. `sgr_episode` also returns the posterior over the 40 candidates,
which V7 (model/v7.py) uses to choose among SAM3's instances.
"""
import numpy as np
import torch

from .align import align_support, apply_map, ridge_map
from .backbones import features
from .config import AEM_ITERS, BAY_GRID, LEVELS, MIN_PAIRS, PS_MIN
from .graph import query_eig, query_graph, smoother
from .ops import down_mask, ranks, tok, upsample
from .refine import fill_holes, guided_filter
from .score import knn_from_sim, ranking_score, seed_direction
from .size import cut_labels, decisiveness, expected_iou_size, level_sets, query_judge, support_judge

RGB_MEAN = (0.485, 0.456, 0.406)
RGB_STD = (0.229, 0.224, 0.225)


class Episode:
    """what one episode computes once: features, support labels on the token grid, the query graph and its
    eigenvectors, the grey query image (guided filter) and the first alignment."""

    @torch.no_grad()
    def __init__(self, net, x, ms, H, W, cfg, ep_seed):
        self.cfg, self.H, self.W, self.ep_seed = cfg, H, W, ep_seed
        mean = torch.tensor(RGB_MEAN, device=x.device)[:, None, None]
        std = torch.tensor(RGB_STD, device=x.device)[:, None, None]
        self.grey = (x[0] * std + mean).clamp(0, 1).mean(0)
        z_graph, z = features(net, x, cfg.scale)                 # x = [query, support_1 .. support_K]
        self.size = z.shape[-2:]
        self.Zq, self.Zs = tok(z[:1]), tok(z[1:])
        self.ys = down_mask(ms, self.size).reshape(-1)
        self.n_img = ms.shape[0]
        self.Wq, _ = query_graph(tok(z_graph[:1]), cfg.ncut_k, cfg.tau)
        mu, U = query_eig(self.Wq)
        self.smooth = smoother(U, mu, cfg.alpha)
        self.Zs_al, self.pairs = align_support(self.Zs, self.Zq, cfg, ep_seed)

    @torch.no_grad()
    def decide(self, Zs2):
        """rank and calibrate with the support tokens Zs2 (aligned) -> dict(mask, smoothed score v10, size f,
        candidate shares fr, belief w, guided score Gf)."""
        cfg, Zq, ys = self.cfg, self.Zq, self.ys
        plain = Zq @ Zs2.t()
        d = seed_direction(Zq, Zs2, ys, plain, cfg)
        a_q, Ns, yh = knn_from_sim(plain, ys, cfg.xknn_k)
        v = ranking_score(Zq, ys, d, plain).reshape(-1).float()
        v10 = self.smooth(v)
        _, B = level_sets(v, LEVELS)                             # the judges see the candidates of the raw score
        _, B10 = level_sets(v10, LEVELS)                         # the cut is made on the smoothed score
        fr = B10.float().mean(1)
        rn = ranks(query_judge(B, self.Wq))
        rx = ranks(support_judge(B, a_q, Ns, yh))
        g = decisiveness(plain, ys, cfg.xknn_k, Zq.shape[0])
        w = (torch.exp(-rn / 2) + g * torch.exp(-rx / 2)).cpu().numpy()
        f = float(np.clip(expected_iou_size(fr.cpu().numpy(), w), BAY_GRID[0], BAY_GRID[-1]))
        t = torch.quantile(v10, float(np.clip(1 - f, 0, 1)))
        Gf = guided_filter(self.grey, upsample(v10.reshape(self.size), (self.H, self.W)), cfg.gf_r, cfg.gf_eps)
        return dict(m=Gf > t, v10=v10, f=f, fr=fr, w=w, Gf=Gf)

    @torch.no_grad()
    def alignment_em(self, res):
        """keep the mutual-NN pairs whose support label agrees with the query side of the current cut, refit
        a ridge map on them (one per support image with at least PS_MIN kept pairs), re-decide; AEM_ITERS rounds."""
        P, ysb = self.pairs, self.ys >= 0.5
        img_of = torch.arange(self.Zs.shape[0], device=self.Zs.device) // (self.Zs.shape[0] // self.n_img)
        for _ in range(AEM_ITERS):
            yq_hat = cut_labels(res['v10'], res['f'])
            ok = ysb[P['ia']] == yq_hat[P['ib']]
            if int(ok.sum()) < MIN_PAIRS:
                break
            X, Y = P['xs'][P['ia'][ok]], P['xq'][P['ib'][ok]]
            M = ridge_map(X, Y)
            if self.n_img > 1:
                own = img_of[P['ia'][ok]]
                Ms = M[None].expand(self.n_img, -1, -1).clone()
                for i in range(self.n_img):
                    sel = own == i
                    if int(sel.sum()) >= PS_MIN:
                        Ms[i] = ridge_map(X[sel], Y[sel])
                M = Ms[img_of]
            res = self.decide(apply_map(self.Zs, P['xs'], P['V'], M))
        return res


@torch.no_grad()
def sgr_episode(net, x, ms, H, W, cfg, ep_seed):
    """one episode -> (SGR's mask [H, W] bool, holes filled; the posterior SGR's last decision used).
    x: [1 + K, 3, 400, 400] query then supports (ImageNet-normalised); ms: [K, 400, 400] support masks."""
    ep = Episode(net, x, ms, H, W, cfg, ep_seed)
    res = ep.alignment_em(ep.decide(ep.Zs_al))
    post = dict(Gf=res['Gf'].float(), v10=res['v10'].float().reshape(-1), fr=res['fr'].float(),
                w=np.asarray(res['w'], np.float64), same=1)
    return fill_holes(res['m'], cfg.fill_frac), post
