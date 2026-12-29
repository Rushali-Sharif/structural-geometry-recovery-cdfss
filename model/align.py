"""Support-to-query alignment (Section 3.2): mutual nearest-neighbour pairs, an orthogonal map in the top-r PCA
subspace of the joint tokens, and the ridge map alignment-EM refits (Section 3.4)."""
import torch
import torch.nn.functional as F

from .config import RIDGE_LAM


def pca_basis(X, r, seed=0):
    """top-r principal directions of the pooled (centred) rows X -> mean [C], V [C, r]."""
    m = X.mean(0)
    r = min(r, X.shape[0] - 1, X.shape[1])
    torch.manual_seed(seed)
    _, _, V = torch.pca_lowrank(X - m, q=r, center=False, niter=4)
    return m, V[:, :r]


def mutual_nn_pairs(A, B):
    """cross-set mutual nearest neighbours of unit rows A [na, C], B [nb, C] -> (ia, ib)."""
    sim = A @ B.t()
    ab = sim.argmax(1)
    ba = sim.argmax(0)
    ia = torch.nonzero(ba[ab] == torch.arange(A.shape[0], device=A.device)).reshape(-1)
    return ia, ab[ia]


def procrustes(X, Y):
    """orthogonal R minimising |X R - Y| (rows paired)."""
    U, _, Vt = torch.linalg.svd((X.t() @ Y).double())
    return (U @ Vt).to(X.dtype)


def ridge_map(X, Y, lam_frac=RIDGE_LAM):
    """linear A minimising |X A - Y|^2 + lam |A - I|^2 (a linear map pulled toward the identity),
    lam = lam_frac * trace(X'X) / r."""
    Xd, Yd = X.double(), Y.double()
    r = Xd.shape[1]
    lam = lam_frac * float((Xd * Xd).sum()) / r
    I = torch.eye(r, dtype=Xd.dtype, device=Xd.device)
    return torch.linalg.solve(Xd.t() @ Xd + lam * I, Xd.t() @ Yd + lam * I).to(X.dtype)


def apply_map(Zs, xs, V, R_rows):
    """move the support tokens inside the PCA subspace: R_rows is one [r, r] map, or one per support token
    [ns, r, r] (alignment-EM with a map per support image)."""
    if R_rows.dim() == 2:
        rot = xs @ R_rows
    else:
        rot = torch.bmm(xs[:, None], R_rows)[:, 0]
    return F.normalize(Zs + (rot - xs) @ V.t(), dim=1)


def align_support(Zs, Zq, cfg, seed):
    """the orthogonal map fitted on the mutual-NN pairs -> (aligned support tokens, pairs and coordinates)."""
    m, V = pca_basis(torch.cat([Zs, Zq]), cfg.proc_r, seed)
    xs, xq = (Zs - m) @ V, (Zq - m) @ V
    ia, ib = mutual_nn_pairs(Zs, Zq)
    R = procrustes(xs[ia], xq[ib]) if ia.numel() >= 3 else torch.eye(V.shape[1], device=Zs.device)
    return apply_map(Zs, xs, V, R), {'V': V, 'xs': xs, 'xq': xq, 'ia': ia, 'ib': ib}
