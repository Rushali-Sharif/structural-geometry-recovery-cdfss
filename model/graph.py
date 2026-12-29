"""The query's own graph (Section 3.2, query-graph smoothing; Section 3.3, the query judge)."""
import torch

from .config import EPS


def knn_adj(X, k):
    s = X @ X.t()
    s2 = s.clone()
    s2.fill_diagonal_(-2)
    idx = s2.topk(min(k, s.shape[0] - 1), dim=1).indices
    A = torch.zeros_like(s, dtype=torch.bool).scatter_(1, idx, True)
    return A | A.t(), s


def sinkhorn_sym(W, iters=100):
    d = torch.ones(W.shape[0], device=W.device, dtype=W.dtype)
    for _ in range(iters):
        d = (d / (W @ d).clamp(min=EPS)).sqrt()
    return d[:, None] * W * d[None]


def query_graph(X, k, tau):
    """each query token joined to its k nearest neighbours, weights exp((cos - 1) / tau) -> (the Sinkhorn-balanced
    graph, used for smoothing and the query judge; the raw weights)."""
    A, sim = knn_adj(X, k)
    W = torch.where(A, torch.exp((sim - 1) / tau), torch.zeros_like(sim))
    return sinkhorn_sym(W), W


@torch.no_grad()
def query_eig(W):
    """full eigendecomposition of the symmetrised graph, eigenvalues descending -> (mu, U)."""
    Ws = 0.5 * (W + W.t())
    ev, U = torch.linalg.eigh(Ws.double())
    return ev.flip(0).float(), U.flip(1).float()


def smoother(U, mu, alpha):
    """low-pass filter on the query graph, v -> U diag(1 / (1 + alpha (1 - mu))) U^T v."""
    return lambda s: U @ ((U.t() @ s) / (1 + alpha * (1 - mu)))
