"""Every setting SGR and V7 use, with where it came from.

Nothing here is fitted on a target domain. The method's own settings were fixed a priori or chosen on held-out
PASCAL classes 16-20; the two settings of V7's vote (SAM3 confidence 0.3, mean posterior 1/2) come from screening
runs that included the target domains (see the paper's protocol appendix).
"""
import numpy as np

EPS = 1e-6

# ---- size candidates and the expected-IoU decision (Section 3.3) -------------------------------------------------
LEVELS = list(np.geomspace(0.005, 0.9, 40))   # 40 nested candidates: the top 0.5% .. 90% of the query's tokens
BAY_GRID = np.geomspace(0.005, 0.95, 200)      # sizes the expected-IoU decision searches over
DECISIVE = (0.1, 0.9)                          # a query token's support-kNN vote is decisive if <= 0.1 or >= 0.9

# ---- alignment-EM (Section 3.4) -----------------------------------------------------------------------------------
AEM_ITERS = 2      # rounds of refit -> re-score -> re-cut
MIN_PAIRS = 3      # fewest agreeing pairs needed for a refit (else the current alignment is kept)
PS_MIN = 10        # fewest kept pairs for a support image to get its own map (K-shot), else the pooled map
RIDGE_LAM = 0.1    # ridge strength, as a share of the mean per-dimension energy of the support coordinates

# ---- the two arms this repository computes ------------------------------------------------------------------------
SGR_ARM = 'bayu_aemlins_fill'     # SGR alone: frozen DINOv3, ranking, Bayes-IoU size, alignment-EM, holes filled
V7_ARM = 'bayu_s3v7_fill'         # SGR + SAM3: SGR's posterior chooses among SAM3's instances (needs --sam3)
ARMS = (SGR_ARM, V7_ARM)


def add_method_args(ap):
    """the method's options; defaults are the original ones (DINOv3 runs pass --scale 1.28 --match_taps 12 12 12)."""
    g = ap.add_argument_group('method (SGR)')
    g.add_argument('--scale', type=float, default=2.0,
                   help='backbone input = native size x scale (DINOv3: 1.28 -> 512 px, 32 x 32 tokens; DINOv2: 2.0 -> 784 px)')
    g.add_argument('--match_taps', nargs=3, type=int, default=None,
                   help='blocks for support-query matching (DINOv3 final: 12 12 12); the query graph keeps blocks L/2, 3L/4, L')
    g.add_argument('--img_size', type=int, default=400, help="PATNet's image size")
    g.add_argument('--mnn_conf', type=float, default=0.25,
                   help='a mutual-NN pair seeds the direction if its support label is <= this or >= 1 - this')
    g.add_argument('--proc_r', type=int, default=32, help='dimensions of the PCA subspace the support is aligned in')
    g.add_argument('--ncut_k', type=int, default=10, help='neighbours per token in the query graph')
    g.add_argument('--tau', type=float, default=0.1, help='query-graph edge weight exp((cos - 1) / tau)')
    g.add_argument('--alpha', type=float, default=10.0, help='strength of the low-pass filter on the query graph')
    g.add_argument('--xknn_k', type=int, default=10, help='neighbours of the support judge (support kNN votes)')
    g.add_argument('--gf_r', type=int, default=8, help='guided filter radius (pixels)')
    g.add_argument('--gf_eps', type=float, default=1e-3, help='guided filter regulariser')
    g.add_argument('--fill_frac', type=float, default=0.05,
                   help='largest background hole filled, as a share of the image (chosen on PASCAL)')
    g.add_argument('--timm_name', default='vit_base_patch16_dinov3.lvd1689m',
                   help='timm model for --backbone dinov3_timm (no Hugging Face token needed)')
    g.add_argument('--dinov2_path', default='facebook/dinov2-base')
    g.add_argument('--dinov3_path', default='facebook/dinov3-vitb16-pretrain-lvd1689m')
    return ap
