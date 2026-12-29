r"""V7: SAM3 proposes, SGR's posterior chooses (Section 3.6; arm bayu_s3v7_fill). The PATNet protocol: no class name.

Per episode and for EVERY support image k (1-shot: one, 5-shot: five), one 1008 x 1008 canvas: support k on top (60%
of the height), the query below (FSS-SAM3's layout). SAM3 sees the canvas once and is prompted with one positive box,
the bounding box of support k's largest mask component. An instance belongs to the query if at least half of its
pixels lie in the query half; it is resized to the query and kept with SAM3's confidence. The instances of all
supports are pooled.

SGR's posterior per pixel: p(x) = sum_j w_j [Gf(x) > t_j] / sum_j w_j over its 40 candidates (w = the two judges'
belief, t_j the candidates' thresholds on the smoothed score, Gf the guided score), from model.sgr.sgr_episode.

V7 keeps every instance with SAM3 confidence >= 0.3 whose mean posterior is >= 1/2 (at most MAXC instances per
support, most confident first); the output is their union, holes filled. If none is kept, the band fallback: SAM3's
instances with confidence >= 0.5 that are the same object as SGR's mask M (overlap >= half of the smaller of the two)
relabel only a band of half-width max(2, 0.5 sqrt(|M| / pi)) px around M's edge; outside the band M is kept.

SAM3: bash scripts/install_sam3.sh. The weights (huggingface.co/facebook/sam3) are gated: request access, then export
HF_TOKEN (on Kaggle a secret named HF_TOKEN is read), or pass --sam3_ckpt.
"""
import contextlib
import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

CANVAS = 1008           # SAM3's input size
SPLIT = 0.6             # support on top (60% of the canvas height), query below
IN_QUERY = 0.5          # an instance belongs to the query if at least half of its pixels lie in the query half
CAND_SCORE = 0.1        # lowest confidence SAM3 returns
VOTE_SCORE = 0.3        # V7: lowest SAM3 confidence of an instance that may be kept
VOTE = 0.5              # V7: an instance is kept if SGR's mean posterior inside it is at least this
MAXC = 60               # V7 reads at most this many instances per support (most confident first)
BAND_SCORE = 0.5        # band fallback: SAM3's own default confidence
ACC_COVER = 0.5         # band fallback: an instance is the same object as M if their overlap is >= half the smaller
EXT_BETA = 0.5          # band fallback: half-width as a share of M's equivalent radius sqrt(|M| / pi)


def load(ckpt=None, dev='cuda', thr=CAND_SCORE, noflash=False):
    """SAM3 image model + processor, in fp32 (as in every development run). SAM3 fuses its ViT MLP's first layer in
    bf16; it is replaced by the same linear + activation in the caller's dtype. On GPUs older than Ampere (or with
    noflash) the decoder's forced flash-attention context is disabled."""
    if not hasattr(torch.jit, 'script'):                 # very new PyTorch: TorchScript gone; SAM3 only decorates with it
        torch.jit.script = lambda f=None, *a, **k: f
    try:
        import sam3
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor
        import sam3.model.decoder as s3dec
        import sam3.model.vitdet as s3vit
    except ImportError as e:
        raise SystemExit(f'[sam3] cannot import SAM3 ({e}). Install it first: bash scripts/install_sam3.sh')

    def _addmm_act_any(activation, linear, mat1):
        y = linear(mat1)
        return F.relu(y) if activation in (F.relu, torch.nn.ReLU) else F.gelu(y)
    s3vit.addmm_act = _addmm_act_any
    if noflash or (torch.cuda.is_available() and torch.cuda.get_device_properties(0).major < 8):
        s3dec.sdpa_kernel = lambda *a, **k: contextlib.nullcontext()
    bpe = os.path.join(os.path.dirname(sam3.__file__), 'assets', 'bpe_simple_vocab_16e6.txt.gz')
    if ckpt is None and not os.environ.get('HF_TOKEN'):
        try:                                             # Kaggle: a secret named HF_TOKEN
            from kaggle_secrets import UserSecretsClient
            os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')
        except Exception:
            print('[sam3] no HF_TOKEN set: the facebook/sam3 weights are gated, the download may fail '
                  '(export HF_TOKEN=<read token>, or pass --sam3_ckpt /path/to/sam3.pt)')
    try:
        model = build_sam3_image_model(bpe_path=bpe, device=str(dev), checkpoint_path=ckpt, load_from_HF=ckpt is None)
    except Exception as e:
        msg = str(e)
        if any(k_ in msg for k_ in ('401', '403', 'gated', 'Gated', 'authorized', 'Access to model')):
            raise SystemExit('[sam3] the weights are gated: request access at huggingface.co/facebook/sam3, then '
                             f'export HF_TOKEN=<read token> (or pass --sam3_ckpt). Error: {msg[:300]}')
        raise
    return Sam3Processor(model, device=str(dev), confidence_threshold=thr)


def _pil(img_t):
    mean = torch.tensor([0.485, 0.456, 0.406], device=img_t.device)[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=img_t.device)[:, None, None]
    a = ((img_t.float() * std + mean).clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(a)


def _box(m):
    """bounding box (x0, y0, x1, y1) of the largest 8-connected component of a bool mask, or None"""
    from scipy import ndimage
    lab, n = ndimage.label(m, structure=np.ones((3, 3)))
    if n == 0:
        return None
    sz = np.bincount(lab.ravel())
    sz[0] = 0
    ys_, xs_ = np.nonzero(lab == int(sz.argmax()))
    return int(xs_.min()), int(ys_.min()), int(xs_.max()) + 1, int(ys_.max()) + 1


def _crop(st, sp, H, W, dev):
    """query-half instances of a SAM3 state, resized to the query, best first: ([H x W bool], [confidence])."""
    P = st['masks_logits'][:, 0].float()                 # n x C x C probabilities (the processor applies the sigmoid)
    sc = st['scores'].float().reshape(-1)
    masks, scores = [], []
    for k in torch.argsort(sc, descending=True).tolist():
        pk = P[k]
        tot = float((pk > 0.5).sum())
        if tot == 0:
            continue
        q = pk[sp:, :]
        if float((q > 0.5).sum()) / tot < IN_QUERY:
            continue
        qm = F.interpolate(q[None, None], size=(H, W), mode='bilinear', align_corners=False)[0, 0] > 0.5
        if int(qm.sum()) > 0:
            masks.append(qm.to(dev))
            scores.append(float(sc[k]))
    return masks, scores


@torch.no_grad()
def box_prompt(proc, q_img, s_img, s_mask, H, W, amp='none'):
    """one support: one canvas, one box prompt -> (query instances [H x W bool], their confidences)."""
    C = CANVAS
    sp = int(C * SPLIT)
    rp = C - sp
    canvas = Image.new('RGB', (C, C), (0, 0, 0))
    canvas.paste(_pil(s_img).resize((C, sp), Image.BILINEAR), (0, 0))
    canvas.paste(_pil(q_img).resize((C, rp), Image.BILINEAR), (0, sp))
    m0 = s_mask.bool().cpu().numpy()
    bx = _box(m0)
    ctx = (torch.autocast('cuda', dtype=torch.bfloat16 if amp == 'bf16' else torch.float16) if amp in ('bf16', 'fp16')
           else contextlib.nullcontext())
    out = ([], [])
    with ctx:
        st = proc.set_image(canvas)
        if bx is not None:
            hs, ws = m0.shape
            x0, y0, x1, y1 = bx
            sx, sy = C / ws, sp / hs
            box = [((x0 + x1) / 2 * sx) / C, ((y0 + y1) / 2 * sy) / C, ((x1 - x0) * sx) / C, ((y1 - y0) * sy) / C]
            proc.reset_all_prompts(st)
            st = proc.add_geometric_prompt(box=box, label=True, state=st)
            out = _crop(st, sp, H, W, q_img.device)
    return out


def posterior(post):
    """SGR's posterior per pixel (H x W): the belief-weighted share of its 40 candidates that contain the pixel."""
    v10, fr, Gf = post['v10'], post['fr'], post['Gf']
    t = torch.quantile(v10, (1 - fr).clamp(0, 1).to(v10.dtype))
    L = Gf[None] > t[:, None, None]
    w = torch.as_tensor(post['w'], device=Gf.device, dtype=torch.float32)
    wn = w / w.sum().clamp(min=1e-12)
    return (wn[:, None, None] * L.float()).sum(0)


def band(M, masks, scores):
    """the fallback: SGR's mask M (bool H x W) relabelled by SAM3 inside a band around M's boundary."""
    from scipy import ndimage
    acc = [m for m, s_ in zip(masks, scores)
           if s_ >= BAND_SCORE and float((m & M).sum()) >= ACC_COVER * min(float(m.sum()), float(M.sum()))]
    if not acc or int(M.sum()) == 0:
        return M, 0
    A = torch.stack(acc).any(0)
    Mn = M.cpu().numpy().astype(bool)
    b = max(2.0, EXT_BETA * math.sqrt(Mn.sum() / math.pi))
    din = ndimage.distance_transform_edt(Mn)
    dout = ndimage.distance_transform_edt(~Mn)
    bnd = torch.from_numpy((Mn & (din <= b)) | (~Mn & (dout <= b))).to(M.device)
    return (M & ~bnd) | (bnd & A), len(acc)


@torch.no_grad()
def v7_episode(proc, q_img, s_imgs, s_masks, H, W, M, post, fill, fill_frac, amp='none'):
    """V7 for one episode. M = SGR's mask (bool H x W, holes filled); post = SGR's posterior (model.sgr.sgr_episode);
    fill = model.refine.fill_holes. Returns (V7's mask, info)."""
    ex_all, ex_cap = ([], []), ([], [])
    for k in range(s_imgs.shape[0]):                     # every support gets its own canvas; answers are pooled
        mk, sc = box_prompt(proc, q_img, s_imgs[k], s_masks[k], H, W, amp)
        ex_all[0].extend(mk)
        ex_all[1].extend(sc)
        ex_cap[0].extend(mk[:MAXC])
        ex_cap[1].extend(sc[:MAXC])
    p = posterior(post)
    b_, nacc = band(M, *ex_all)
    kept = [m for m, s_ in zip(*ex_cap) if s_ >= VOTE_SCORE and float(p[m].mean()) >= VOTE]
    out = fill(torch.stack(kept).any(0), fill_frac) if kept else fill(b_, fill_frac)
    info = {'s3_k': int(s_imgs.shape[0]), 's3_nex': len(ex_all[0]), 's3_nacc': nacc, 's3_nv7': len(kept),
            's3_post_same': int(post.get('same', 1))}
    return out, info
