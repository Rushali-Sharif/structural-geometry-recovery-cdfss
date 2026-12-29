r"""SAM3 leads, SGR filters: the frozen concept segmenter SAM3 combined with the training-free method of
modules/cdfss_method.py (arm bayu_aemlins_fill, "SGR"). Nothing is trained and no setting is fitted on the targets; every
setting below was fixed before the runs that tested it (development rounds 40-46).

Per episode and for EVERY support image k (1-shot: one, 5-shot: five), one 1008 x 1008 canvas: support k on top (60% of
the height), the query below (FSS-SAM3's 1-shot layout). SAM3 sees the canvas once and is prompted
  box        one positive box: the bounding box of support k's largest mask component
  name + box the class name, then the class name and the same box (only when a class-name arm is asked for)
An instance belongs to the query if at least half of its pixels lie in the query half; it is resized to the query and
kept with SAM3's confidence (>= 0.1). The instances of all supports are pooled (5-shot: up to five answers per prompt).
SGR's size posterior per pixel: p = sum_j w_j [Gf > t_j] / sum_j w_j over its 40 level sets (w = its two judges'
weights, t_j the level thresholds, Gf the guided score), from cdfss_method.run_bay(ret='pool').

Arms. Box only (the PATNet protocol: no class name):
  sam3_only          SAM3 alone: union of the box instances at confidence >= 0.5 (FSS-SAM3 on our episodes)
  sam3_u03           SAM3 alone: union of the box instances at confidence >= 0.3
  bayu_s3ext_fill    band arm: SGR's mask M; box instances at >= 0.5 that are the same object as M (overlap >= half of the
                     smaller of the two) relabel a band of half-width max(2, 0.5 sqrt(|M| / pi)) px around M's edge;
                     outside the band M is kept. Holes filled.
  bayu_s3v7_fill     V7, SAM3 leads and SGR filters: union of the box instances at confidence >= 0.3 whose mean SGR
                     posterior is >= 0.5, holes filled; none kept -> the band arm.
Class name given (a different setting from the PATNet protocol; report it in its own rows):
  sam3_textex_only   SAM3 alone: union of the name + box instances at confidence >= 0.5
  bayu_s3tlead_fill  name lead: that union (holes filled) if SAM3 returns any instance, else the band arm
  bayu_s3n1_fill     N1: the name lead when SAM3 answers the name, else V7
Class names: FSS-1000 the class folder name (underscores -> spaces); DeepGlobe its own class order (folders 1-6: urban
land, agriculture land, rangeland, forest land, water, barren land); ISIC 'skin lesion'; Chest X-ray 'lung'.
SAM3: pip install --no-deps git+https://github.com/facebookresearch/sam3.git, then einops pycocotools ftfy==6.1.1 iopath
(scripts/install_sam3.sh). The weights (huggingface.co/facebook/sam3) are gated: request access, then export HF_TOKEN.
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
ONLY_SCORE = 0.5        # SAM3's own default confidence (sam3_only, band arm, name lead)
U03_SCORE = 0.3         # sam3_u03 and V7
ACC_COVER = 0.5         # band arm: an instance is the same object as M if their overlap is >= half of the smaller
EXT_BETA = 0.5          # band half-width as a share of M's equivalent radius sqrt(|M| / pi)
VOTE = 0.5              # V7: an instance is SGR-foreground if its mean posterior is at least this
MAXC = 60               # V7 / sam3_u03 / N1 read at most this many instances per prompt and support (most confident)
DG_NAMES = {'1': 'urban land', '2': 'agriculture land', '3': 'rangeland', '4': 'forest land', '5': 'water',
            '6': 'barren land'}
BOX_ARMS = ('sam3_only', 'sam3_u03', 'bayu_s3ext_fill', 'bayu_s3v7_fill')
TEXT_ARMS = ('sam3_textex_only', 'bayu_s3tlead_fill', 'bayu_s3n1_fill')
ARMS = BOX_ARMS + TEXT_ARMS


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


def class_name(benchmark, batch, dataset):
    """the class name given to SAM3 in the class-name setting (fixed table, see the notes at the top)."""
    if benchmark == 'fss':
        return os.path.basename(os.path.dirname(str(batch['query_name']))).replace('_', ' ')
    if benchmark == 'deepglobe':
        return DG_NAMES[dataset.categories[int(batch['class_id'])]]
    if benchmark == 'isic':
        return 'skin lesion'
    if benchmark == 'lung':
        return 'lung'
    return 'object'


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
def prompts(proc, q_img, s_img, s_mask, H, W, name=None, amp='none'):
    """one support: one canvas, the box prompt and (if a name is given) the name + box prompt.
    Returns {'ex': (masks, scores), 'textex': (masks, scores)}."""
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
    out = {'ex': ([], []), 'textex': ([], [])}
    with ctx:
        st = proc.set_image(canvas)
        box = None
        if bx is not None:
            hs, ws = m0.shape
            x0, y0, x1, y1 = bx
            sx, sy = C / ws, sp / hs
            box = [((x0 + x1) / 2 * sx) / C, ((y0 + y1) / 2 * sy) / C, ((x1 - x0) * sx) / C, ((y1 - y0) * sy) / C]
            proc.reset_all_prompts(st)
            st = proc.add_geometric_prompt(box=box, label=True, state=st)
            out['ex'] = _crop(st, sp, H, W, q_img.device)
        if name is not None:
            proc.reset_all_prompts(st)
            st = proc.set_text_prompt(name, st)
            if box is not None:
                st = proc.add_geometric_prompt(box=box, label=True, state=st)    # keeps the text: name + box
            out['textex'] = _crop(st, sp, H, W, q_img.device)
    return out


def posterior(post):
    """SGR's size posterior per pixel (H x W) from cdfss_method.POST."""
    v10, fr, Gf = post['v10'], post['fr'], post['Gf']
    t = torch.quantile(v10, (1 - fr).clamp(0, 1).to(v10.dtype))
    L = Gf[None] > t[:, None, None]
    w = torch.as_tensor(post['w'], device=Gf.device, dtype=torch.float32)
    wn = w / w.sum().clamp(min=1e-12)
    return (wn[:, None, None] * L.float()).sum(0)


def band(M, masks, scores):
    """band arm: SGR's mask M (bool H x W) relabelled by SAM3 inside a band around M's boundary."""
    from scipy import ndimage
    acc = [m for m, s_ in zip(masks, scores)
           if s_ >= ONLY_SCORE and float((m & M).sum()) >= ACC_COVER * min(float(m.sum()), float(M.sum()))]
    if not acc or int(M.sum()) == 0:
        return M, 0
    A = torch.stack(acc).any(0)
    Mn = M.cpu().numpy().astype(bool)
    b = max(2.0, EXT_BETA * math.sqrt(Mn.sum() / math.pi))
    din = ndimage.distance_transform_edt(Mn)
    dout = ndimage.distance_transform_edt(~Mn)
    bnd = torch.from_numpy((Mn & (din <= b)) | (~Mn & (dout <= b))).to(M.device)
    return (M & ~bnd) | (bnd & A), len(acc)


def _union(ms, like):
    return torch.stack(ms).any(0) if ms else torch.zeros_like(like)


@torch.no_grad()
def episode(proc, q_img, s_imgs, s_masks, H, W, M, post, fill, fill_frac, name=None, amp='none'):
    """every SAM3 arm for one episode. M = SGR's final mask (bayu_aemlins_fill, bool H x W); post = cdfss_method.POST;
    fill = cdfss_method.fill_holes; name = the class name (None: box arms only). Returns ({arm: mask}, info)."""
    ex_all, ex_cap, tx_all, tx_cap = ([], []), ([], []), ([], []), ([], [])
    for k in range(s_imgs.shape[0]):                     # every support gets its own canvas; answers are pooled
        o = prompts(proc, q_img, s_imgs[k], s_masks[k], H, W, name, amp)
        for (mk, sc), allv, cap in ((o['ex'], ex_all, ex_cap), (o['textex'], tx_all, tx_cap)):
            allv[0].extend(mk)
            allv[1].extend(sc)
            cap[0].extend(mk[:MAXC])
            cap[1].extend(sc[:MAXC])
    p = posterior(post)
    out = {}
    out['sam3_only'] = _union([m for m, s_ in zip(*ex_all) if s_ >= ONLY_SCORE], M)
    out['sam3_u03'] = _union([m for m, s_ in zip(*ex_cap) if s_ >= U03_SCORE], M)
    b_, nacc = band(M, *ex_all)
    out['bayu_s3ext_fill'] = fill(b_, fill_frac)
    v7 = [m for m, s_ in zip(*ex_cap) if s_ >= U03_SCORE and float(p[m].mean()) >= VOTE]
    out['bayu_s3v7_fill'] = fill(torch.stack(v7).any(0), fill_frac) if v7 else out['bayu_s3ext_fill']
    info = {'s3_k': int(s_imgs.shape[0]), 's3_nex': len(ex_all[0]), 's3_nacc': nacc, 's3_nv7': len(v7),
            's3_post_same': int(post.get('same', 1))}
    if name is not None:
        T = _union([m for m, s_ in zip(*tx_all) if s_ >= ONLY_SCORE], M)
        out['sam3_textex_only'] = T
        out['bayu_s3tlead_fill'] = fill(T, fill_frac) if int(T.sum()) > 0 else out['bayu_s3ext_fill']
        tc = [m for m, s_ in zip(*tx_cap) if s_ >= ONLY_SCORE]
        out['bayu_s3n1_fill'] = fill(torch.stack(tc).any(0), fill_frac) if tc else out['bayu_s3v7_fill']
        info.update(s3_ntx=len(tx_all[0]), s3_name=name)
    return out, info
