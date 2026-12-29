"""Frozen backbones and the hypercolumn features SGR reads (Section 3.1). Nothing is trained or fine-tuned.

Each backbone returns, for a batch of images, the patch tokens of three blocks ('early', 'mid', 'late' = blocks L/2,
3L/4 and L; ViT-B: 6, 9, 12) and, if `match_taps` is set, of the matching blocks as 'x<b>'.
"""
import torch
import torch.nn.functional as F


class FrozenResNet(torch.nn.Module):
    """ResNet-50 stage outputs at 400px: layer2 50x50, layer3 25x25, layer4 13x13."""

    def __init__(self, kind):
        super().__init__()
        import torchvision
        if kind == 'resnet50':
            net = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
        elif kind == 'resnet50_v2':
            net = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
        elif kind == 'dino_resnet50':
            net = torch.hub.load('facebookresearch/dino:main', 'dino_resnet50')
        else:
            raise ValueError(kind)
        self.net = net.eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.names = {'early': 'layer2', 'mid': 'layer3', 'late': 'layer4'}
        self.match_taps = ()

    @torch.no_grad()
    def forward(self, x):
        n = self.net
        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        l2 = n.layer2(n.layer1(x))
        l3 = n.layer3(l2)
        l4 = n.layer4(l3)
        return {'early': l2, 'mid': l3, 'late': l4}


class FrozenViT(torch.nn.Module):
    """Hugging Face DINOv2 / DINOv3 ViT. The input is resized to the largest multiple of the patch size; CLS and
    register tokens are dropped (patches are last)."""

    def __init__(self, path):
        super().__init__()
        from transformers import AutoModel
        self.net = AutoModel.from_pretrained(path).eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        cfg = self.net.config
        self.patch = getattr(cfg, 'patch_size', 14)
        L = cfg.num_hidden_layers
        self.blocks = {'early': L // 2, 'mid': (3 * L) // 4, 'late': L}
        self.names = {r: f'blk{b}' for r, b in self.blocks.items()}
        self.match_taps = ()

    @torch.no_grad()
    def forward(self, x):
        s = (x.shape[-1] // self.patch) * self.patch
        if s != x.shape[-1]:
            x = F.interpolate(x, (s, s), mode='bilinear', align_corners=False)
        h = w = s // self.patch
        hs = self.net(pixel_values=x, output_hidden_states=True).hidden_states
        off = len(hs) - self.net.config.num_hidden_layers - 1   # hs[0] = embeddings, hs[b] = output of block b
        out = {}
        for r, b in self.blocks.items():
            t = hs[off + b][:, -h * w:, :]
            out[r] = t.transpose(1, 2).reshape(x.shape[0], -1, h, w)
        for b in self.match_taps:
            out[f'x{b}'] = hs[off + b][:, -h * w:, :].transpose(1, 2).reshape(x.shape[0], -1, h, w)
        return out


class FrozenTimmViT(torch.nn.Module):
    """DINOv3 (or any timm ViT) through timm: no Hugging Face token needed. Raw block outputs (before the final
    norm, like Hugging Face's hidden_states); CLS and register tokens dropped."""

    def __init__(self, name):
        super().__init__()
        import timm
        try:
            self.net = timm.create_model(name, pretrained=True, dynamic_img_size=True).eval()
        except TypeError:
            self.net = timm.create_model(name, pretrained=True).eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        pe = self.net.patch_embed.patch_size
        self.patch = int(pe[0] if isinstance(pe, (tuple, list)) else pe)
        L = len(self.net.blocks)
        self.blocks = {'early': L // 2, 'mid': (3 * L) // 4, 'late': L}
        self.names = {r: f'blk{b}' for r, b in self.blocks.items()}
        self.match_taps = ()
        self._cache = {}
        for i, blk in enumerate(self.net.blocks):
            blk.register_forward_hook(lambda m, inp, out, i=i: self._cache.__setitem__(i + 1, out[0] if isinstance(out, tuple) else out))
        print(f'[timm] {name}: patch {self.patch}, {L} blocks, taps {self.blocks}')

    @torch.no_grad()
    def forward(self, x):
        s = (x.shape[-1] // self.patch) * self.patch
        if s != x.shape[-1]:
            x = F.interpolate(x, (s, s), mode='bilinear', align_corners=False)
        h = w = s // self.patch
        self._cache.clear()
        self.net.forward_features(x)
        tok = lambda b: self._cache[b][:, -h * w:, :].transpose(1, 2).reshape(x.shape[0], -1, h, w)
        out = {r: tok(b) for r, b in self.blocks.items()}
        for b in self.match_taps:
            out[f'x{b}'] = tok(b)
        return out


def build_backbone(kind, cfg):
    """kind: dinov3_timm (the paper's DINOv3 ViT-B/16), dinov3 (Hugging Face, gated), dinov2, or resnet50."""
    if kind in ('resnet50', 'resnet50_v2', 'dino_resnet50'):
        net = FrozenResNet(kind)
    elif kind == 'dinov2':
        net = FrozenViT(cfg.dinov2_path)
    elif kind == 'dinov3':
        net = FrozenViT(cfg.dinov3_path)
    elif kind == 'dinov3_timm':
        net = FrozenTimmViT(cfg.timm_name)
    else:
        raise ValueError(kind)
    net.match_taps = tuple(getattr(cfg, 'match_taps', None) or ())
    return net


def net_input_size(net, base=400):
    """the side the backbone natively sees for a 400px image: ViT -> largest multiple of the patch (392 for /14)."""
    p = getattr(net, 'patch', None)
    return (base // p) * p if p else base


def hypercolumn(feats, names):
    """blocks early / mid / late, each unit-normalised, resized to the mid grid (bilinear), concatenated and
    renormalised."""
    size = feats['mid'].shape[-2:]
    parts = [F.normalize(F.interpolate(feats[r].float(), size, mode='bilinear', align_corners=True), dim=1)
             for r in ('early', 'mid', 'late')]
    return F.normalize(torch.cat(parts, 1), dim=1)


@torch.no_grad()
def features(net, x, scale):
    """one backbone pass at native size x scale -> (z_graph, z_match), unit token maps [B, C, h, w].
    z_graph: the hypercolumn of blocks L/2, 3L/4, L (query graph and size judges). z_match: the hypercolumn of the
    matching blocks (net.match_taps; every support-query similarity, the score and alignment-EM), or z_graph itself
    when no matching blocks are set."""
    S = net_input_size(net)
    xb = F.interpolate(x, (int(S * scale),) * 2, mode='bilinear', align_corners=False)
    feats = net(xb)
    z_graph = hypercolumn(feats, net.names)
    if not net.match_taps:
        return z_graph, z_graph
    size = feats['mid'].shape[-2:]
    parts = [F.normalize(F.interpolate(feats[f'x{b}'].float(), size, mode='bilinear', align_corners=True), dim=1)
             for b in net.match_taps]
    return z_graph, F.normalize(torch.cat(parts, 1), dim=1)
