"""LOAN-DR (Lightweight Ordinal Attention Network) and baseline model factory."""
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

BASELINES = {
    "resnet50": "resnet50.a1_in1k",
    "densenet121": "densenet121.tv_in1k",
    "efficientnet_b0": "efficientnet_b0.ra_in1k",
    "mobilenetv3": "mobilenetv3_large_100.ra_in1k",
    "convnext_tiny": "convnext_tiny.fb_in1k",
    "vit_small": "vit_small_patch16_384.augreg_in21k_ft_in1k",
}


class CBAM(nn.Module):
    def __init__(self, c, r=8):
        super().__init__()
        self.mlp = nn.Sequential(nn.Conv2d(c, c // r, 1), nn.SiLU(), nn.Conv2d(c // r, c, 1))
        self.spatial = nn.Conv2d(2, 1, 7, padding=3)

    def forward(self, x):
        x = x * torch.sigmoid(self.mlp(x.mean((2, 3), keepdim=True)) + self.mlp(x.amax((2, 3), keepdim=True)))
        s = torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)
        return x * torch.sigmoid(self.spatial(s))


class GeM(nn.Module):
    def __init__(self, p=3.0):
        super().__init__()
        self.p = nn.Parameter(torch.tensor(p))

    def forward(self, x):
        return x.clamp(min=1e-6).pow(self.p).mean((2, 3)).pow(1.0 / self.p)


class LOANDR(nn.Module):
    """EfficientNet-B0 backbone + multi-scale lesion attention fusion + CORN ordinal head.

    Shallow (stride 8) features keep small lesions such as microaneurysms; deep (stride 32)
    features carry global context. Each scale is refined by CBAM, resampled to stride 16,
    fused, and pooled with GeM. Ablation switches: use_ms, use_attn, ordinal.
    """

    def __init__(self, num_classes, use_ms=True, use_attn=True, ordinal=True, dim=128,
                 backbone="efficientnet_b0.ra_in1k", pretrained=True):
        super().__init__()
        self.num_classes, self.use_ms, self.ordinal = num_classes, use_ms, ordinal
        idx = (2, 3, 4) if use_ms else (4,)
        self.backbone = timm.create_model(backbone, pretrained=pretrained, features_only=True, out_indices=idx)
        chans = self.backbone.feature_info.channels()
        self.proj = nn.ModuleList(nn.Sequential(nn.Conv2d(c, dim, 1, bias=False), nn.BatchNorm2d(dim), nn.SiLU())
                                  for c in chans)
        self.attn = nn.ModuleList(CBAM(dim) if use_attn else nn.Identity() for _ in chans)
        fused = dim * len(chans)
        self.fuse = nn.Sequential(nn.Conv2d(fused, fused, 3, padding=1, groups=len(chans), bias=False),
                                  nn.BatchNorm2d(fused), nn.SiLU(),
                                  CBAM(fused) if use_attn else nn.Identity())
        self.pool = GeM()
        self.drop = nn.Dropout(0.3)
        self.head = nn.Linear(fused, num_classes - 1 if ordinal else num_classes)
        self.aux = nn.Linear(fused, num_classes) if ordinal else None

    def features(self, x):
        feats = self.backbone(x)
        size = feats[len(feats) // 2].shape[-2:]
        maps = [F.interpolate(a(p(f)), size=size, mode="bilinear", align_corners=False)
                for f, p, a in zip(feats, self.proj, self.attn)]
        return self.fuse(torch.cat(maps, 1))

    def forward(self, x):
        z = self.drop(self.pool(self.features(x)))
        if self.ordinal:
            return {"corn": self.head(z), "aux": self.aux(z)}
        return {"logits": self.head(z)}


def build_model(name, num_classes, img_size=384):
    if name == "loan_dr":
        return LOANDR(num_classes)
    if name.startswith("loan_dr_"):  # ablations, e.g. loan_dr_noms, loan_dr_noattn, loan_dr_noord
        flags = name.split("_")[2:]
        return LOANDR(num_classes, use_ms="noms" not in flags, use_attn="noattn" not in flags,
                      ordinal="noord" not in flags)
    kw = {"img_size": img_size} if name.startswith("vit") else {}
    return timm.create_model(BASELINES[name], pretrained=True, num_classes=num_classes, **kw)


def corn_loss(logits, y, num_classes):
    """CORN: conditional ordinal loss (Shi et al., 2023). Task k uses samples with y > k-1."""
    loss, n = 0.0, 0
    for k in range(num_classes - 1):
        m = y > k - 1
        if m.sum() == 0:
            continue
        loss = loss + F.binary_cross_entropy_with_logits(logits[m, k], (y[m] > k).float(), reduction="sum")
        n += m.sum()
    return loss / n


def corn_probs(logits):
    """Convert CORN logits to class probabilities via chained conditional probabilities."""
    cum = torch.cumprod(torch.sigmoid(logits), 1)  # P(y > k)
    ones = torch.ones_like(cum[:, :1])
    zeros = torch.zeros_like(cum[:, :1])
    gt = torch.cat([ones, cum], 1)
    return (gt - torch.cat([cum, zeros], 1)).clamp(min=0)


def focal_loss(logits, y, weight, gamma=2.0):
    ce = F.cross_entropy(logits, y, weight=weight, reduction="none")
    pt = torch.exp(-F.cross_entropy(logits, y, reduction="none"))
    return ((1 - pt) ** gamma * ce).mean()
