"""Explainability on the test images: Grad-CAM++ / Score-CAM maps plus quantitative checks.

Quantitative measures (no lesion masks exist, so faithfulness and optic-disc focus are used):
  deletion AUC   - true-class probability as the most-salient pixels are removed (lower is better)
  insertion AUC  - probability as the most-salient pixels are revealed on a blurred image (higher is better)
  OD ratio       - share of CAM energy inside the optic disc divided by its area share (1 = chance;
                   high values mean the model looks at the optic disc instead of lesions)

Usage: python xai.py [--task t2]
"""
import argparse
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_grad_cam import GradCAMPlusPlus, ScoreCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from models import build_model, corn_probs
from train import load_images, resize_eval

ROOT = os.path.dirname(os.path.abspath(__file__))
FIG, TAB = f"{ROOT}/results/figures", f"{ROOT}/results/tables"
SIZE = 384
CLASSES = {"t2": ["No DR", "Mild/Mod. NPDR", "Severe NPDR", "PDR"],
           "t3": ["No DR", "Mild/Mod.", "Severe", "V. Severe", "PDR", "Adv. PDR"], "t1": ["No DR", "DR"]}
COMPARE = {"loan_dr": "LOAN-DR (ours)", "efficientnet_b0": "EfficientNet-B0", "convnext_tiny": "ConvNeXt-T",
           "resnet50": "ResNet-50"}


class LogProbs(nn.Module):
    """Expose log class-probabilities so CAM targets work for both CORN and softmax heads."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        out = self.m(x)
        if isinstance(out, dict):
            p = corn_probs(out["corn"].float()) if "corn" in out else out["logits"].float().softmax(1)
        else:
            p = out.float().softmax(1)
        return torch.log(p + 1e-6)


def target_layer(name, m):
    return {"loan_dr": lambda: m.fuse, "efficientnet_b0": lambda: m.conv_head,
            "convnext_tiny": lambda: m.stages[-1], "resnet50": lambda: m.layer4}[name]()


def optic_disc_mask(raw_rgb):
    """Locate the optic disc as the brightest large blob; return a circular mask at SIZE."""
    img = cv2.resize(raw_rgb, (SIZE, SIZE))
    v = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2HSV)[..., 2].astype(np.float32), (0, 0), SIZE / 40)
    fov = cv2.erode((img.max(-1) > 15).astype(np.uint8), np.ones((25, 25), np.uint8))
    v[fov == 0] = 0
    y, x = np.unravel_index(v.argmax(), v.shape)
    mask = np.zeros((SIZE, SIZE), np.float32)
    cv2.circle(mask, (int(x), int(y)), int(SIZE * 0.08), 1.0, -1)
    return mask, fov.astype(np.float32)


@torch.no_grad()
def del_ins_auc(model, x, cam, cls, steps=20):
    """Deletion and insertion curves (Petsiuk et al., 2018) for one image."""
    order = torch.argsort(torch.from_numpy(cam).flatten().to(x.device), descending=True)
    blurred = F.avg_pool2d(x, 31, stride=1, padding=15)
    n = order.numel()
    dels, ins = [], []
    for i in range(steps + 1):
        k = int(n * i / steps)
        m = torch.zeros(n, device=x.device)
        m[order[:k]] = 1
        m = m.view(1, 1, SIZE, SIZE)
        batch = torch.cat([x * (1 - m), blurred * (1 - m) + x * m])
        p = model(batch).exp()[:, cls]
        dels.append(p[0].item())
        ins.append(p[1].item())
    return np.trapezoid(dels, dx=1 / steps), np.trapezoid(ins, dx=1 / steps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="t2")
    ap.add_argument("--n", type=int, default=0, help="limit images for a quick run (0 = all)")
    a = ap.parse_args()
    dev = "cuda"
    df = pd.read_csv(f"{ROOT}/data/meta.csv")
    te = df[df.split == "test"].reset_index(drop=True)
    if a.n:
        te = pd.concat([g.head(max(1, a.n // 4)) for _, g in te.groupby(a.task)]).reset_index(drop=True)
    k = df[a.task].nunique()
    x_all = resize_eval(load_images(te.id.values, "enh", dev), SIZE)
    raws = [cv2.cvtColor(cv2.imread(f"{ROOT}/data/raw_448/{i}.png"), cv2.COLOR_BGR2RGB) for i in te.id.values]
    od = [optic_disc_mask(r) for r in raws]

    rows, cams_keep = [], {}
    for name in COMPARE:
        ck = f"{ROOT}/runs/{a.task}/{name}/best.pt"
        if not os.path.exists(ck):
            print("missing", ck)
            continue
        base = build_model(name, k, SIZE)
        base.load_state_dict(torch.load(ck, map_location="cpu"))
        model = LogProbs(base).to(dev).eval()
        gc = GradCAMPlusPlus(model=model, target_layers=[target_layer(name, base)])
        for i in range(len(te)):
            x = x_all[i:i + 1]
            with torch.no_grad():
                pred = int(model(x).argmax(1))
            cam = gc(input_tensor=x, targets=[ClassifierOutputTarget(pred)])[0]
            d, ins = del_ins_auc(model, x, cam, pred)
            odm, fov = od[i]
            e = cam * fov
            od_ratio = (e * odm).sum() / (e.sum() + 1e-8) / (odm.sum() / fov.sum())
            rows.append({"model": name, "i": i, "id": te.id[i], "y": te[a.task][i], "pred": pred,
                         "deletion": d, "insertion": ins, "od_ratio": od_ratio})
            cams_keep[(name, i)] = cam
        if name == "loan_dr":
            ours = (model, base)
        print("done", name, flush=True)

    r = pd.DataFrame(rows)
    os.makedirs(TAB, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    r.drop(columns="i").to_csv(f"{TAB}/xai_{a.task}_per_image.csv", index=False)
    summ = r.groupby("model")[["deletion", "insertion", "od_ratio"]].agg(["mean", "std"]).round(4)
    summ.index = [COMPARE[m] for m in summ.index]
    summ.to_csv(f"{TAB}/xai_{a.task}_summary.csv")
    od = r.pivot_table(index="model", columns="y", values="od_ratio", aggfunc="mean").round(3)
    od.index = [COMPARE[m] for m in od.index]
    od.columns = [CLASSES[a.task][c] for c in od.columns]
    od.to_csv(f"{TAB}/xai_{a.task}_od_ratio_per_class.csv")
    print(summ.to_string(), "\n", od.to_string())

    # Figure: one correctly classified example per class; Score-CAM (slow) only for these images
    models = [m for m in COMPARE if (m, 0) in cams_keep]
    ok = r[(r.model == "loan_dr") & (r.y == r.pred)]
    picks = [int(ok[ok.y == c].i.iloc[0]) for c in range(k) if (ok.y == c).any()]
    sc = ScoreCAM(model=ours[0], target_layers=[target_layer("loan_dr", ours[1])])
    sc.batch_size = 64
    for i in picks:
        cams_keep[("scorecam", i)] = sc(input_tensor=x_all[i:i + 1],
                                        targets=[ClassifierOutputTarget(int(te[a.task][i]))])[0]
    cols = ["Image"] + [f"Grad-CAM++\n{COMPARE[m]}" for m in models] + ["Score-CAM\nLOAN-DR (ours)"]
    fig, axs = plt.subplots(len(picks), len(cols), figsize=(1.7 * len(cols), 1.75 * len(picks)))
    for ri, i in enumerate(picks):
        img = cv2.resize(raws[i], (SIZE, SIZE))
        maps = [cams_keep[(m, i)] for m in models] + [cams_keep.get(("scorecam", i))]
        for ci in range(len(cols)):
            ax = axs[ri, ci]
            ax.imshow(img)
            if ci > 0 and maps[ci - 1] is not None:
                ax.imshow(maps[ci - 1], cmap="jet", alpha=0.45)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_visible(False)
            if ri == 0:
                ax.set_title(cols[ci], fontsize=7)
        axs[ri, 0].set_ylabel(CLASSES[a.task][int(te[a.task][i])], fontsize=7.5)
    fig.tight_layout(pad=0.3)
    fig.savefig(f"{FIG}/fig_xai_{a.task}.pdf", dpi=300, bbox_inches="tight")
    fig.savefig(f"{FIG}/fig_xai_{a.task}.png", dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    main()
