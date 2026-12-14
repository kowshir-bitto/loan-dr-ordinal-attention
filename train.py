"""Train one model on one task; keep the epoch with the best validation macro-F1 and save test predictions.

Usage: python train.py --model loan_dr --task t2 [--img enh|raw] [--tag name]
Output: runs/<task>/<tag>/{best.pt, pred.npz, log.json}
"""
import argparse
import json
import math
import os
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

from models import build_model, corn_loss, corn_probs, focal_loss

ROOT = os.path.dirname(os.path.abspath(__file__))
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def load_images(ids, img, dev):
    """All images as one uint8 tensor on the GPU (N, 3, 448, 448)."""
    arr = np.stack([cv2.cvtColor(cv2.imread(f"{ROOT}/data/{img}_448/{i}.png"), cv2.COLOR_BGR2RGB) for i in ids])
    return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous().to(dev)


def normalise(x):
    mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def augment(x, size):
    """Per-sample GPU augmentation: rotation, zoom, shift, flip, brightness/contrast jitter."""
    n, dev = x.shape[0], x.device
    x = x.float() / 255
    theta = torch.rand(n, device=dev) * 2 * math.pi
    scale = 1 / torch.empty(n, device=dev).uniform_(1.0, 1.15)
    flip = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
    shift = torch.empty(n, 2, device=dev).uniform_(-0.05, 0.05)
    cos, sin = torch.cos(theta) * scale, torch.sin(theta) * scale
    mat = torch.stack([torch.stack([cos * flip, -sin, shift[:, 0]], 1),
                       torch.stack([sin * flip, cos, shift[:, 1]], 1)], 1)
    grid = F.affine_grid(mat, (n, 3, size, size), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    b = torch.empty(n, 1, 1, 1, device=dev).uniform_(0.8, 1.2)
    c = torch.empty(n, 1, 1, 1, device=dev).uniform_(0.8, 1.2)
    m = x.mean((1, 2, 3), keepdim=True)
    return normalise((((x - m) * c + m) * b).clamp(0, 1))


def resize_eval(x, size):
    return normalise(F.interpolate(x.float() / 255, size=(size, size), mode="bilinear", antialias=True,
                                   align_corners=False))


def class_weights(y, k, beta=0.999):
    """Class-balanced weights from the effective number of samples (Cui et al., 2019)."""
    n = np.bincount(y, minlength=k).astype(float)
    w = (1 - beta) / (1 - beta ** n)
    return torch.tensor(w / w.sum() * k, dtype=torch.float32)


def compute_loss(out, y, k, w):
    if not isinstance(out, dict):  # baselines
        return F.cross_entropy(out, y, weight=w, label_smoothing=0.1)
    if "corn" in out:
        return corn_loss(out["corn"], y, k) + 0.5 * focal_loss(out["aux"], y, w)
    return focal_loss(out["logits"], y, w)  # LOAN-DR without the ordinal head


def to_probs(out):
    if isinstance(out, dict):
        return corn_probs(out["corn"].float()) if "corn" in out else out["logits"].float().softmax(1)
    return out.float().softmax(1)


@torch.no_grad()
def predict(model, imgs, size, bs=32):
    model.eval()
    probs = []
    for i in range(0, len(imgs), bs):
        x = resize_eval(imgs[i:i + bs], size).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = sum(to_probs(model(t)) for t in (x, x.flip(3), x.flip(2))) / 3  # flip TTA
        probs.append(p.float().cpu())
    return torch.cat(probs).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", default="t2")
    ap.add_argument("--img", default="enh")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    tag = a.tag or a.model
    out_dir = f"{ROOT}/runs/{a.task}/{tag}"
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = "cuda"

    df = pd.read_csv(f"{ROOT}/data/meta.csv")
    k = df[a.task].nunique()
    tr, va, te = (df[df.split == s] for s in ("train", "val", "test"))
    x_tr, x_va, x_te = (load_images(d.id.values, a.img, dev) for d in (tr, va, te))
    y_tr = torch.tensor(tr[a.task].values, device=dev)
    steps = len(tr) // a.bs

    model = build_model(a.model, k, a.size).to(dev, memory_format=torch.channels_last)
    lr = a.lr or (1e-4 if a.model.startswith("vit") else 3e-4)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    total, warm = a.epochs * steps, steps
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (total - warm))))
    w = class_weights(tr[a.task].values, k).to(dev)

    history, best_f1, t0 = [], -1.0, time.time()
    for ep in range(a.epochs):
        model.train()
        run = 0.0
        perm = torch.randperm(len(tr), device=dev)
        for step in range(steps):
            idx = perm[step * a.bs:(step + 1) * a.bs]
            x = augment(x_tr[idx], a.size).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(x)
            out = {kk: v.float() for kk, v in out.items()} if isinstance(out, dict) else out.float()
            loss = compute_loss(out, y_tr[idx], k, w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            run += loss.item()
        p_va = predict(model, x_va, a.size)
        f1 = f1_score(va[a.task].values, p_va.argmax(1), average="macro")
        acc = float((p_va.argmax(1) == va[a.task].values).mean())
        history.append({"epoch": ep + 1, "train_loss": run / steps, "val_f1": f1, "val_acc": acc})
        if f1 > best_f1:
            best_f1, best_ep = f1, ep + 1
            torch.save(model.state_dict(), f"{out_dir}/best.pt")
        print(f"[{a.task}/{tag}] ep {ep + 1}/{a.epochs} loss {run / steps:.4f} val_f1 {f1:.4f} "
              f"val_acc {acc:.4f} {time.time() - t0:.0f}s", flush=True)
    train_time = time.time() - t0

    model.load_state_dict(torch.load(f"{out_dir}/best.pt"))
    probs = predict(model, x_te, a.size)
    y = te[a.task].values
    np.savez(f"{out_dir}/pred.npz", ids=te.id.values, y=y, probs=probs)
    acc = float((probs.argmax(1) == y).mean())
    json.dump({"test_acc": acc, "best_epoch": best_ep, "best_val_f1": best_f1, "train_time_s": train_time,
               "history": history, "args": vars(a)}, open(f"{out_dir}/log.json", "w"), indent=1)
    print(f"[{a.task}/{tag}] DONE best_ep={best_ep} test_acc={acc:.4f} time={train_time:.0f}s")


if __name__ == "__main__":
    main()
