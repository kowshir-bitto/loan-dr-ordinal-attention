"""Preprocess the Paraguay DR dataset: crop, enhance, cache, and build grouped folds.

Outputs (in data/):
  raw_448/<id>.png       border-cropped, square-padded, resized
  enh_448/<id>.png       same + Ben Graham normalisation + green-channel CLAHE
  meta.csv               id, src, grade7, group, split (train/val/test), label per task
"""
import glob
import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SRC = "/home/bitto/Documents/Eye1/paraguay"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
SIZE = 448
SEED = 42

# Folder grade (1-7) -> label for each task
TASKS = {
    "t1": {1: 0, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1, 7: 1},  # No DR vs DR
    "t2": {1: 0, 2: 1, 3: 1, 4: 2, 5: 2, 6: 3, 7: 3},  # No DR / Mild-Mod / Severe / PDR
    "t3": {1: 0, 2: 1, 3: 1, 4: 2, 5: 3, 6: 4, 7: 5},  # 6-class, Mild merged into Moderate
}


def crop_square(img):
    """Crop the black border around the fundus and pad to a square."""
    mask = img[..., 2] > 15  # red channel (BGR)
    ys, xs = np.where(mask)
    img = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = img.shape[:2]
    s = max(h, w)
    top, left = (s - h) // 2, (s - w) // 2
    return cv2.copyMakeBorder(img, top, s - h - top, left, s - w - left, cv2.BORDER_CONSTANT, value=0)


def enhance(img):
    """Ben Graham local-average subtraction followed by CLAHE on the green channel."""
    mask = cv2.erode((img.max(-1) > 10).astype(np.uint8), np.ones((15, 15), np.uint8))
    blur = cv2.GaussianBlur(img, (0, 0), SIZE / 30)
    out = cv2.addWeighted(img, 4, blur, -4, 128)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    out[..., 1] = clahe.apply(out[..., 1])
    return out * mask[..., None]


def process(item):
    idx, path = item
    img = cv2.resize(crop_square(cv2.imread(path)), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    cv2.imwrite(f"{OUT}/raw_{SIZE}/{idx}.png", img)
    cv2.imwrite(f"{OUT}/enh_{SIZE}/{idx}.png", enhance(img))
    small = cv2.cvtColor(cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return small.astype(np.float32)


def duplicate_groups(smalls):
    """Group near-identical images (mean abs diff < 3 and r > 0.995 on 128px greyscale)."""
    n = len(smalls)
    flat = smalls.reshape(n, -1)
    z = (flat - flat.mean(1, keepdims=True)) / (flat.std(1, keepdims=True) + 1e-6)
    corr = z @ z.T / flat.shape[1]
    g = nx.Graph()
    g.add_nodes_from(range(n))
    for i, j in zip(*np.where(np.triu(corr > 0.99, 1))):
        if np.abs(flat[i] - flat[j]).mean() < 3 and corr[i, j] > 0.995:
            g.add_edge(i, j)
    group = np.zeros(n, dtype=int)
    for gid, comp in enumerate(nx.connected_components(g)):
        group[list(comp)] = gid
    return group


def main():
    os.makedirs(f"{OUT}/raw_{SIZE}", exist_ok=True)
    os.makedirs(f"{OUT}/enh_{SIZE}", exist_ok=True)
    paths = sorted(glob.glob(f"{SRC}/*/*.jpg"))
    df = pd.DataFrame({
        "id": [int(os.path.basename(p)[:-4]) for p in paths],
        "src": paths,
        "grade7": [int(os.path.basename(os.path.dirname(p)).split(".")[0]) for p in paths],
    })
    with ProcessPoolExecutor(16) as ex:
        smalls = np.stack(list(ex.map(process, zip(df.id, df.src), chunksize=8)))

    df["group"] = duplicate_groups(smalls)
    conflict = df.groupby("group").grade7.transform("nunique") > 1
    dup = df.groupby("group").id.transform("size") > 1
    print(f"images in duplicate groups: {dup.sum()}, conflicting-label images removed: {conflict.sum()}")
    df = df[~conflict].reset_index(drop=True)

    for t, m in TASKS.items():
        df[t] = df.grade7.map(m)
    # Grouped, stratified 70/10/20 split: duplicates never cross splits.
    df["split"] = "train"
    _, te = next(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(df, df.t3, df.group))
    df.loc[te, "split"] = "test"
    rest = df.index[df.split == "train"]
    _, va = next(StratifiedGroupKFold(8, shuffle=True, random_state=SEED).split(
        rest, df.t3[rest], df.group[rest]))
    df.loc[rest[va], "split"] = "val"
    df.to_csv(f"{OUT}/meta.csv", index=False)
    print(df.groupby(["split", "t2"]).size().unstack())
    print(df.grade7.value_counts().sort_index())


if __name__ == "__main__":
    main()
