"""Tables, statistical tests and figures from saved test-set predictions.

Usage: python analysis.py
Writes results/tables/*.csv|.tex and results/figures/*.pdf|.png
"""
import json
import os
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.metrics import (accuracy_score, auc, average_precision_score, cohen_kappa_score, confusion_matrix,
                             f1_score, matthews_corrcoef, precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from statsmodels.stats.contingency_tables import mcnemar
from torch.utils.flop_counter import FlopCounterMode

from models import build_model

ROOT = os.path.dirname(os.path.abspath(__file__))
TAB, FIG = f"{ROOT}/results/tables", f"{ROOT}/results/figures"

PROPOSED = "loan_dr"
BASELINES = ["resnet50", "densenet121", "efficientnet_b0", "mobilenetv3", "convnext_tiny", "vit_small"]
ABLATIONS = ["loan_dr_raw", "loan_dr_noms", "loan_dr_noattn", "loan_dr_noord"]
NAMES = {"loan_dr": "LOAN-DR (ours)", "resnet50": "ResNet-50", "densenet121": "DenseNet-121",
         "efficientnet_b0": "EfficientNet-B0", "mobilenetv3": "MobileNetV3-L", "convnext_tiny": "ConvNeXt-T",
         "vit_small": "ViT-S/16", "loan_dr_raw": "w/o enhancement", "loan_dr_noms": "w/o multi-scale fusion",
         "loan_dr_noattn": "w/o CBAM", "loan_dr_noord": "w/o ordinal head"}
CLASSES = {"t1": ["No DR", "DR"],
           "t2": ["No DR", "Mild/Mod. NPDR", "Severe NPDR", "PDR"],
           "t3": ["No DR", "Mild/Mod. NPDR", "Severe NPDR", "V. Severe NPDR", "PDR", "Adv. PDR"]}
TASK_NAMES = {"t1": "T1 (binary)", "t2": "T2 (4-class)", "t3": "T3 (6-class)"}
# Validated categorical palette (light mode), assigned in fixed order
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
COLOR = dict(zip([PROPOSED] + BASELINES, PALETTE))
INK, MUTED = "#0b0b0b", "#52514e"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
                     "savefig.bbox": "tight"})


def load(task, tag):
    f = f"{ROOT}/runs/{task}/{tag}/pred.npz"
    return dict(np.load(f)) if os.path.exists(f) else None


def metrics(y, p):
    pred, k = p.argmax(1), p.shape[1]
    cm = confusion_matrix(y, pred, labels=range(k))
    tp, fp = np.diag(cm), cm.sum(0) - np.diag(cm)
    tn = cm.sum() - cm.sum(1) - fp
    try:
        a = roc_auc_score(y, p[:, 1]) if k == 2 else roc_auc_score(y, p, multi_class="ovr", average="macro")
    except ValueError:
        a = np.nan
    return {"Acc": accuracy_score(y, pred), "Prec": precision_score(y, pred, average="macro", zero_division=0),
            "Rec": recall_score(y, pred, average="macro", zero_division=0), "Spec": np.mean(tn / (tn + fp)),
            "F1": f1_score(y, pred, average="macro"), "QWK": cohen_kappa_score(y, pred, weights="quadratic"),
            "MCC": matthews_corrcoef(y, pred), "AUC": a}


def bootstrap_ci(y, p, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    r = pd.DataFrame([metrics(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n))])
    return r.quantile(0.025), r.quantile(0.975)


def delong(y, s1, s2):
    """Paired DeLong test for two correlated ROC AUCs (binary)."""
    def comps(s):
        sp, sn = s[y == 1], s[y == 0]
        psi = (sp[:, None] > sn[None]) + 0.5 * (sp[:, None] == sn[None])
        return psi.mean(1), psi.mean(0), psi.mean()

    v1p, v1n, a1 = comps(s1)
    v2p, v2n, a2 = comps(s2)
    cp, cn = np.cov(np.vstack([v1p, v2p])), np.cov(np.vstack([v1n, v2n]))
    var = (cp[0, 0] + cp[1, 1] - 2 * cp[0, 1]) / len(v1p) + (cn[0, 0] + cn[1, 1] - 2 * cn[0, 1]) / len(v1n)
    return 2 * stats.norm.sf(abs((a1 - a2) / np.sqrt(var)))


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    adj = np.empty_like(p)
    adj[order] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    return adj


def stat_tests(task, tags):
    ours = load(task, PROPOSED)
    y, pp = ours["y"], ours["probs"]
    rows = []
    for t in tags:
        if t == PROPOSED:
            continue
        pb = load(task, t)["probs"]
        a, b = pp.argmax(1) == y, pb.argmax(1) == y
        tbl = [[np.sum(a & b), np.sum(a & ~b)], [np.sum(~a & b), np.sum(~a & ~b)]]
        r = {"Comparison": f"LOAN-DR vs {NAMES[t]}", "Only ours correct": tbl[0][1],
             "Only baseline correct": tbl[1][0], "McNemar p": mcnemar(tbl, exact=False, correction=True).pvalue}
        if task == "t1":
            r["DeLong p"] = delong(y, pp[:, 1], pb[:, 1])
        rows.append(r)
    out = pd.DataFrame(rows).set_index("Comparison")
    out["McNemar p (Holm)"] = holm(out["McNemar p"].values)
    return out


def efficiency():
    """Parameters, GFLOPs and batch-1 latency at 384x384."""
    @torch.no_grad()
    def latency(m, x, n):
        for _ in range(5):
            m(x)
        torch.cuda.synchronize() if x.is_cuda else None
        t = time.perf_counter()
        for _ in range(n):
            m(x)
        torch.cuda.synchronize() if x.is_cuda else None
        return (time.perf_counter() - t) / n * 1000

    rows = {}
    for name in [PROPOSED] + BASELINES:
        m = build_model(name, 4).eval()
        x = torch.randn(1, 3, 384, 384)
        with FlopCounterMode(display=False) as fc:
            m(x)
        cpu = latency(m, x, 20)
        gpu = latency(m.cuda(), x.cuda(), 100)
        rows[NAMES[name]] = {"Params (M)": sum(p.numel() for p in m.parameters()) / 1e6,
                             "GFLOPs": fc.get_total_flops() / 2e9, "GPU (ms)": gpu, "CPU (ms)": cpu}
    return pd.DataFrame(rows).T.round(2)


def save(fig, name):
    fig.savefig(f"{FIG}/{name}.pdf")
    fig.savefig(f"{FIG}/{name}.png")
    plt.close(fig)


def save_table(df, name, caption):
    """Write CSV and a booktabs LaTeX table."""
    df.to_csv(f"{TAB}/{name}.csv")

    def tex(v):
        v = f"{v:.4f}" if isinstance(v, float) and abs(v) < 0.01 and v != 0 else (
            f"{v:.2f}" if isinstance(v, float) else str(v))
        return v.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("×", r"$\times$")

    lines = [r"\begin{table}[t]", r"\centering", rf"\caption{{{tex(caption)}}}", rf"\label{{tab:{name}}}",
             r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{l" + "c" * df.shape[1] + "}", r"\toprule",
             " & ".join([""] + [tex(c) for c in df.columns]) + r" \\", r"\midrule"]
    lines += [" & ".join([tex(i)] + [tex(v) for v in row]) + r" \\" for i, row in zip(df.index, df.values)]
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    with open(f"{TAB}/{name}.tex", "w") as f:
        f.write("\n".join(lines) + "\n")


def plot_distribution():
    df = pd.read_csv(f"{ROOT}/data/meta.csv")
    names = ["No DR", "Mild", "Moderate", "Severe", "V. Severe", "PDR", "Adv. PDR"]
    fig, axs = plt.subplots(1, 2, figsize=(7, 2.6), gridspec_kw={"width_ratios": [7, 4]})
    for ax, c, lab, title in [(axs[0], df.grade7.value_counts().sort_index(), names, "Original 7 grades"),
                              (axs[1], df.t2.value_counts().sort_index(), CLASSES["t2"], "Grouped (T2)")]:
        b = ax.bar(range(len(c)), c.values, color=PALETTE[0], width=0.7)
        ax.bar_label(b, fontsize=7, color=INK, padding=2)
        ax.set_xticks(range(len(c)), lab, rotation=30, ha="right", fontsize=7.5)
        ax.set_title(title, fontsize=9)
        ax.set_ylabel("Images")
    fig.tight_layout()
    save(fig, "fig_distribution")


def plot_samples():
    """One image per original grade: original (top) and enhanced (bottom)."""
    df = pd.read_csv(f"{ROOT}/data/meta.csv")
    names = ["No DR", "Mild", "Moderate", "Severe", "V. Severe", "PDR", "Adv. PDR"]
    ids = [df[df.grade7 == g].id.iloc[len(df[df.grade7 == g]) // 2] for g in range(1, 8)]
    fig, axs = plt.subplots(2, 7, figsize=(7.2, 2.3))
    for c, i in enumerate(ids):
        for r, kind in enumerate(["raw", "enh"]):
            axs[r, c].imshow(cv2.cvtColor(cv2.imread(f"{ROOT}/data/{kind}_448/{i}.png"), cv2.COLOR_BGR2RGB))
            axs[r, c].set_xticks([])
            axs[r, c].set_yticks([])
            axs[r, c].spines[:].set_visible(False)
        axs[0, c].set_title(names[c], fontsize=7.5)
    axs[0, 0].set_ylabel("Original", fontsize=7.5)
    axs[1, 0].set_ylabel("Enhanced", fontsize=7.5)
    fig.tight_layout(pad=0.2)
    save(fig, "fig_samples")


def plot_architecture():
    """Block diagram of LOAN-DR (shapes for a 384×384 input)."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    fig, ax = plt.subplots(figsize=(9.6, 4.0))
    ax.set_xlim(0, 113.5)
    ax.set_ylim(0, 46)
    ax.axis("off")
    fills = {"io": "#eef3fb", "bb": "#dbe8f8", "att": "#fde3d6", "head": "#d9f2e8", "op": "#f3f3f1"}

    def box(x, y, w, h, text, kind, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1", lw=0.8,
                                    edgecolor=MUTED, facecolor=fills[kind]))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.3, color=INK,
                fontweight="bold" if bold else "normal", linespacing=1.25)
        return x, y, w, h

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=7, lw=0.8,
                                     color=MUTED, shrinkA=0, shrinkB=0))

    # Input and preprocessing
    box(0.5, 18, 8, 10, "Fundus\nimage\n384×384", "io")
    box(11.5, 14, 12, 18, "Preprocess\n\nborder crop\nBen Graham\nnormalisation\ngreen-channel\nCLAHE", "op")
    arrow(9.1, 23, 11.2, 23)
    # Backbone with three taps
    box(26.5, 3, 12, 40, "EfficientNet-B0\nbackbone\n\n(ImageNet\npretrained)", "bb", bold=True)
    arrow(24.1, 23, 26.2, 23)
    taps = [(36, "Stage 3 · s8\n40×48×48"), (23, "Stage 4 · s16\n112×24×24"), (10, "Stage 5 · s32\n320×12×12")]
    for y, lab in taps:
        ax.text(39.6, y + 3.6, lab, fontsize=5.6, color=MUTED, va="bottom")
        arrow(39.1, y + 2.5, 48.7, y + 2.5)
        box(49, y, 9, 5, "1×1 conv\nBN · SiLU", "op")
        arrow(58.6, y + 2.5, 60.2, y + 2.5)
        box(60.5, y, 6.5, 5, "CBAM", "att", bold=True)
        arrow(67.6, y + 2.5, 69.2, y + 2.5)
        box(69.5, y, 7, 5, "resize\n24×24", "op")
        arrow(77.1, y + 2.5, 79.7, 23)
    ax.text(63, 43.5, "Multi-scale lesion attention fusion (128 ch per scale)", ha="center", fontsize=6.5,
            color=INK, fontweight="bold")
    # Fusion, pooling, heads
    box(80, 14, 10, 18, "concat\n(384 ch)\n\n3×3 group\nconv\n+ CBAM", "att")
    arrow(90.6, 23, 92.2, 23)
    box(92.5, 19.5, 6, 7, "GeM\npool", "op")
    arrow(99.1, 25.5, 100.7, 30.5)
    arrow(99.1, 20.5, 100.7, 15.5)
    box(101, 27, 11.5, 10, "CORN head\nK−1 logits\n→ DR grade", "head", bold=True)
    box(101, 9, 11.5, 10, "Aux. head\nK logits\nfocal loss\n(train only)", "head")
    ax.text(106.75, 3, r"$\mathcal{L}=\mathcal{L}_{CORN}+0.5\,\mathcal{L}_{focal}$", ha="center",
            fontsize=6.5, color=INK)
    save(fig, "fig_architecture")


def plot_confusion(task):
    d = load(task, PROPOSED)
    cm = confusion_matrix(d["y"], d["probs"].argmax(1))
    cmn = cm / cm.sum(1, keepdims=True)
    k = len(cm)
    fig, ax = plt.subplots(figsize=(1.0 + 0.75 * k, 0.8 + 0.7 * k))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(k):
        for j in range(k):
            ax.text(j, i, f"{cmn[i, j] * 100:.1f}%\n({cm[i, j]})", ha="center", va="center", fontsize=7,
                    color="white" if cmn[i, j] > 0.55 else INK)
    ax.set_xticks(range(k), CLASSES[task], rotation=30, ha="right")
    ax.set_yticks(range(k), CLASSES[task])
    ax.set(xlabel="Predicted", ylabel="True")
    ax.spines[:].set_visible(False)
    save(fig, f"fig_cm_{task}")


def plot_roc_pr(task):
    d = load(task, PROPOSED)
    y, p = d["y"], d["probs"]
    fig, axs = plt.subplots(1, 2, figsize=(7, 3))
    binary = p.shape[1] == 2
    for c in ([1] if binary else range(p.shape[1])):
        yc = (y == c).astype(int)
        fpr, tpr, _ = roc_curve(yc, p[:, c])
        pr, rc, _ = precision_recall_curve(yc, p[:, c])
        lab = CLASSES[task][c]
        col = PALETTE[0] if binary else PALETTE[c]
        axs[0].plot(fpr, tpr, lw=2, color=col, label=f"{lab} (AUC={auc(fpr, tpr):.3f})")
        axs[1].plot(rc, pr, lw=2, color=col, label=f"{lab} (AP={average_precision_score(yc, p[:, c]):.3f})")
    axs[0].plot([0, 1], [0, 1], ls="--", color=MUTED, lw=1)
    sub = "" if binary else " (one-vs-rest)"
    axs[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC" + sub)
    axs[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall" + sub)
    axs[0].legend(fontsize=7, frameon=False, loc="lower right")
    axs[1].legend(fontsize=7, frameon=False, loc="lower left")
    for a in axs:
        a.grid(alpha=0.25, lw=0.5)
    fig.tight_layout()
    save(fig, f"fig_roc_pr_{task}")


def plot_efficiency(task, main, eff):
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    for m in [PROPOSED] + BASELINES:
        n = NAMES[m]
        if n not in main.index:
            continue
        x, y, s = eff.loc[n, "GFLOPs"], main.loc[n, "QWK"], eff.loc[n, "Params (M)"]
        ax.scatter(x, y, s=s * 25 + 30, color=COLOR[m], alpha=0.85, edgecolor="white", linewidth=2, zorder=3)
        # Small models sit close together on the log axis; put their labels on opposite sides
        off = {"mobilenetv3": (-6, -12), "efficientnet_b0": (6, -12)}.get(m, (6, 4))
        ax.annotate(n, (x, y), xytext=off, textcoords="offset points", fontsize=7.5, color=INK,
                    ha="right" if off[0] < 0 else "left",
                    fontweight="bold" if m == PROPOSED else "normal")
    ax.set_xscale("log")
    ax.set(xlabel="GFLOPs at 384×384 (log scale)", ylabel="QWK (%)",
           title=f"QWK vs compute, {TASK_NAMES[task]}; bubble area ∝ parameters")
    ax.grid(alpha=0.25, lw=0.5)
    save(fig, f"fig_efficiency_{task}")


def plot_curves(task):
    """Validation accuracy and macro-F1 per epoch for LOAN-DR and the baselines."""
    fig, axs = plt.subplots(1, 2, figsize=(7, 2.8))
    for m in [PROPOSED] + BASELINES:
        f = f"{ROOT}/runs/{task}/{m}/log.json"
        if not os.path.exists(f):
            continue
        h = pd.DataFrame(json.load(open(f))["history"])
        lw = 2.2 if m == PROPOSED else 1.2
        axs[0].plot(h.epoch, h.val_acc * 100, color=COLOR[m], lw=lw, label=NAMES[m])
        axs[1].plot(h.epoch, h.val_f1 * 100, color=COLOR[m], lw=lw, label=NAMES[m])
    axs[0].set(xlabel="Epoch", ylabel="Validation accuracy (%)", title="Validation accuracy")
    axs[1].set(xlabel="Epoch", ylabel="Validation macro-F1 (%)", title="Validation macro-F1")
    axs[1].legend(fontsize=6.5, frameon=False, loc="lower right", ncol=2)
    for a in axs:
        a.grid(alpha=0.25, lw=0.5)
    fig.tight_layout()
    save(fig, f"fig_curves_{task}")


def main():
    os.makedirs(TAB, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    plot_distribution()
    plot_samples()
    plot_architecture()
    eff = efficiency()
    save_table(eff, "efficiency", "Model complexity and single-image inference time at 384×384")
    print(eff.to_string())

    for task in ["t2", "t3", "t1"]:
        tags = [t for t in [PROPOSED] + BASELINES if load(task, t) is not None]
        if PROPOSED not in tags:
            continue
        rows, ci_rows = {}, {}
        for t in tags:
            d = load(task, t)
            rows[NAMES[t]] = pd.Series(metrics(d["y"], d["probs"])) * 100
            lo, hi = bootstrap_ci(d["y"], d["probs"])
            ci_rows[NAMES[t]] = {m: f"[{lo[m] * 100:.2f}, {hi[m] * 100:.2f}]" for m in ["Acc", "F1", "QWK", "AUC"]}
        main_tab = pd.DataFrame(rows).T.round(2)
        save_table(main_tab.join(eff[["Params (M)", "GFLOPs"]]), f"{task}_main",
                   f"Test-set comparison on {TASK_NAMES[task]} (%)")
        save_table(pd.DataFrame(ci_rows).T, f"{task}_bootstrap_ci", f"95% bootstrap CIs on {TASK_NAMES[task]}")
        print(f"\n=== {TASK_NAMES[task]}\n{main_tab.round(2).to_string()}")

        if task == "t2":
            abl = {NAMES[t]: pd.Series(metrics(load(task, t)["y"], load(task, t)["probs"])) * 100
                   for t in [PROPOSED] + ABLATIONS if load(task, t) is not None}
            abl_tab = pd.DataFrame(abl).T.round(2)
            save_table(abl_tab, "t2_ablation", "Ablation of LOAN-DR components on T2 (%)")
            print(f"\n--- ablation\n{abl_tab.round(2).to_string()}")

        d = load(task, PROPOSED)
        pred = d["probs"].argmax(1)
        per_class = pd.DataFrame({
            "Precision": precision_score(d["y"], pred, average=None, zero_division=0) * 100,
            "Recall": recall_score(d["y"], pred, average=None, zero_division=0) * 100,
            "F1": f1_score(d["y"], pred, average=None) * 100, "Support": np.bincount(d["y"])},
            index=CLASSES[task]).round(2)
        save_table(per_class, f"{task}_per_class", f"Per-class results of LOAN-DR on {TASK_NAMES[task]} (%)")

        if len(tags) > 1:
            st = stat_tests(task, tags)
            save_table(st, f"{task}_stat_tests", f"Significance tests on {TASK_NAMES[task]}")
            print(f"\n--- significance\n{st.to_string()}")
        plot_confusion(task)
        plot_roc_pr(task)
        plot_curves(task)
        plot_efficiency(task, main_tab, eff)


if __name__ == "__main__":
    main()
