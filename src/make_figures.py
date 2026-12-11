"""Publication figures for paper 2 (BSPC). 300 dpi PNG + vector PDF."""
import os, glob, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix

CN = "/home/claude/merged/results"
TQ = "/home/claude/r5/r5dir/results"
OUT = "/home/claude/paper2/figures"
os.makedirs(OUT, exist_ok=True)

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
S = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]  # validated categorical order
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.titlesize": 9, "axes.titleweight": "bold", "savefig.dpi": 300,
                     "axes.spines.top": False, "axes.spines.right": False})

def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)

def pooled(root, ds, m):
    fs = sorted(glob.glob(f"{root}/{ds}/{m}/fold*.npz"))
    z = [np.load(f) for f in fs]
    idx = np.concatenate([a["test_idx"] for a in z]); o = np.argsort(idx)
    return np.concatenate([a["y_true"] for a in z])[o], np.concatenate([a["score"] for a in z])[o]

# ---------- Fig 1: pipeline ----------
def fig1():
    fig, ax = plt.subplots(figsize=(7.0, 6.2)); ax.set_xlim(0, 760); ax.set_ylim(712, 0); ax.axis("off")
    def box(cx, cy, w, h, name, body=None, accent=False):
        ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0,rounding_size=8",
                                    fc="#e8f0fb" if accent else "white", ec=S[0] if accent else INK2, lw=1.6 if accent else 0.9))
        if body:
            ax.text(cx, cy - 7, name, ha="center", va="center", fontsize=9, fontweight="bold", color=INK)
            ax.text(cx, cy + 12, body, ha="center", va="center", fontsize=7.2, color=INK2)
        else:
            ax.text(cx, cy, name, ha="center", va="center", fontsize=9, fontweight="bold", color=INK)
    def arrow(pts):
        xs, ys = zip(*pts); ax.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1],), color=INK2, lw=0.9)
        ax.annotate("", xy=pts[-1], xytext=pts[-2], arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.9, mutation_scale=8))
    L, R, M, w, h = 200, 560, 380, 300, 56
    box(M, 50, 260, 40, "Blood smear cell image")
    box(M, 130, 300, h, "Preprocessing", "adaptive median + bilateral filter")
    box(L, 250, w, h, "ROI segmentation", "SRED edges + SCAS watershed screen")
    box(L, 330, w, h, "SHOG + colour features", "29 slices × 36 + 47 = 1091-d")
    box(L, 410, w, h, "Binary PSO", "selects features, tunes SVM kernel")
    box(R, 250, w, h, "ResNet50 (ImageNet weights)", "fine-tuned per fold, 224 × 224")
    box(R, 330, w, h, "Global average pooling", "2048-d deep features")
    box(R, 410, w, h, "PCA", "256-d, fitted on training fold")
    box(M, 500, 360, h, "PSO-weighted fusion", "z(β): β = 0 gives deep features only", accent=True)
    box(M, 580, 320, h, "PSO-tuned SVM", "kernel, C, γ and β from training fold")
    box(M, 660, 320, 40, "ALL vs normal, or four classes")
    arrow([(M, 70), (M, 102)]); arrow([(M, 158), (M, 190), (L, 190), (L, 222)]); arrow([(M, 190), (R, 190), (R, 222)])
    for x in (L, R):
        arrow([(x, 278), (x, 302)]); arrow([(x, 358), (x, 382)])
    arrow([(260, 438), (260, 472)]); arrow([(500, 438), (500, 472)])
    arrow([(M, 528), (M, 552)]); arrow([(M, 608), (M, 640)])
    ax.text(L - 6, 183, "hand-crafted branch", ha="right", fontsize=7.5, color=INK2, style="italic")
    ax.text(R + 6, 183, "deep branch", ha="left", fontsize=7.5, color=INK2, style="italic")
    save(fig, "Fig1_pipeline")

# ---------- Fig 2: preprocessing and ROI stages ----------
def fig2():
    a = Image.open(f"{CN}/figures/cnmc_pipeline_stages.png").convert("RGB")
    b = Image.open(f"{TQ}/figures/taleqani_pipeline_stages.png").convert("RGB")
    fig, ax = plt.subplots(2, 1, figsize=(7.2, 2.9))
    for x, im, t in zip(ax, (a, b), ("Top row: C-NMC 2019 single cell", "Bottom row: Taleqani smear image")):
        x.imshow(im); x.axis("off"); x.set_title(t, loc="left", fontsize=8.5)
    fig.tight_layout(h_pad=0.4); save(fig, "Fig2_preprocessing_roi")

# ---------- Fig 3: fusion weight beta ----------
def fig3():
    beta = {}
    for name, root, ds in (("C-NMC 2019", CN, "cnmc"), ("Taleqani", TQ, "taleqani")):
        beta[name] = [json.load(open(f))["beta"] for f in sorted(glob.glob(f"{root}/{ds}/Proposed/fold*.json"))]
    fig, ax = plt.subplots(figsize=(3.5, 2.4)); x = np.arange(5); w = 0.36
    for i, (k, v) in enumerate(beta.items()):
        xs = x + (i - 0.5) * (w + 0.03)
        ax.bar(xs, v, w, color=S[i], label=f"{k} (mean {np.mean(v):.3f})", zorder=3)
        for xx, vv in zip(xs, v):
            if vv < 0.005: ax.text(xx, 0.004, "0", ha="center", va="bottom", fontsize=7, color=INK2)
    ax.set_xticks(x); ax.set_xticklabels([f"Fold {i+1}" for i in x]); ax.set_ylabel("Fusion weight β")
    ax.set_ylim(0, 0.32); ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    save(fig, "Fig5_fusion_weight")

# ---------- Fig 4: ROC ----------
ROC_M = [("HOG+SVM", "HOG + SVM", "--"), ("SHOG+CHE+PSO-SVM", "SHOG + colour + PSO-SVM", "-."),
         ("ResNet50", "ResNet50", ":"), ("Swin-T", "Swin-T", "-"), ("Proposed", "Proposed", "-")]
def fig4():
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3))
    for ax, root, ds, title in ((axs[0], CN, "cnmc", "(a) C-NMC 2019"), (axs[1], TQ, "taleqani", "(b) Taleqani (micro-average)")):
        for i, (m, lab, ls) in enumerate(ROC_M):
            y, s = pooled(root, ds, m)
            if s.shape[1] == 2:
                f, t, _ = roc_curve(y, s[:, 1]); auc = roc_auc_score(y, s[:, 1])
            else:
                Y = np.eye(s.shape[1])[y]; f, t, _ = roc_curve(Y.ravel(), s.ravel()); auc = roc_auc_score(Y, s, average="micro")
            ax.plot(f, t, ls, color=S[i], lw=2.2 if m == "Proposed" else 1.4, label=f"{lab} ({auc:.3f})")
        ax.plot([0, 1], [0, 1], color=GRID, lw=0.8)
        ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.set_title(title, loc="left")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.01); ax.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=6.8, loc="lower right", title="Method (AUC)", title_fontsize=7)
    fig.tight_layout(w_pad=2); save(fig, "Fig3_roc")

# ---------- Fig 5: confusion matrices ----------
def fig5():
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.1), gridspec_kw=dict(width_ratios=[1, 1.45]))
    for ax, root, ds, cls, title in ((axs[0], CN, "cnmc", ["Normal", "ALL"], "(a) C-NMC 2019"),
                                     (axs[1], TQ, "taleqani", ["Benign", "Early pre-B", "Pre-B", "Pro-B"], "(b) Taleqani")):
        y, s = pooled(root, ds, "Proposed"); cm = confusion_matrix(y, s.argmax(1)); rn = cm / cm.sum(1, keepdims=True)
        ax.imshow(rn, cmap="Blues", vmin=0, vmax=1)
        for (r, c), v in np.ndenumerate(cm):
            ax.text(c, r, f"{v}\n{rn[r, c]*100:.1f}%", ha="center", va="center", fontsize=7.5,
                    color="white" if rn[r, c] > 0.6 else INK)
        ax.set_xticks(range(len(cls))); ax.set_xticklabels(cls, rotation=20); ax.set_yticks(range(len(cls))); ax.set_yticklabels(cls)
        ax.set_xlabel("Predicted class"); ax.set_ylabel("True class"); ax.set_title(title, loc="left")
        for sp in ax.spines.values(): sp.set_visible(False)
        ax.tick_params(length=0)
    fig.tight_layout(w_pad=2.5); save(fig, "Fig4_confusion")

# ---------- Fig 6: Grad-CAM with readable labels ----------
def fig6():
    cn_lab = [("Normal", "Normal"), ("Normal", "ALL"), ("Normal", "Normal"), ("Normal", "Normal"),
              ("ALL", "ALL"), ("ALL", "Normal"), ("ALL", "ALL"), ("ALL", "ALL")]
    tq_lab = [("Benign", "Benign")] * 2 + [("Early pre-B", "Early pre-B")] * 2 + [("Pre-B", "Pre-B")] * 2 + [("Pro-B", "Pro-B")] * 2
    fig, axs = plt.subplots(2, 1, figsize=(7.2, 4.6))
    for ax, root, ds, labs, title in ((axs[0], CN, "cnmc", cn_lab, "(a) C-NMC 2019"), (axs[1], TQ, "taleqani", tq_lab, "(b) Taleqani")):
        im = Image.open(f"{root}/figures/{ds}_gradcam.png").convert("RGB"); W, H = im.size
        im = im.crop((0, 100, W, H)); ax.imshow(im); ax.axis("off")
        ax.set_title(title, loc="left", fontsize=8.5, pad=30)
        pw = W / 8
        for j, (t, p) in enumerate(labs):
            col = INK if t == p else "#c0392b"
            ax.text(pw * (j + 0.5), -12, f"True: {t}\nPred: {p}", ha="center", va="bottom", fontsize=6.3, color=col)
    fig.tight_layout(h_pad=1.2); save(fig, "Fig6_gradcam")

for f in (fig1, fig2, fig3, fig4, fig5, fig6):
    f(); print("done", f.__name__)
