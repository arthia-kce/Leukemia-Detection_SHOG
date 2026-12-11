# %% [markdown]
# # SHOG–PSO–ResNet50: Leukemia Detection Pipeline (Paper 2)
#
# Reproducible experiment notebook for the second paper from the thesis.
#
# **Proposed method:** preprocessing (adaptive median + bilateral filter) → ROI segmentation
# (Scaled Region Edge Detector + Screen Cluster Area Segmentation) → hand-crafted descriptors
# (Slicing HOG + colour-histogram statistics) → binary PSO feature selection with PSO-tuned SVM
# → fusion with fine-tuned ResNet50 deep features → PSO-tuned SVM classifier.
#
# **Evaluation:** 5-fold cross-validation (subject-level on C-NMC 2019), ablation study,
# six CNN/transformer baselines, McNemar tests, ROC/AUC, confusion matrices, Grad-CAM,
# PSO convergence, inference time, preprocessing quality (MSE/PSNR/SSIM/MAE).
#
# **How to run on Kaggle:** add the datasets `andrewmvd/leukemia-classification` (C-NMC 2019)
# and `mehradaria/leukemia` (Taleqani ALL), turn on GPU (T4 or P100) and Internet, then Run All.
# Every fold result is saved as soon as it finishes, so an interrupted run can be resumed (see RESUME_DIR).

# %%
# ============================== CONFIGURATION ==============================
import os, sys, json, time, glob, math, random, warnings
warnings.filterwarnings("ignore")

CFG = dict(
    # --- data -----------------------------------------------------------------
    INPUT_ROOT=os.environ.get("INPUT_ROOT", "/kaggle/input"),
    OUT_DIR=os.environ.get("OUT_DIR", "/kaggle/working/results"),
    CACHE_DIR=os.environ.get("CACHE_DIR", "/tmp/shog_cache"),   # large image cache, NOT saved in the output
    RESUME_DIR=os.environ.get("RESUME_DIR", ""),   # e.g. /kaggle/input/<your-previous-output>/results
    FORCE_RERUN=[],                                # methods to recompute after resuming, e.g. ["Proposed", "Proposed(noPreproc)"]
    DATASETS=["cnmc", "taleqani"],                 # which datasets to run
    IMG_SIZE=224,
    FEAT_SIZE=128,                                 # image size for hand-crafted features
    # --- cross-validation ---------------------------------------------------------
    N_FOLDS=5,
    FOLDS_TO_RUN=None,                             # None = all folds, or e.g. [0, 1]
    SEED=42,
    # --- CNN training -------------------------------------------------------------
    PRETRAINED=True,
    EPOCHS=12,
    PATIENCE=4,
    BATCH=32,
    LR_CNN=1e-4,
    LR_TRANSFORMER=5e-5,
    NUM_WORKERS=2,
    BASELINES=["vgg16", "densenet121", "efficientnet_b0", "mobilenetv3", "vit_small", "swin_tiny"],
    # --- PSO ------------------------------------------------------------------------
    PSO_PARTICLES=20,
    PSO_ITERS=30,
    PSO_ALPHA=0.02,          # weight of feature-count penalty in fitness
    PSO_SUBSAMPLE=2000,      # training samples used inside the PSO fitness
    PSO_REGEN=0.20,          # fraction of worst particles "regenerated" to best kernel (thesis Sec. 4.9)
    FUSION_PCA=256,          # ResNet50 2048-d features reduced to this before fusion
    # --- extras ---------------------------------------------------------------------
    RUN_PREPROC_ABLATION=True,   # retrains ResNet50 on raw images (no AMF/bilateral) -> extra GPU time
    PREPROC_QUALITY_SAMPLES=200,
    MAX_IMAGES=None,             # set e.g. 600 for a quick smoke test
    QUICK=False,                 # tiny settings for a smoke test
)
if os.environ.get("QUICK") == "1":
    CFG.update(QUICK=True)
if CFG["QUICK"]:
    CFG.update(EPOCHS=1, PATIENCE=1, PSO_PARTICLES=4, PSO_ITERS=2, PSO_SUBSAMPLE=120,
               N_FOLDS=2, FUSION_PCA=16, PREPROC_QUALITY_SAMPLES=6, BATCH=8,
               BASELINES=["mobilenetv3"], NUM_WORKERS=0)
for k in ["PRETRAINED"]:
    if os.environ.get(k) is not None:
        CFG[k] = os.environ[k] == "1"
if os.environ.get("MAX_IMAGES"):
    CFG["MAX_IMAGES"] = int(os.environ["MAX_IMAGES"])
os.makedirs(CFG["OUT_DIR"], exist_ok=True)
print(json.dumps(CFG, indent=1))

# %%
import numpy as np, pandas as pd, cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from scipy.stats import skew
from joblib import Parallel, delayed
from skimage.segmentation import watershed
from skimage.feature import peak_local_max
from skimage.measure import regionprops, label as sk_label
from skimage.metrics import structural_similarity, peak_signal_noise_ratio
from skimage.feature import hog as sk_hog
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, matthews_corrcoef, cohen_kappa_score,
                             confusion_matrix, roc_curve)
import torch, torch.nn as nn, torch.nn.functional as F
import timm

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", DEVICE, "| torch", torch.__version__, "| timm", timm.__version__)
if DEVICE == "cpu" and not CFG["QUICK"] and os.path.isdir("/kaggle"):
    raise RuntimeError("STOP: GPU is OFF. In Kaggle: Settings -> Accelerator -> GPU T4 x2, then run again.")

def seed_everything(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
seed_everything(CFG["SEED"])

def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f: json.dump(obj, f, indent=1, default=float)

# Resume support: copy finished results from a previous Kaggle output
if CFG["RESUME_DIR"] and os.path.isdir(CFG["RESUME_DIR"]):
    import shutil
    shutil.copytree(CFG["RESUME_DIR"], CFG["OUT_DIR"], dirs_exist_ok=True, ignore=shutil.ignore_patterns("_cache", "*.zip"))
    print("Resumed results from", CFG["RESUME_DIR"])
if CFG["FORCE_RERUN"]:
    import shutil
    for d in glob.glob(os.path.join(CFG["OUT_DIR"], "*")):
        for m in CFG["FORCE_RERUN"]:
            t = os.path.join(d, m)
            if os.path.isdir(t): shutil.rmtree(t); print("will recompute:", t)

# %% [markdown]
# ## 1. Datasets
# * **C-NMC 2019** (ISBI challenge, TCIA): segmented single-cell images, ALL vs normal (hem).
#   Subject ID parsed from file names (`UID_<subject>_<image>_<cell>_<class>.bmp`) → subject-level folds.
# * **Taleqani ALL** (Aria et al.): peripheral blood smear images, 4 classes (Benign, Early, Pre, Pro).
#   No patient IDs are released, so folds are image-level stratified (stated as a limitation in the paper).

# %%
IMG_EXT = (".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff")

def _find_dirs(root, predicate, max_depth=7):
    hits = []
    root_depth = root.rstrip("/").count("/")
    for d, subdirs, _ in os.walk(root):
        if d.count("/") - root_depth > max_depth:
            subdirs[:] = []; continue
        if predicate(d, subdirs): hits.append(d)
    return hits

def load_cnmc(root):
    tr = _find_dirs(root, lambda d, s: os.path.basename(d) == "training_data" and any(x.startswith("fold_") for x in s))
    if not tr: return None
    tr = tr[0]; rows = []
    for p in glob.glob(os.path.join(tr, "fold_*", "*", "*")):
        if not p.lower().endswith(IMG_EXT): continue
        cls = os.path.basename(os.path.dirname(p)).lower()
        if cls not in ("all", "hem"): continue
        name = os.path.basename(p)
        rows.append(dict(path=p, label=1 if cls == "all" else 0, subject=name.split("_")[1]))
    # labelled preliminary test set (validation_data) -> add to the pool
    base = os.path.dirname(tr)
    csvs = glob.glob(os.path.join(base, "validation_data", "*.csv"))
    if csvs:
        df = pd.read_csv(csvs[0]); cols = {c.lower(): c for c in df.columns}
        new_c = next((cols[c] for c in cols if "new" in c), None)
        lab_c = next((cols[c] for c in cols if "label" in c), None)
        pid_c = next((cols[c] for c in cols if "patient" in c or "id" in c), None)
        img_dirs = _find_dirs(os.path.join(base, "validation_data"),
                              lambda d, s: any(f.lower().endswith(IMG_EXT) for f in os.listdir(d)))
        if new_c and lab_c and pid_c and img_dirs:
            for _, r in df.iterrows():
                p = os.path.join(img_dirs[0], str(r[new_c]))
                if os.path.exists(p):
                    rows.append(dict(path=p, label=int(r[lab_c]), subject=str(r[pid_c]).split("_")[1]))
    df = pd.DataFrame(rows)
    return dict(name="cnmc", df=df, classes=["hem (normal)", "ALL"], grouped=True)

def load_taleqani(root):
    want = {"benign", "early", "pre", "pro"}
    hits = _find_dirs(root, lambda d, s: want.issubset({x.lower() for x in s}))
    if not hits: return None
    hits.sort(key=lambda d: (0 if "original" in d.lower() else 1, len(d)))   # prefer the un-segmented originals
    d0 = hits[0]; classes = ["Benign", "Early", "Pre", "Pro"]; rows = []
    sub = {x.lower(): x for x in os.listdir(d0)}
    for i, c in enumerate(classes):
        for p in glob.glob(os.path.join(d0, sub[c.lower()], "*")):
            if p.lower().endswith(IMG_EXT): rows.append(dict(path=p, label=i, subject=os.path.basename(p)))
    return dict(name="taleqani", df=pd.DataFrame(rows), classes=classes, grouped=False)

LOADERS = dict(cnmc=load_cnmc, taleqani=load_taleqani)

def get_dataset(name):
    ds = LOADERS[name](CFG["INPUT_ROOT"])
    if ds is None or len(ds["df"]) == 0:
        print(f"[skip] dataset '{name}' not found under {CFG['INPUT_ROOT']}"); return None
    df = ds["df"].sample(frac=1, random_state=CFG["SEED"]).reset_index(drop=True)
    if CFG["MAX_IMAGES"] and len(df) > CFG["MAX_IMAGES"]:
        df = df.groupby("label", group_keys=False).apply(
            lambda g: g.sample(min(len(g), CFG["MAX_IMAGES"] // df.label.nunique()), random_state=CFG["SEED"]))
        df = df.reset_index(drop=True)
    ds["df"] = df
    print(f"{name}: {len(df)} images, {df.subject.nunique()} groups, class counts {df.label.value_counts().sort_index().tolist()}")
    return ds

def make_folds(ds):
    df = ds["df"]; y = df.label.values; k = CFG["N_FOLDS"]
    if ds["grouped"]:
        splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=CFG["SEED"])
        return list(splitter.split(np.zeros(len(y)), y, df.subject.values))
    return list(StratifiedKFold(n_splits=k, shuffle=True, random_state=CFG["SEED"]).split(np.zeros(len(y)), y))

# %% [markdown]
# ## 2. Preprocessing — adaptive median filter (AMF) + bilateral filter (BF)
# AMF (stage A/B algorithm, windows 3→5→7) removes impulse noise while keeping edges;
# the bilateral filter then smooths while preserving the cell/nucleus boundaries.

# %%
def adaptive_median(img, max_win=7):
    """Vectorised adaptive median filter, applied per channel (uint8)."""
    if img.ndim == 3:
        return np.stack([adaptive_median(img[..., c], max_win) for c in range(img.shape[2])], -1)
    out = img.copy(); done = np.zeros(img.shape, bool)
    for w in range(3, max_win + 1, 2):
        k = np.ones((w, w), np.uint8)
        zmed = cv2.medianBlur(img, w); zmin = cv2.erode(img, k); zmax = cv2.dilate(img, k)
        stage_a = (zmin < zmed) & (zmed < zmax) & ~done
        keep = stage_a & (zmin < img) & (img < zmax)
        out[stage_a & ~keep] = zmed[stage_a & ~keep]
        done |= stage_a
    out[~done] = cv2.medianBlur(img, max_win)[~done]
    return out

def preprocess(img_rgb):
    x = adaptive_median(img_rgb)
    return cv2.bilateralFilter(x, d=9, sigmaColor=50, sigmaSpace=50)

def read_rgb(path, size):
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None: raise IOError(path)
    return cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), (size, size), interpolation=cv2.INTER_AREA)

def build_cache(ds):
    """Returns raw and preprocessed uint8 arrays (N,H,W,3), cached on disk."""
    cdir = CFG["CACHE_DIR"]; os.makedirs(cdir, exist_ok=True)
    f = os.path.join(cdir, f"{ds['name']}_{len(ds['df'])}_{CFG['IMG_SIZE']}.npz")
    if os.path.exists(f):
        z = np.load(f); return z["raw"], z["pre"]
    t = time.time()
    raw = Parallel(n_jobs=-1, batch_size=64)(delayed(read_rgb)(p, CFG["IMG_SIZE"]) for p in ds["df"].path)
    raw = np.stack(raw)
    pre = np.stack(Parallel(n_jobs=-1, batch_size=64)(delayed(preprocess)(im) for im in raw))
    np.savez(f, raw=raw, pre=pre)
    print(f"cache built in {time.time()-t:.0f}s")
    return raw, pre

# %% [markdown]
# ## 3. ROI segmentation — SRED + SCAS
# * **SRED (Scaled Region Edge Detector):** Sobel gradients on Gaussian scale-space (σ = 1, 2, 3),
#   scale-normalised; each pixel keeps the scale with the maximum gradient magnitude.
# * **SCAS (Screen Cluster Area Segmentation):** marker-controlled watershed on the SRED magnitude;
#   catchment basins are *screened* by area and compactness P²/A, removing over-segmented fragments.

# %%
def sred(gray, sigmas=(1, 2, 3)):
    g = gray.astype(np.float32) / 255.0; best = None; theta = None
    for s in sigmas:
        gs = cv2.GaussianBlur(g, (0, 0), s)
        gx = cv2.Sobel(gs, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(gs, cv2.CV_32F, 0, 1, ksize=3)
        mag = s * np.sqrt(gx ** 2 + gy ** 2)            # scale-normalised magnitude
        ang = np.arctan2(gy, gx)
        if best is None: best, theta = mag, ang
        else:
            m = mag > best; best = np.where(m, mag, best); theta = np.where(m, ang, theta)
    return best, theta

def scas(img_rgb, min_area_frac=0.002, max_compactness=40.0):
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV); sat = hsv[..., 1]
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    _, fg = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    if fg.sum() < 20: return np.ones_like(fg)
    mag, _ = sred(gray)
    dist = ndi.distance_transform_edt(fg)
    peaks = peak_local_max(dist, min_distance=7, labels=sk_label(fg))
    markers = np.zeros(fg.shape, np.int32)
    for i, (r, c) in enumerate(peaks, 1): markers[r, c] = i
    if markers.max() == 0: return fg
    lab = watershed(mag, markers, mask=fg)
    keep = np.zeros(fg.shape, bool); min_area = min_area_frac * fg.size
    for rp in regionprops(lab):
        if rp.area >= min_area and (rp.perimeter ** 2) / max(rp.area, 1) <= max_compactness:
            keep[lab == rp.label] = True
    return keep if keep.sum() >= 20 else fg

# %% [markdown]
# ## 4. Hand-crafted descriptors
# ### Slicing Histogram of Oriented Gradients (SHOG)
# Let *I* be the ROI-masked grey image (128×128). Gradient magnitude *m* and unsigned orientation
# θ ∈ [0°,180°) are computed once. *I* is **sliced** into a set of rectangular regions
# S = {whole image} ∪ {2×2 grid} ∪ {4×4 grid} ∪ {4 horizontal strips} ∪ {4 vertical strips} (|S| = 29).
# Each slice is split into 2×2 cells; each cell gives a 9-bin magnitude-weighted orientation histogram,
# so a slice yields a 36-d vector, normalised with L2-Hys (clip 0.2). SHOG = concatenation (29×36 = 1044-d).
# Multi-granularity grid slices capture local nuclear texture; strip slices capture elongated
# chromatin/membrane orientation patterns that square cells miss.
#
# ### Colour-histogram evaluation (CHE)
# Over ROI pixels in HSV: mean, std, skewness, energy Σp², entropy −Σp log₂p for each channel (15-d),
# plus normalised 16-bin hue and saturation histograms (32-d) → 47-d.

# %%
NBINS = 9

def _slices(n):
    S = [(0, n, 0, n)]
    for g in (2, 4):
        s = n // g
        S += [(r * s, (r + 1) * s, c * s, (c + 1) * s) for r in range(g) for c in range(g)]
    s = n // 4
    S += [(r * s, (r + 1) * s, 0, n) for r in range(4)]
    S += [(0, n, c * s, (c + 1) * s) for c in range(4)]
    return S

SLICES = _slices(CFG["FEAT_SIZE"])

def _l2hys(v, clip=0.2, eps=1e-6):
    v = v / (np.linalg.norm(v) + eps); v = np.minimum(v, clip)
    return v / (np.linalg.norm(v) + eps)

def shog(gray):
    g = gray.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=1); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=1)
    mag = np.sqrt(gx ** 2 + gy ** 2); ang = (np.degrees(np.arctan2(gy, gx)) % 180.0)
    b = np.minimum((ang / (180.0 / NBINS)).astype(np.int32), NBINS - 1)
    feats = []
    for (r0, r1, c0, c1) in SLICES:
        rh, ch = (r1 - r0) // 2, (c1 - c0) // 2; v = []
        for (a0, a1, d0, d1) in [(r0, r0 + rh, c0, c0 + ch), (r0, r0 + rh, c0 + ch, c1),
                                 (r0 + rh, r1, c0, c0 + ch), (r0 + rh, r1, c0 + ch, c1)]:
            v.append(np.bincount(b[a0:a1, d0:d1].ravel(), weights=mag[a0:a1, d0:d1].ravel(), minlength=NBINS))
        feats.append(_l2hys(np.concatenate(v)))
    return np.concatenate(feats).astype(np.float32)

def colour_features(img_rgb, mask):
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 0] /= 180.0; hsv[..., 1:] /= 255.0
    px = hsv[mask] if mask.sum() > 10 else hsv.reshape(-1, 3)
    f = []
    for c in range(3):
        x = px[:, c]; p, _ = np.histogram(x, bins=32, range=(0, 1)); p = p / max(p.sum(), 1)
        f += [x.mean(), x.std(), float(np.nan_to_num(skew(x))), (p ** 2).sum(), -(p[p > 0] * np.log2(p[p > 0])).sum()]
    for c in (0, 1):
        h, _ = np.histogram(px[:, c], bins=16, range=(0, 1)); f += list(h / max(h.sum(), 1))
    return np.array(f, np.float32)

def handcrafted(img_rgb):
    n = CFG["FEAT_SIZE"]
    im = cv2.resize(img_rgb, (n, n), interpolation=cv2.INTER_AREA)
    mask = scas(im)
    gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) * mask
    return np.concatenate([shog(gray.astype(np.uint8)), colour_features(im, mask)])

def global_hog(img_rgb):
    g = cv2.cvtColor(cv2.resize(img_rgb, (128, 128)), cv2.COLOR_RGB2GRAY)
    return sk_hog(g, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), block_norm="L2-Hys").astype(np.float32)

def feature_cache(ds, imgs, tag, fn):
    f = os.path.join(CFG["CACHE_DIR"], f"{ds['name']}_{len(imgs)}_{tag}.npy")
    if os.path.exists(f): return np.load(f)
    t = time.time()
    X = np.stack(Parallel(n_jobs=-1, batch_size=64)(delayed(fn)(im) for im in imgs))
    np.save(f, X); print(f"{tag} features {X.shape} in {time.time()-t:.0f}s")
    return X

N_SHOG = len(SLICES) * 4 * NBINS

# %% [markdown]
# ## 5. PSO feature selection + PSO-tuned SVM (thesis Sec. 4.9)
# Each particle = [binary feature mask (BPSO, sigmoid transfer) | log₁₀C | log₁₀γ′ | kernel type | fusion weight β].
# In the fusion stage (no mask), β ∈ [0,1] balances the deep block P (d_P dims) and the hand-crafted block H (d_H dims):
# Z = [√((1−β)·D/d_P)·P , √(β·D/d_H)·H], D = d_P + d_H, so E‖z‖² = D for any β (keeps γ on the same scale).
# β = 0 recovers the deep-only classifier, so the optimised fusion cannot be worse on the fitness data.
# Velocity update uses Clerc's constriction factor χ = 2/|2−φ−√(φ²−4φ)|, φ = φ₁+φ₂ = 4.1 (χ ≈ 0.7298).
# Fitness (minimised) = (1−α)(1 − balanced-accuracy₃-fold-CV) + α·(selected/total).
# After every iteration the worst ρ = 20 % particles whose kernel differs from the global best are
# **regenerated**: their kernel is switched to the global-best kernel and C, γ re-initialised near the best.
# PSO runs only on the training part of each fold (no test leakage).

# %%
KERNELS = ["rbf", "linear", "poly", "sigmoid"]
PHI1 = PHI2 = 2.05; PHI = PHI1 + PHI2
CHI = 2.0 / abs(2 - PHI - math.sqrt(PHI ** 2 - 4 * PHI))

def _make_svc(logC, logG, kidx, n_feat):
    return SVC(C=10 ** logC, gamma=(10 ** logG) / max(n_feat, 1), kernel=KERNELS[int(kidx)],
               degree=3, max_iter=20000, cache_size=500, class_weight="balanced")

def _cv_score(X, y, groups, logC, logG, kidx, seed):
    k = 3
    if groups is not None and len(np.unique(groups)) >= k:
        spl = StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(X, y, groups)
    else:
        spl = StratifiedKFold(k, shuffle=True, random_state=seed).split(X, y)
    s = []
    for tr, va in spl:
        m = _make_svc(logC, logG, kidx, X.shape[1]).fit(X[tr], y[tr])
        s.append(balanced_accuracy_score(y[va], m.predict(X[va])))
    return float(np.mean(s))

def fuse(X, split, beta):
    """Block-weighted fusion of [deep | hand-crafted] standardised features."""
    if split is None: return X
    D = X.shape[1]; dP, dH = split, D - split
    return np.hstack([X[:, :split] * math.sqrt((1 - beta) * D / dP), X[:, split:] * math.sqrt(beta * D / max(dH, 1))])

def pso(X, y, groups=None, select=True, n_particles=None, iters=None, seed=0, fusion_split=None):
    rng = np.random.default_rng(seed)
    n_particles = n_particles or CFG["PSO_PARTICLES"]; iters = iters or CFG["PSO_ITERS"]
    # stratified subsample for the fitness
    if len(y) > CFG["PSO_SUBSAMPLE"]:
        idx = np.concatenate([rng.choice(np.where(y == c)[0],
                              max(2, int(CFG["PSO_SUBSAMPLE"] * (y == c).mean())), replace=False) for c in np.unique(y)])
        X, y = X[idx], y[idx]; groups = None if groups is None else groups[idx]
    D = X.shape[1] if select else 0
    lo = np.array([-1.0, -2.0, 0.0, 0.0]); hi = np.array([3.0, 1.0, len(KERNELS) - 1e-3, 1.0])
    vb = rng.uniform(-1, 1, (n_particles, D)); xb = (rng.random((n_particles, D)) < 0.5).astype(np.int8)
    xc = rng.uniform(lo, hi, (n_particles, 4)); xc[:, 2] = np.arange(n_particles) % len(KERNELS) + 0.5  # equal kernels
    vc = rng.uniform(-(hi - lo), hi - lo, (n_particles, 4)) * 0.1
    if fusion_split is not None: xc[0, 3] = 0.0; xc[1 % n_particles, 3] = 0.5   # seed deep-only and balanced particles

    def fitness(bits, c):
        cols = np.where(bits)[0] if select else np.arange(X.shape[1])
        if select and len(cols) < 10: return 1.0, 0.0
        acc = _cv_score(fuse(X[:, cols], fusion_split, c[3]), y, groups, c[0], c[1], c[2], seed)
        frac = len(cols) / X.shape[1] if select else 0.0
        return (1 - CFG["PSO_ALPHA"]) * (1 - acc) + CFG["PSO_ALPHA"] * frac, acc

    fit = np.array([fitness(xb[i], xc[i])[0] for i in range(n_particles)])
    pb_b, pb_c, pb_f = xb.copy(), xc.copy(), fit.copy()
    g = int(np.argmin(fit)); gb_b, gb_c, gb_f = xb[g].copy(), xc[g].copy(), fit[g]
    hist = [dict(iter=0, best_fitness=float(gb_f), mean_fitness=float(fit.mean()),
                 n_selected=int(gb_b.sum()) if select else X.shape[1], kernel=KERNELS[int(gb_c[2])], beta=float(gb_c[3]))]
    for it in range(1, iters + 1):
        r1, r2 = rng.random((2, n_particles, D)); q1, q2 = rng.random((2, n_particles, 4))
        if select:
            vb = CHI * (vb + PHI1 * r1 * (pb_b - xb) + PHI2 * r2 * (gb_b[None] - xb))
            vb = np.clip(vb, -4, 4); xb = (rng.random(vb.shape) < 1 / (1 + np.exp(-vb))).astype(np.int8)
        vc = CHI * (vc + PHI1 * q1 * (pb_c - xc) + PHI2 * q2 * (gb_c[None] - xc))
        xc = np.clip(xc + vc, lo, hi)
        fit = np.array([fitness(xb[i], xc[i])[0] for i in range(n_particles)])
        better = fit < pb_f
        pb_b[better], pb_c[better], pb_f[better] = xb[better], xc[better], fit[better]
        g = int(np.argmin(pb_f))
        if pb_f[g] < gb_f: gb_b, gb_c, gb_f = pb_b[g].copy(), pb_c[g].copy(), pb_f[g]
        # regeneration of the worst particles to the best kernel type
        n_reg = int(round(CFG["PSO_REGEN"] * n_particles))
        worst = [i for i in np.argsort(-fit) if int(xc[i, 2]) != int(gb_c[2])][:n_reg]
        for i in worst:
            xc[i, 2] = gb_c[2]; xc[i, :2] = np.clip(gb_c[:2] + rng.normal(0, 0.3, 2), lo[:2], hi[:2])
        hist.append(dict(iter=it, best_fitness=float(gb_f), mean_fitness=float(fit.mean()),
                         n_selected=int(gb_b.sum()) if select else X.shape[1], kernel=KERNELS[int(gb_c[2])], beta=float(gb_c[3])))
    mask = gb_b.astype(bool) if select else np.ones(X.shape[1], bool)
    return dict(mask=mask, logC=float(gb_c[0]), logG=float(gb_c[1]), kernel=int(gb_c[2]), beta=float(gb_c[3]), history=hist)

# %% [markdown]
# ## 6. CNN training (ResNet50 + baselines) and Grad-CAM

# %%
TIMM_NAMES = dict(resnet50="resnet50", vgg16="vgg16.tv_in1k", densenet121="densenet121",
                  efficientnet_b0="efficientnet_b0", mobilenetv3="mobilenetv3_large_100",
                  vit_small="vit_small_patch16_224", swin_tiny="swin_tiny_patch4_window7_224")
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

class ArrDS(torch.utils.data.Dataset):
    def __init__(self, imgs, y, idx, train):
        self.imgs, self.y, self.idx, self.train = imgs, y, idx, train
    def __len__(self): return len(self.idx)
    def __getitem__(self, i):
        j = self.idx[i]; im = self.imgs[j]
        if self.train:
            if random.random() < 0.5: im = im[:, ::-1]
            if random.random() < 0.5: im = im[::-1]
            k = random.randint(0, 3); im = np.rot90(im, k)
            if random.random() < 0.5:   # mild brightness/contrast jitter (stain variation)
                a = random.uniform(0.9, 1.1); b = random.uniform(-10, 10)
                im = np.clip(im.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
        x = torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1).float() / 255.0
        return x, int(self.y[j])

def _norm(x): return (x - MEAN.to(x.device)) / STD.to(x.device)

def make_model(arch, n_classes):
    return timm.create_model(TIMM_NAMES[arch], pretrained=CFG["PRETRAINED"], num_classes=n_classes)

@torch.no_grad()
def predict(model, imgs, idx, bs=64):
    model.eval(); dl = torch.utils.data.DataLoader(ArrDS(imgs, np.zeros(len(imgs), int), idx, False),
                                                    batch_size=bs, num_workers=CFG["NUM_WORKERS"])
    out = []
    for x, _ in dl:
        with torch.autocast(device_type="cuda", enabled=DEVICE == "cuda"):
            out.append(torch.softmax(model(_norm(x.to(DEVICE))).float(), 1).cpu().numpy())
    return np.concatenate(out)

@torch.no_grad()
def deep_features(model, imgs, idx, bs=64):
    model.eval(); dl = torch.utils.data.DataLoader(ArrDS(imgs, np.zeros(len(imgs), int), idx, False),
                                                    batch_size=bs, num_workers=CFG["NUM_WORKERS"])
    out = []
    for x, _ in dl:
        with torch.autocast(device_type="cuda", enabled=DEVICE == "cuda"):
            f = model.forward_head(model.forward_features(_norm(x.to(DEVICE))), pre_logits=True)
        out.append(f.float().cpu().numpy())
    return np.concatenate(out)

def inner_split(y, groups, tr_idx, seed):
    """10 % of the training part (by subject when available) for early stopping."""
    if groups is not None:
        g = np.unique(groups[tr_idx]); rng = np.random.default_rng(seed); rng.shuffle(g)
        vg = set(g[:max(1, len(g) // 10)]); m = np.array([groups[i] in vg for i in tr_idx])
        if 0 < m.sum() < len(tr_idx) and len(np.unique(y[tr_idx[m]])) == len(np.unique(y)):
            return tr_idx[~m], tr_idx[m]
    rng = np.random.default_rng(seed); p = rng.permutation(tr_idx); n = max(1, len(p) // 10)
    return p[n:], p[:n]

def train_cnn(arch, imgs, y, tr_idx, va_idx, n_classes, seed):
    seed_everything(seed)
    model = make_model(arch, n_classes).to(DEVICE)
    lr = CFG["LR_TRANSFORMER"] if arch in ("vit_small", "swin_tiny") else CFG["LR_CNN"]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=CFG["EPOCHS"])
    cw = torch.tensor(len(tr_idx) / (n_classes * np.bincount(y[tr_idx], minlength=n_classes).clip(1)), dtype=torch.float32)
    crit = nn.CrossEntropyLoss(weight=cw.to(DEVICE))
    scaler = torch.cuda.amp.GradScaler(enabled=DEVICE == "cuda")
    dl = torch.utils.data.DataLoader(ArrDS(imgs, y, tr_idx, True), batch_size=CFG["BATCH"], shuffle=True,
                                     num_workers=CFG["NUM_WORKERS"], drop_last=len(tr_idx) > CFG["BATCH"])
    best, best_state, bad, hist = -1, None, 0, []
    for ep in range(CFG["EPOCHS"]):
        model.train(); tl, tc, tn = 0.0, 0, 0; t0 = time.time()
        for x, t in dl:
            x, t = _norm(x.to(DEVICE)), t.to(DEVICE)
            with torch.autocast(device_type="cuda", enabled=DEVICE == "cuda"):
                o = model(x); loss = crit(o, t)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tl += loss.item() * len(t); tc += (o.argmax(1) == t).sum().item(); tn += len(t)
        sched.step()
        pv = predict(model, imgs, va_idx); vloss = float(F.nll_loss(torch.log(torch.tensor(pv) + 1e-8), torch.tensor(y[va_idx])))
        vbacc = balanced_accuracy_score(y[va_idx], pv.argmax(1))
        hist.append(dict(epoch=ep + 1, train_loss=tl / tn, train_acc=tc / tn, val_loss=vloss,
                         val_bacc=vbacc, val_acc=accuracy_score(y[va_idx], pv.argmax(1)), sec=time.time() - t0))
        print(f"   [{arch}] ep {ep+1}: train_loss {tl/tn:.3f} acc {tc/tn:.3f} | val_loss {vloss:.3f} bacc {vbacc:.3f}")
        if vbacc > best: best, bad, best_state = vbacc, 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= CFG["PATIENCE"]: break
    model.load_state_dict(best_state)
    return model, hist

def grad_cam(model, x):
    """Grad-CAM on the last residual stage (layer4) of timm ResNet50."""
    acts, grads = {}, {}
    layer = model.layer4
    h1 = layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("g", go[0]))
    model.eval(); x = _norm(x.to(DEVICE)).requires_grad_(True)
    out = model(x); cls = out.argmax(1)
    model.zero_grad(); out.gather(1, cls[:, None]).sum().backward()
    w = grads["g"].mean((2, 3), keepdim=True)                      # alpha_k^c  (thesis Eq. 4.53)
    cam = F.relu((w * acts["a"]).sum(1))                            # ReLU(sum_k alpha_k A^k)  (Eq. 4.54)
    cam = F.interpolate(cam[:, None], size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    cam = (cam - cam.amin((1, 2), keepdim=True)) / (cam.amax((1, 2), keepdim=True) - cam.amin((1, 2), keepdim=True) + 1e-8)
    h1.remove(); h2.remove()
    return cam.detach().cpu().numpy(), cls.cpu().numpy()

# %% [markdown]
# ## 7. Metrics

# %%
def metrics(y, score, n_classes):
    pred = score.argmax(1); m = dict(accuracy=accuracy_score(y, pred), balanced_accuracy=balanced_accuracy_score(y, pred),
                                     mcc=matthews_corrcoef(y, pred), kappa=cohen_kappa_score(y, pred))
    if n_classes == 2:
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        m.update(precision=precision_score(y, pred, zero_division=0), sensitivity=recall_score(y, pred, zero_division=0),
                 specificity=tn / max(tn + fp, 1), f1=f1_score(y, pred, zero_division=0),
                 f1_weighted=f1_score(y, pred, average="weighted"))
        try: m["auc"] = roc_auc_score(y, score[:, 1])
        except ValueError: m["auc"] = float("nan")
    else:
        cm = confusion_matrix(y, pred, labels=list(range(n_classes)))
        spec = [(cm.sum() - cm[i].sum() - cm[:, i].sum() + cm[i, i]) / max(cm.sum() - cm[i].sum(), 1) for i in range(n_classes)]
        m.update(precision=precision_score(y, pred, average="macro", zero_division=0),
                 sensitivity=recall_score(y, pred, average="macro", zero_division=0), specificity=float(np.mean(spec)),
                 f1=f1_score(y, pred, average="macro", zero_division=0), f1_weighted=f1_score(y, pred, average="weighted"))
        try: m["auc"] = roc_auc_score(y, score, multi_class="ovr", average="macro")
        except ValueError: m["auc"] = float("nan")
    return {k: float(v) for k, v in m.items()}

def svm_scores(model, X, n_classes):
    d = model.decision_function(X)
    if n_classes == 2:
        d = d.reshape(-1); p1 = 1 / (1 + np.exp(-d)); return np.stack([1 - p1, p1], 1)
    e = np.exp(d - d.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)

def save_fold(ds, method, fold, y_true, score, test_idx, extra=None):
    d = os.path.join(CFG["OUT_DIR"], ds["name"], method); os.makedirs(d, exist_ok=True)
    np.savez(os.path.join(d, f"fold{fold}.npz"), y_true=y_true, score=score, test_idx=test_idx)
    m = metrics(y_true, score, len(ds["classes"])); m.update(extra or {})
    save_json(m, os.path.join(d, f"fold{fold}.json"))
    print(f"   -> {method:28s} acc {m['accuracy']:.4f}  bacc {m['balanced_accuracy']:.4f}  f1 {m['f1']:.4f}  auc {m['auc']:.4f}")

def done(ds, method, fold):
    return os.path.exists(os.path.join(CFG["OUT_DIR"], ds["name"], method, f"fold{fold}.json"))

def fit_svm(Xtr, ytr, Xte, n_classes, params=None):
    sc = StandardScaler().fit(Xtr); Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    p = params or dict(logC=0.0, logG=0.0, kernel=0)   # default: RBF, C=1, gamma=1/n_features
    m = _make_svc(p["logC"], p["logG"], p["kernel"], Xtr.shape[1]).fit(Xtr, ytr)
    return svm_scores(m, Xte, n_classes)

# %% [markdown]
# ## 8. Main experiment loop
# Methods (all on identical folds):
#
# | Key | Description | Role |
# |---|---|---|
# | `HOG+SVM` | global HOG, RBF-SVM | classical baseline |
# | `SHOG+CHE+SVM` | proposed descriptors, default SVM | ablation |
# | `SHOG+CHE+PSO-SVM` | + PSO selection/tuning | ablation |
# | `ResNet50` | fine-tuned end-to-end | ablation / baseline |
# | `ResNet50feat+SVM` | deep features only | ablation |
# | `Fusion(noPSO)+SVM` | all hand-crafted + ResNet50, default SVM | ablation |
# | `Proposed` | SHOG+CHE (PSO-selected) ⊕ ResNet50, PSO-weighted fusion (β) → PSO-SVM | **proposed** |
# | `Proposed(noPreproc)` | proposed without AMF+BF | preprocessing ablation |
# | baselines | VGG16, DenseNet121, EfficientNet-B0, MobileNetV3, ViT-S, Swin-T | comparison |

# %%
def run_proposed_branch(ds, fold, tr, te, imgs, Hc, y, groups, n_classes, tag="Proposed", save_model=False):
    """ResNet50 fine-tuning + PSO feature selection + fusion SVM. Returns dict of timings."""
    seed = CFG["SEED"] + fold
    tr_in, va_in = inner_split(y, groups, tr, seed)
    t0 = time.time(); model, hist = train_cnn("resnet50", imgs, y, tr_in, va_in, n_classes, seed); t_train = time.time() - t0
    name_cnn = "ResNet50" if tag == "Proposed" else f"ResNet50{tag[8:]}"
    save_fold(ds, name_cnn, fold, y[te], predict(model, imgs, te), te, dict(train_sec=t_train))
    save_json(hist, os.path.join(CFG["OUT_DIR"], ds["name"], name_cnn, f"history_fold{fold}.json"))
    if save_model and fold == 0:
        torch.save(model.state_dict(), os.path.join(CFG["OUT_DIR"], ds["name"], "resnet50_fold0.pt"))
    Ftr = deep_features(model, imgs, tr); Fte = deep_features(model, imgs, te)
    if tag == "Proposed":
        save_fold(ds, "ResNet50feat+SVM", fold, y[te], fit_svm(Ftr, y[tr], Fte, n_classes), te)
    pca = PCA(min(CFG["FUSION_PCA"], Ftr.shape[1], len(tr) - 1), random_state=seed).fit(Ftr)
    Ptr, Pte = pca.transform(Ftr), pca.transform(Fte)
    # PSO on hand-crafted features (training part only)
    sc = StandardScaler().fit(Hc[tr]); Htr, Hte = sc.transform(Hc[tr]), sc.transform(Hc[te])
    t0 = time.time(); res = pso(Htr, y[tr], None if groups is None else groups[tr], select=True, seed=seed); t_pso = time.time() - t0
    mask = res["mask"]
    if tag == "Proposed":
        save_json(dict(history=res["history"], n_selected=int(mask.sum()), n_total=int(len(mask)),
                       n_shog_selected=int(mask[:N_SHOG].sum()), n_colour_selected=int(mask[N_SHOG:].sum()),
                       logC=res["logC"], logG=res["logG"], kernel=KERNELS[res["kernel"]], sec=t_pso),
                  os.path.join(CFG["OUT_DIR"], ds["name"], "pso", f"fold{fold}.json"))
        save_fold(ds, "SHOG+CHE+PSO-SVM", fold, y[te], fit_svm(Htr[:, mask], y[tr], Hte[:, mask], n_classes, res), te,
                  dict(n_selected=int(mask.sum())))
        save_fold(ds, "Fusion(noPSO)+SVM", fold, y[te], fit_svm(np.hstack([Ptr, Htr]), y[tr], np.hstack([Pte, Hte]), n_classes), te)
    # fusion: PCA(ResNet50) ⊕ PSO-selected hand-crafted -> PSO-tuned SVM (hyper-parameters only)
    Ztr, Zte = np.hstack([Ptr, Htr[:, mask]]), np.hstack([Pte, Hte[:, mask]])
    zs = StandardScaler().fit(Ztr); Ztr, Zte = zs.transform(Ztr), zs.transform(Zte)
    split = Ptr.shape[1]
    hp = pso(Ztr, y[tr], None if groups is None else groups[tr], select=False,
             n_particles=max(6, CFG["PSO_PARTICLES"] // 2), iters=max(3, CFG["PSO_ITERS"] // 2), seed=seed, fusion_split=split)
    clf = _make_svc(hp["logC"], hp["logG"], hp["kernel"], Ztr.shape[1]).fit(fuse(Ztr, split, hp["beta"]), y[tr])
    save_fold(ds, tag, fold, y[te], svm_scores(clf, fuse(Zte, split, hp["beta"]), n_classes), te,
              dict(n_selected=int(mask.sum()), fusion_dim=int(Ztr.shape[1]), kernel=KERNELS[hp["kernel"]], beta=hp["beta"]))
    if tag == "Proposed":
        save_json(dict(history=hp["history"], beta=hp["beta"], logC=hp["logC"], logG=hp["logG"], kernel=KERNELS[hp["kernel"]]),
                  os.path.join(CFG["OUT_DIR"], ds["name"], "pso", f"fusion_fold{fold}.json"))
    # inference time per image (preprocessing + features + CNN + SVM), single image, warm-up excluded
    if tag == "Proposed":
        raw_paths = ds["df"].path.values[te[:min(30, len(te))]]; times = []
        for i, p in enumerate(raw_paths):
            t0 = time.perf_counter()
            im = preprocess(read_rgb(p, CFG["IMG_SIZE"])); h = sc.transform(handcrafted(im)[None])[:, mask]
            f = deep_features(model, im[None], np.array([0]), bs=1); z = fuse(zs.transform(np.hstack([pca.transform(f), h])), split, hp["beta"])
            clf.decision_function(z)
            if DEVICE == "cuda": torch.cuda.synchronize()
            if i >= 5: times.append((time.perf_counter() - t0) * 1000)
        save_json(dict(ms_per_image_mean=float(np.mean(times)) if times else float("nan"),
                       ms_per_image_std=float(np.std(times)) if times else float("nan"), device=DEVICE),
                  os.path.join(CFG["OUT_DIR"], ds["name"], "timing_proposed.json"))
    del model; torch.cuda.empty_cache() if DEVICE == "cuda" else None

def cnn_timing(arch, n_classes, n=50):
    m = make_model(arch, n_classes).to(DEVICE).eval(); x = torch.rand(1, 3, CFG["IMG_SIZE"], CFG["IMG_SIZE"], device=DEVICE)
    ts = []
    with torch.no_grad():
        for i in range(n + 10):
            t0 = time.perf_counter(); m(_norm(x))
            if DEVICE == "cuda": torch.cuda.synchronize()
            if i >= 10: ts.append((time.perf_counter() - t0) * 1000)
    return float(np.mean(ts)), int(sum(p.numel() for p in m.parameters()))

def run_dataset(name):
    ds = get_dataset(name)
    if ds is None: return None
    df = ds["df"]; y = df.label.values.astype(int); n_classes = len(ds["classes"])
    groups = df.subject.values if ds["grouped"] else None
    folds = make_folds(ds); save_json([dict(fold=i, n_train=len(a), n_test=len(b)) for i, (a, b) in enumerate(folds)],
                                      os.path.join(CFG["OUT_DIR"], name, "folds.json"))
    raw, pre = build_cache(ds)
    Hc = feature_cache(ds, pre, "shog_che", handcrafted)
    Hg = feature_cache(ds, pre, "global_hog", global_hog)
    Hraw = feature_cache(ds, raw, "shog_che_raw", handcrafted) if CFG["RUN_PREPROC_ABLATION"] else None
    run_folds = CFG["FOLDS_TO_RUN"] if CFG["FOLDS_TO_RUN"] is not None else range(len(folds))
    for k in run_folds:
        tr, te = folds[k]; print(f"\n=== {name} | fold {k+1}/{len(folds)} | train {len(tr)} test {len(te)} ===")
        if not done(ds, "HOG+SVM", k):
            save_fold(ds, "HOG+SVM", k, y[te], fit_svm(Hg[tr], y[tr], Hg[te], n_classes), te)
        if not done(ds, "SHOG+CHE+SVM", k):
            save_fold(ds, "SHOG+CHE+SVM", k, y[te], fit_svm(Hc[tr], y[tr], Hc[te], n_classes), te)
        if not done(ds, "Proposed", k):
            run_proposed_branch(ds, k, tr, te, pre, Hc, y, groups, n_classes, "Proposed", save_model=True)
        if CFG["RUN_PREPROC_ABLATION"] and not done(ds, "Proposed(noPreproc)", k):
            run_proposed_branch(ds, k, tr, te, raw, Hraw, y, groups, n_classes, "Proposed(noPreproc)")
        for arch in CFG["BASELINES"]:
            meth = {"vgg16": "VGG16", "densenet121": "DenseNet121", "efficientnet_b0": "EfficientNet-B0",
                    "mobilenetv3": "MobileNetV3-L", "vit_small": "ViT-S/16", "swin_tiny": "Swin-T"}[arch]
            if done(ds, meth, k): continue
            seed = CFG["SEED"] + k; tr_in, va_in = inner_split(y, groups, tr, seed)
            t0 = time.time(); m, hist = train_cnn(arch, pre, y, tr_in, va_in, n_classes, seed)
            save_fold(ds, meth, k, y[te], predict(m, pre, te), te, dict(train_sec=time.time() - t0))
            save_json(hist, os.path.join(CFG["OUT_DIR"], name, meth, f"history_fold{k}.json"))
            del m; torch.cuda.empty_cache() if DEVICE == "cuda" else None
    # model size / speed table
    tpath = os.path.join(CFG["OUT_DIR"], name, "cnn_timing.json")
    if not os.path.exists(tpath):
        save_json({a: dict(zip(["ms_per_image", "params"], cnn_timing(a, n_classes))) for a in ["resnet50"] + CFG["BASELINES"]}, tpath)
    return ds, raw, pre

RUNS = {}
for name in CFG["DATASETS"]:
    r = run_dataset(name)
    if r: RUNS[name] = r
if not RUNS:
    raise RuntimeError("STOP: no dataset found under " + CFG["INPUT_ROOT"] +
                       ". In Kaggle: Add Input -> andrewmvd/leukemia-classification (C-NMC) and/or mehradaria/leukemia (Taleqani).")

# %% [markdown]
# ## 9. Results tables (mean ± SD over folds), McNemar tests, LaTeX export

# %%
from statsmodels.stats.contingency_tables import mcnemar

ORDER = ["HOG+SVM", "SHOG+CHE+SVM", "SHOG+CHE+PSO-SVM", "VGG16", "DenseNet121", "EfficientNet-B0", "MobileNetV3-L",
         "ViT-S/16", "Swin-T", "ResNet50", "ResNet50feat+SVM", "Fusion(noPSO)+SVM", "Proposed(noPreproc)", "Proposed"]
SHOW = ["accuracy", "balanced_accuracy", "precision", "sensitivity", "specificity", "f1", "auc", "mcc"]

def collect(name):
    base = os.path.join(CFG["OUT_DIR"], name); rows = []
    for meth in ORDER:
        for f in sorted(glob.glob(os.path.join(base, meth, "fold*.json"))):
            m = json.load(open(f)); m.update(method=meth, fold=int(os.path.basename(f)[4:-5])); rows.append(m)
    return pd.DataFrame(rows)

def pooled(name, meth):
    fs = sorted(glob.glob(os.path.join(CFG["OUT_DIR"], name, meth, "fold*.npz")))
    if not fs: return None
    z = [np.load(f) for f in fs]
    idx = np.concatenate([a["test_idx"] for a in z]); o = np.argsort(idx)
    return idx[o], np.concatenate([a["y_true"] for a in z])[o], np.concatenate([a["score"] for a in z])[o]

def summary_table(name):
    df = collect(name)
    if df.empty: return None
    g = df.groupby("method", sort=False)[SHOW]
    mean, sd = g.mean() * 100, g.std(ddof=1).fillna(0) * 100
    tab = mean.round(2).astype(str) + " ± " + sd.round(2).astype(str)
    tab = tab.reindex([m for m in ORDER if m in tab.index])
    # McNemar: proposed vs each method on pooled out-of-fold predictions
    P = pooled(name, "Proposed"); pv = {}
    if P is not None:
        for meth in tab.index:
            Q = pooled(name, meth)
            if meth == "Proposed" or Q is None or len(Q[0]) != len(P[0]) or not np.array_equal(Q[0], P[0]): continue
            a = P[2].argmax(1) == P[1]; b = Q[2].argmax(1) == Q[1]
            t = [[np.sum(a & b), np.sum(a & ~b)], [np.sum(~a & b), np.sum(~a & ~b)]]
            pv[meth] = mcnemar(t, exact=(t[0][1] + t[1][0]) < 25).pvalue
    tab["McNemar p (vs Proposed)"] = [f"{pv[m]:.2e}" if m in pv else "—" for m in tab.index]
    tab.to_csv(os.path.join(CFG["OUT_DIR"], f"table_{name}.csv"))
    with open(os.path.join(CFG["OUT_DIR"], f"table_{name}.tex"), "w") as f:
        f.write(tab.to_latex(escape=True, column_format="l" + "c" * tab.shape[1],
                             caption=f"{name}: {CFG['N_FOLDS']}-fold cross-validation results (mean $\\pm$ SD, \\%).",
                             label=f"tab:{name}"))
    return tab

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
for name in RUNS:
    t = summary_table(name); print(f"\n##### {name} #####"); print(t)

# %% [markdown]
# ## 10. Figures (300 dpi PNG, saved under `results/figures/`)

# %%
FIG = os.path.join(CFG["OUT_DIR"], "figures"); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 9, "figure.dpi": 110, "savefig.dpi": 300, "font.family": "DejaVu Sans"})

def fig_pipeline(name, raw, pre, ds):
    i = int(np.where(ds["df"].label.values == ds["df"].label.max())[0][0])
    im, p = raw[i], pre[i]; n = CFG["FEAT_SIZE"]
    small = cv2.resize(p, (n, n)); mask = scas(small); mag, _ = sred(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY))
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY) * mask
    _, hv = sk_hog(gray, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(1, 1), visualize=True)
    panels = [(im, "(a) Original"), (adaptive_median(im), "(b) Adaptive median"), (p, "(c) + Bilateral"),
              (mag, "(d) SRED edge map"), (mask, "(e) SCAS ROI mask"), (hv, "(f) Gradient orientations (SHOG input)")]
    fig, ax = plt.subplots(1, 6, figsize=(13, 2.5))
    for a, (x, t) in zip(ax, panels):
        a.imshow(x, cmap=None if x.ndim == 3 else "gray"); a.set_title(t, fontsize=8); a.axis("off")
    plt.tight_layout(); plt.savefig(os.path.join(FIG, f"{name}_pipeline_stages.png")); plt.close()

def fig_confusion_roc(name, ds):
    cls = ds["classes"]; P = pooled(name, "Proposed")
    if P is None: return
    _, yt, sc = P; cm = confusion_matrix(yt, sc.argmax(1))
    fig, ax = plt.subplots(figsize=(3.6, 3.2)); ax.imshow(cm, cmap="Blues")
    for (r, c), v in np.ndenumerate(cm):
        ax.text(c, r, f"{v}\n({v/cm[r].sum()*100:.1f}%)", ha="center", va="center", fontsize=8,
                color="white" if v > cm.max() / 2 else "black")
    ax.set_xticks(range(len(cls))); ax.set_xticklabels(cls, rotation=30); ax.set_yticks(range(len(cls))); ax.set_yticklabels(cls)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title("Proposed — pooled confusion matrix")
    plt.tight_layout(); plt.savefig(os.path.join(FIG, f"{name}_confusion_matrix.png")); plt.close()
    fig, ax = plt.subplots(figsize=(4, 3.6))
    for meth in ["HOG+SVM", "SHOG+CHE+PSO-SVM", "DenseNet121", "EfficientNet-B0", "Swin-T", "ResNet50", "Proposed"]:
        Q = pooled(name, meth)
        if Q is None: continue
        _, yq, sq = Q
        if len(cls) == 2: fpr, tpr, _ = roc_curve(yq, sq[:, 1]); auc = roc_auc_score(yq, sq[:, 1])
        else:   # micro-average
            Y = np.eye(len(cls))[yq]; fpr, tpr, _ = roc_curve(Y.ravel(), sq.ravel()); auc = roc_auc_score(Y, sq, average="micro")
        ax.plot(fpr, tpr, lw=2.2 if meth == "Proposed" else 1.1, label=f"{meth} (AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], "k:", lw=0.8); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.legend(fontsize=6.5, loc="lower right"); ax.set_title("ROC (pooled out-of-fold)")
    plt.tight_layout(); plt.savefig(os.path.join(FIG, f"{name}_roc.png")); plt.close()

def fig_bars(name):
    df = collect(name)
    if df.empty: return
    meths = [m for m in ORDER if m in df.method.unique()]
    g = df.groupby("method")[["accuracy", "f1"]]; mu, sd = g.mean().loc[meths] * 100, g.std(ddof=1).fillna(0).loc[meths] * 100
    fig, ax = plt.subplots(figsize=(8, 3.2)); x = np.arange(len(meths)); w = 0.38
    ax.bar(x - w / 2, mu.accuracy, w, yerr=sd.accuracy, capsize=2, label="Accuracy", color="#4C72B0")
    ax.bar(x + w / 2, mu.f1, w, yerr=sd.f1, capsize=2, label="F1", color="#DD8452")
    ax.set_xticks(x); ax.set_xticklabels(meths, rotation=40, ha="right", fontsize=7)
    ax.set_ylim(max(0, mu.values.min() - 10), 100); ax.set_ylabel("%"); ax.legend(fontsize=7)
    ax.grid(axis="y", alpha=0.3); plt.tight_layout(); plt.savefig(os.path.join(FIG, f"{name}_method_comparison.png")); plt.close()

def fig_pso(name):
    fs = sorted(glob.glob(os.path.join(CFG["OUT_DIR"], name, "pso", "fold[0-9]*.json")))
    if not fs: return
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.8))
    for f in fs:
        h = pd.DataFrame(json.load(open(f))["history"]); k = os.path.basename(f)[4:-5]
        ax[0].plot(h.iter, h.best_fitness, label=f"fold {int(k)+1}"); ax[1].plot(h.iter, h.n_selected)
    ax[0].set_xlabel("Iteration"); ax[0].set_ylabel("Best fitness"); ax[0].legend(fontsize=7)
    ax[1].set_xlabel("Iteration"); ax[1].set_ylabel("# selected features")
    plt.tight_layout(); plt.savefig(os.path.join(FIG, f"{name}_pso_convergence.png")); plt.close()

def fig_training(name):
    f = os.path.join(CFG["OUT_DIR"], name, "ResNet50", "history_fold0.json")
    if not os.path.exists(f): return
    h = pd.DataFrame(json.load(open(f)))
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.8))
    ax[0].plot(h.epoch, h.train_acc * 100, "o-", label="Train"); ax[0].plot(h.epoch, h.val_acc * 100, "s-", label="Validation")
    ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Accuracy (%)"); ax[0].legend()
    ax[1].plot(h.epoch, h.train_loss, "o-", label="Train"); ax[1].plot(h.epoch, h.val_loss, "s-", label="Validation")
    ax[1].set_xlabel("Epoch"); ax[1].set_ylabel("Loss"); ax[1].legend()
    plt.tight_layout(); plt.savefig(os.path.join(FIG, f"{name}_resnet50_training_curves.png")); plt.close()

def fig_gradcam(name, pre, ds, n=8):
    f = os.path.join(CFG["OUT_DIR"], name, "resnet50_fold0.pt"); P = pooled(name, "ResNet50")
    if not os.path.exists(f): return
    cfg_pre = CFG["PRETRAINED"]; CFG["PRETRAINED"] = False
    m = make_model("resnet50", len(ds["classes"])).to(DEVICE); CFG["PRETRAINED"] = cfg_pre
    m.load_state_dict(torch.load(f, map_location=DEVICE))
    folds = make_folds(ds); te = folds[0][1]; y = ds["df"].label.values
    pick = np.concatenate([te[y[te] == c][: max(1, n // len(ds["classes"]))] for c in range(len(ds["classes"]))])[:n]
    x = torch.from_numpy(pre[pick]).permute(0, 3, 1, 2).float() / 255.0
    cam, pred = grad_cam(m, x)
    fig, ax = plt.subplots(2, len(pick), figsize=(1.7 * len(pick), 3.6))
    for j in range(len(pick)):
        ax[0, j].imshow(pre[pick[j]]); ax[0, j].axis("off")
        ax[0, j].set_title(f"T:{ds['classes'][y[pick[j]]][:6]}\nP:{ds['classes'][pred[j]][:6]}", fontsize=7)
        ax[1, j].imshow(pre[pick[j]]); ax[1, j].imshow(cam[j], cmap="jet", alpha=0.45); ax[1, j].axis("off")
    plt.tight_layout(); plt.savefig(os.path.join(FIG, f"{name}_gradcam.png")); plt.close()

def preproc_quality(name, raw):
    """Denoising quality on synthetically corrupted images (salt & pepper 5 % + Gaussian σ=10)."""
    rng = np.random.default_rng(0); idx = rng.choice(len(raw), min(CFG["PREPROC_QUALITY_SAMPLES"], len(raw)), replace=False)
    filt = {"Gaussian": lambda x: cv2.GaussianBlur(x, (5, 5), 1.0), "Mean": lambda x: cv2.blur(x, (5, 5)),
            "Median": lambda x: cv2.medianBlur(x, 5), "Bilateral": lambda x: cv2.bilateralFilter(x, 9, 50, 50),
            "Adaptive median": adaptive_median, "AMF + Bilateral (proposed)": preprocess}
    rows = []
    for i in idx:
        clean = raw[i]; noisy = np.clip(clean.astype(np.float32) + rng.normal(0, 10, clean.shape), 0, 255)
        sp = rng.random(clean.shape[:2]); noisy[sp < 0.025] = 0; noisy[sp > 0.975] = 255; noisy = noisy.astype(np.uint8)
        for k, fn in filt.items():
            d = fn(noisy).astype(np.float32); c = clean.astype(np.float32)
            rows.append(dict(filter=k, MSE=np.mean((d - c) ** 2), MAE=np.mean(np.abs(d - c)),
                             PSNR_dB=peak_signal_noise_ratio(clean, d.astype(np.uint8), data_range=255),
                             SSIM=structural_similarity(clean, d.astype(np.uint8), channel_axis=2, data_range=255)))
    t = pd.DataFrame(rows).groupby("filter", sort=False).agg(["mean", "std"]).round(4)
    t.to_csv(os.path.join(CFG["OUT_DIR"], f"table_{name}_preprocessing_quality.csv")); print(t)

for name, (ds, raw, pre) in RUNS.items():
    for fn, args in [(fig_pipeline, (name, raw, pre, ds)), (fig_confusion_roc, (name, ds)), (fig_bars, (name,)),
                     (fig_pso, (name,)), (fig_training, (name,)), (fig_gradcam, (name, pre, ds)), (preproc_quality, (name, raw))]:
        try: fn(*args)
        except Exception as e: print(f"[warn] {fn.__name__} failed for {name}: {e}")

# dataset summary for the paper
rows = []
for name, (ds, _, _) in RUNS.items():
    d = ds["df"]; rows.append(dict(dataset=name, images=len(d), subjects_or_groups=d.subject.nunique() if ds["grouped"] else "n/a",
                                   **{c: int((d.label == i).sum()) for i, c in enumerate(ds["classes"])}))
pd.DataFrame(rows).to_csv(os.path.join(CFG["OUT_DIR"], "table_datasets.csv"), index=False)
save_json(dict(CFG=CFG, device=DEVICE, gpu=torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu",
               torch=torch.__version__, timm=timm.__version__), os.path.join(CFG["OUT_DIR"], "run_info.json"))
import shutil
shutil.rmtree(os.path.join(CFG["OUT_DIR"], "_cache"), ignore_errors=True)
zip_path = shutil.make_archive(os.path.join(os.path.dirname(CFG["OUT_DIR"]), "results_upload"), "zip",
                               os.path.dirname(CFG["OUT_DIR"]), os.path.basename(CFG["OUT_DIR"]))
print("\nAll outputs in", CFG["OUT_DIR"]); print(sorted(os.listdir(CFG["OUT_DIR"])))
print(f"UPLOAD THIS FILE: {zip_path}  ({os.path.getsize(zip_path)/1e6:.1f} MB)")
