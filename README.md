# Slicing-HOG descriptors and PSO-weighted feature fusion for leukemia detection

This repository holds the code and results for the paper:

> A. Arthi, V. Vennila, and L. Nagarajan, "Slicing-HOG Descriptors and PSO-Weighted Feature Fusion for Leukemia Detection in Blood Smear Images," submitted to *Biomedical Signal Processing and Control*.

The method is shown in `figures/Fig1_pipeline.png`. It has five stages:
1. Adaptive median and bilateral filtering.
2. SRED + SCAS segmentation of the region of interest.
3. Slicing-HOG (SHOG) and colour features (1,091 dimensions).
4. Binary PSO feature selection and SVM tuning.
5. A PSO-weighted fusion (weight β) with fine-tuned ResNet50 features, classified by a PSO-tuned SVM.

## Contents

| Path | What it is |
|---|---|
| `notebooks/SHOG_PSO_ResNet50_Leukemia.ipynb` | The full experiment as one Kaggle notebook: data loading, folds, all methods, baselines, ablation, tables and figures |
| `src/pipeline.py` | The same code as a plain Python script |
| `src/make_figures.py` | Rebuilds the paper figures from the saved results |
| `results/<dataset>/<method>/fold*.json` | Metrics per fold |
| `results/<dataset>/<method>/fold*.npz` | Out-of-fold predictions per fold (`y_true`, `score`, `test_idx`) |
| `results/<dataset>/pso/` | PSO search histories, selected features and fusion weights |
| `results/table_*.csv`, `table_*.tex` | Summary tables (mean ± SD over 5 folds, McNemar p-values) |
| `figures/` | Figures 1–6 of the paper (300 dpi) |

## Data

Neither dataset is redistributed here. Download them from the original sources:

- **C-NMC 2019**: The Cancer Imaging Archive, doi:10.7937/tcia.2019.dc64i46r. A Kaggle mirror is `andrewmvd/leukemia-classification`. We used the training and preliminary-test portions: 12,528 images from 101 subjects.
- **Taleqani ALL dataset**: Kaggle, doi:10.34740/KAGGLE/DSV/2175623 (`mehradaria/leukemia`), "Original" folder, 3,256 images.

## Reproducing the results

1. On Kaggle, import the notebook. Add both datasets as inputs, and turn on a GPU (we used a Tesla T4) and Internet (needed for the pretrained weights).
2. Set `CFG` in the first code cell:
   - `DATASETS=["cnmc"]` or `["taleqani"]`
   - `N_FOLDS=5`
   - `EPOCHS=12`
   - `PSO_PARTICLES=20`
   - `PSO_ITERS=30`
3. Run all cells. A Kaggle session is limited to 12 hours, so run C-NMC in two sessions:
   - Session 1: `FOLDS_TO_RUN=[0, 1]`.
   - Session 2: `FOLDS_TO_RUN=[2, 3, 4]`, with `RESUME_DIR` set to the first session's output folder.
4. The last cell writes `results_upload.zip` with all tables, figures and per-fold files.

**Folds:** folds are fixed by `SEED=42`.
- C-NMC uses `StratifiedGroupKFold` on subject IDs, which are parsed from the file names, so no subject appears in both the training and test sets of a fold.
- Taleqani has no subject IDs and uses `StratifiedKFold`.
- PSO, PCA, feature scaling and early stopping use only the training part of each fold.

**Versions used:** Python 3.13, PyTorch 2.11, timm 1.0.30, scikit-learn, scikit-image, OpenCV.

## Licence

The code is released under the MIT License (see `LICENSE`). The datasets keep their own licences; cite them as listed in the paper.
