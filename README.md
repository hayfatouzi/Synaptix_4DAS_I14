# Synaptix_4DAS_I14
Data Science Project – Synaptix Team | 4DAS_I14 | Ensemble Machine Learning for Disease Prediction
# Chronic Disease Prediction Using Ensemble Learning

**Reproduction, improvement and generalisation of Mahajan et al. (2024) with the TDSP method**
ESPRIT · Advanced Machine Learning · Project 2

> Mahajan, P., Uddin, S., Hajati, F., Moni, M. A., & Gide, E. (2024). *A comparative evaluation of machine learning ensemble approaches for disease prediction using multiple datasets.* Health and Technology, 14, 597–613.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<owner>/<repo>/blob/main/finale.ipynb)

---

## 1. What the project does

The notebook follows the **Team Data Science Process (TDSP)**:

| Phase | Content |
|---|---|
| **I. Business Understanding** | Context, business objectives (BO1–BO3), data science objectives (DSO1–DSO3), success criteria |
| **II. Data Acquisition & Understanding** | Part 1 (DSO1 & DSO2, datasets D1–D16): the article's protocol. Part 2 (DSO3, D1–D18): the same pipeline with every protection (impossible values, leakage fields, duplicate-aware split, train-only imputation) |
| **III. Modeling** | **DSO1**: the 15 ensembles of the article (6 bagging, 6 boosting, 3 stacking) tuned by GridSearchCV (5-fold, accuracy), the 6 measures (Accuracy, Precision, Recall, F1, AUC, AUPRC) and Tables 3–16 of the article reproduced and compared. **DSO2**: segmentation of D5 (K-means K = 2 and hierarchical clustering) that builds a new `anomaly_label` column, with its evaluation |

There is no separate Data Preparation phase: the train/test split and the linear-regression imputation are done in phase II (step 1.12 / 2.12).

## 2. Datasets

| Key | Dataset | Source | How the notebook gets it |
|---|---|---|---|
| D1–D16 | The 16 datasets of the article (heart, liver, diabetes, kidney, skin) | Kaggle and UCI | **Downloaded automatically** at step 1.1 (no account needed) |
| **D17** | Parkinson's Disease Classification (speech features), 756 recordings of 252 participants | [UCI #470](https://archive.ics.uci.edu/dataset/470/parkinson+s+disease+classification) | **Stored in this repository**: `tdsp_understanding/raw/D17/pd_speech_features.csv` |
| **D18** | Breast Cancer Wisconsin (Diagnostic), 569 patients | [UCI #17](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) | **Stored in this repository**: `tdsp_understanding/raw/D18/wdbc.data` |

D17 and D18 are the two datasets we added for DSO3 (generalisation). They are kept in the repository so that the notebook runs without any manual upload. Both are published by UCI under the CC BY 4.0 licence; the original citations are:

- Sakar, C. O. et al. (2019). A comparative analysis of speech signal processing algorithms for Parkinson's disease classification and the use of the tunable Q-factor wavelet transform. *Applied Soft Computing*, 74, 255–263.
- Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1995). Breast Cancer Wisconsin (Diagnostic). UCI Machine Learning Repository.

## 3. How to run it

### Option A · Google Colab (recommended)

1. Click **Open in Colab** above (or *File → Open notebook → GitHub* and paste the repository URL).
2. In the cell **"0 · Get the project files"**, check that `REPO_URL` is the URL of this repository, then run it. It copies D17 and D18 to `/content/tdsp_understanding/raw/`.
3. *Runtime → Run all.* D1–D16 are downloaded from Kaggle and UCI on the first run, then reused from the local copy.

### Option B · Local Jupyter

```bash
git clone https://github.com/<owner>/<repo>.git
cd <repo>
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook finale.ipynb
```

Start Jupyter **from the root of the repository**: the notebook reads and writes `tdsp_understanding/` relative to it.

### Running time

| Part | Approximate time (Colab, CPU) |
|---|---|
| Phase II (parts 1 and 2) | a few minutes |
| Modeling DSO1, full grids (15 variants × 16 datasets) | 2–4 hours |
| Modeling DSO1, stacking search | 30–60 minutes |
| DSO2 (segmentation of D5) | about 1 minute |

For a quick check, set `FAST = True` in cell **III.1.0 · Setup** (4 grid points per variant instead of the full grid). Every trained model is cached in `tdsp_understanding/modeling/DSO1/cache_article/`, so after a disconnection the same cells can be rerun and the finished fits are reloaded.

## 4. Repository layout

```
├── finale.ipynb                      # the whole project (phases I–III), with the outputs of our run
├── requirements.txt
├── README.md
└── tdsp_understanding/
    └── raw/
        ├── D17/pd_speech_features.csv  # added dataset (DSO3)
        └── D18/wdbc.data               # added dataset (DSO3) + wdbc.names (column description)
```

Everything else under `tdsp_understanding/` (downloaded D1–D16, prepared train/test sets, reports, figures, model cache) is created by the notebook and is not versioned (see `.gitignore`).

## 5. Main results (DSO1, article protocol)

- **12 of 16 datasets** are reproduced within ±5 accuracy points.
- **Classical stacking is the best model on accuracy (10 wins, 9 in the article)**, and it is also first on the six measures together (Table 16, tied with Extra Tree).
- The remaining gaps (D4, D6, D10, D15) and their causes (small test sets, unpublished split, grids and stacking bases, values of the article that no protocol reproduces) are explained in section **III.1.10** of the notebook.

## 6. Team

Hayfa Touzi · Emna Bani · Mohamed Rami Zairi · Isra Ben Brahim · Sourour Sethom · Aziz Trabelsi
