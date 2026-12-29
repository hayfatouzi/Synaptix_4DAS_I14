# Chronic disease prediction with ensemble learning

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hayfatouzi/Synaptix_4DAS_I14/blob/main/finale.ipynb)

ESPRIT · Advanced Machine Learning · Project 2 (Ensemble Learning) · Team Synaptix, class 4DAS I14

This project reproduces, improves and extends the study of Mahajan et al. (2024), *A comparative evaluation of machine learning ensemble approaches for disease prediction using multiple datasets*, Health and Technology, 14, 597–613. DOI: [10.1007/s12553-024-00835-w](https://doi.org/10.1007/s12553-024-00835-w)

| Objective | Question |
|---|---|
| DSO1 Reproduction | Do the 15 ensembles of the article give the same results on its 16 datasets? |
| DSO2 Anomaly detection | Can clustering find a risk profile in liver tests? |
| DSO3 Improvement and generalisation | Can we do better on protected data, and on two new diseases? |

## Files

| Path | Content |
|---|---|
| `finale.ipynb` | Complete source code with its results: data, models, evaluation, deployment |
| `requirements.txt` | Python libraries for the notebook |
| `reports/Synaptix_Final_Report.pdf` (References) | Links to the 18 datasets, bibliography, technical documentation |
| `reports/Synaptix_Final_Report.pdf` | Final project report, including the explanation of the 18 models |
| `presentation/Synaptix_Presentation.pptx` | Final presentation |
| `deployment/` | Application: API, web page, tests, Docker |
| `pd_speech_features.csv`, `wdbc.data`, `wdbc.names` | The two datasets we added (D17, D18) |
| `tdsp_models_cache.zip` | Trained models, to avoid several hours of training. GitHub repository only |

## 1. Run the notebook

### Option A: Google Colab (recommended)

1. Click **Open in Colab** at the top of this page.
2. To avoid the long training, download `tdsp_models_cache.zip` from this repository and put it at the root of your Google Drive (*My Drive*). This step is optional.
3. Choose *Runtime > Run all* and accept the access to Google Drive.

The notebook downloads D1 to D16 from Kaggle and UCI, and D17 and D18 from this repository.

### Option B: on your computer (Linux, macOS or WSL, Python 3.11 or later)

```bash
git clone https://github.com/hayfatouzi/Synaptix_4DAS_I14.git
cd Synaptix_4DAS_I14
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# the two datasets we added
mkdir -p tdsp_understanding/raw/D17 tdsp_understanding/raw/D18
cp pd_speech_features.csv tdsp_understanding/raw/D17/
cp wdbc.data wdbc.names tdsp_understanding/raw/D18/

# trained models (optional, avoids several hours of training)
unzip -q tdsp_models_cache.zip
cp -r tdsp_cache/modeling tdsp_understanding/

jupyter notebook finale.ipynb
```

The cell that starts with `REPO_URL` is written for Colab. The commands above replace it, so it can be skipped.

### Running time

With the trained models, the whole notebook runs in a few minutes. Without them, it takes several hours on a CPU. For a quick check, set `FAST = True` in the set-up cell of section III.1.0.

## 2. Run the application (Linux, macOS or WSL)

```bash
cd deployment
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
make train        # rebuilds the 18 models
make api          # API: http://localhost:8000/docs
```

In a second terminal, in the same folder with the environment activated:

```bash
make ui           # web page: http://localhost:8501
```

Automatic tests (122):

```bash
python -m pytest
```

API, web page and MLflow with Docker:

```bash
docker compose up --build
```

`deployment/GUIDE_TEST.md` gives the detailed steps, in French.

## 3. Method

- **Algorithms:** 6 bagging variants (including Random Forest), 6 boosting variants (including AdaBoost, XGBoost, LightGBM and CatBoost), 3 stacking variants, and a neural network for comparison.
- **Tuning:** 5-fold cross-validation on the training set only. The test set (about 20 %) is used once.
- **Measures:** accuracy, precision, recall, F1, balanced accuracy, AUC, AUPRC and confusion matrices. The approaches are compared with the Friedman test.
- **Reproducibility:** fixed seed (42), stored test rows, saved models.

## 4. Main results

With the protocol of the article, 12 of its 16 datasets are reproduced within 5 accuracy points, and Classical Stacking is again the model that wins most often.

| Mean over 16 datasets, article protocol | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Classical Bagging | 86.7 % | 82.8 % | 80.2 % | 81.0 % |
| Random Forest | 87.5 % | 83.4 % | 80.8 % | 81.7 % |
| Classical Boosting | 86.8 % | 83.4 % | 80.0 % | 81.2 % |
| AdaBoost | 85.0 % | 79.2 % | 76.6 % | 77.1 % |
| XGBoost | 87.2 % | 83.8 % | 79.7 % | 81.1 % |
| **Classical Stacking** | **89.5 %** | **88.1 %** | **82.3 %** | **84.4 %** |

Once duplicated patients and fields that reveal the answer are controlled, accuracy falls by 6.0 points on average. On these protected data, our improved models find 84.1 % of the sick patients on average, against 80.6 % for the baseline. The table uses the class coding of the article, where the positive class is the healthy one in D2, D3, D6 and D12 (see sections 3.1 and 7.3 of the report):

| Mean over 18 datasets, protected data | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Baseline (Classical Stacking) | 86.0 % | 79.8 % | 77.3 % | 78.0 % |
| Improved models | 82.9 % | 78.6 % | 87.1 % | 81.2 % |
| Neural network | 82.6 % | 79.4 % | 84.7 % | 80.6 % |

The difference in balanced accuracy between the three approaches is not statistically significant (Friedman, p = 0.65).

**Class coding of D2 and D3:** these two public files code heart disease as 0, although they present it as 1. We checked this against D1, which contains the same patients (step 1.11 of the notebook), and corrected the class names in the notebook and in the application.

This is a student project. The tools are not validated for clinical use.

## Team

Mohamed Rami Zairi · Hayfa Touzi · Emna Bani · Sourour Sethom · Isra Ben Brahim · Aziz Trabelsi. Supervised by Wiem Trabelsi.
