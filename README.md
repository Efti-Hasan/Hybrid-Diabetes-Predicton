# Explainable Diabetes Prediction Using a Stacked Ensemble

CSE 466 (Section 9) project implementing our proposed methodology on the PIMA Indians Diabetes dataset.

**Team:**
- Efti Hasan (ID: 233031412)
- Muhammad Abdullah Al Jamee (ID: 233028912)

**Reference Paper:**  
Awan SF, Irfan K, Butt UM, Letchmunan S, Hassan FH. *Explainable diabetes prediction using a stacked ensemble framework.* PLoS One. 2026;21(9):e0352313.

**Live Web App:** https://hybrid-diabetes-predicton.vercel.app/

---

## Overview

This project predicts whether a patient is diabetic or non-diabetic from routine clinical measurements (`Glucose`, `BMI`, `Age`, `Pregnancies`) on the **PIMA Indians Diabetes dataset** (768 patients) and explains each prediction using **SHAP** and **LIME**. It uses a two-level stacked ensemble (**Random Forest + Gradient Boosting + SVC → CatBoost**) evaluated with **10-fold stratified cross-validation** and **out-of-fold (OOF) stacking** so no training information leaks into test folds, paired with a single-page Flask web app for live predictions.

<div align="center">
  <img src="outputs/architecture-flow.svg" alt="Architecture flow from PIMA clinical data to explainable prediction" width="100%"/>
</div>

---

## Architecture Flowchart

```mermaid
flowchart LR
    subgraph Data["1. Data & Preprocessing"]
        direction TB
        A["PIMA Dataset<br/>(768 rows, 8 features)"] --> B["Zero-to-Median Imputation<br/>+ StandardScaler"]
        B --> C["ANOVA Top-4 Features<br/>Glucose, BMI, Age, Pregnancies"]
    end

    C --> D{"Stratified Split<br/>90/10 & 10-Fold CV"}

    subgraph Train["2. In-Fold Training & OOF Stacking"]
        direction TB
        E["Training Fold Only<br/>+ SMOTE"] --> H1["Random Forest<br/>(150, depth=8)"]
        E --> H2["Gradient Boosting<br/>(150, lr=0.01)"]
        E --> H3["SVC<br/>(C=1.2, prob=True)"]
        H1 --> I["5-Fold OOF<br/>Predictions"]
        H2 --> I
        H3 --> I
        I --> J["CatBoost Meta-Learner<br/>(lr=0.0001, depth=5, iter=200)"]
    end

    D -->|"Train"| E
    D -->|"Unseen Test"| L["Evaluation<br/>Acc, Prec, Rec, F1, AUC, CM"]

    subgraph Out["3. Outputs & XAI"]
        direction TB
        K["Stacked Ensemble"] --> L
        K --> M["SHAP (Global/Local)<br/>+ LIME (Local)"]
        K --> N["Flask Web App<br/>(Risk + SHAP Chart)"]
    end

    J --> K
```

---

## Reference Paper vs. Our Proposed Implementation

We followed the core feature pipeline and model family from the reference paper, while addressing two key limitations that the authors themselves highlighted:

| Aspect | Reference Paper (PLoS One, 2026) | Our Proposed Implementation |
| :--- | :--- | :--- |
| **Dataset & Features** | PIMA (768 rows); top 4 ANOVA features (`Glucose`, `BMI`, `Age`, `Pregnancies`) | Same PIMA dataset and top 4 ANOVA features |
| **Preprocessing & Balancing** | Zero-to-median imputation, `StandardScaler`, `SMOTE` on training set | Zero-to-NaN median imputation, `StandardScaler`, and `SMOTE` fit **strictly inside each training fold** |
| **Base Learners** | Random Forest (`150, depth=8`), Gradient Boosting (`150, lr=0.01`), SVC (`C=1.2, prob=True`) | Same 3 base learners with identical hyperparameters |
| **Meta-Learner & Stacking** | CatBoost (`lr=0.0001, depth=5, iter=200`) trained on **in-sample** base predictions | CatBoost (`lr=0.0001, depth=5, iter=200`) trained on **5-fold out-of-fold (OOF)** predictions |
| **Validation Strategy** | Single 90/10 split (plus 5 random-seed runs ranging 74.03%–88.31%) | Both **90/10 split** (for comparison) and **10-fold stratified cross-validation** |
| **Reported Performance** | 90/10 single split: **86% Acc**, 93% Prec, 84% Rec, 88% F1, 0.901 AUC (5-seed mean: **79.48% ± 5.16%**) | 90/10 split: **83.12% Acc**, 0.876 AUC; 10-Fold CV: **76.54% ± 5.98% Acc**, **0.836 ± 0.054 AUC** |
| **Web Interface** | Not included | Single-page Flask web app with live risk prediction, probability, and per-patient SHAP chart |

> **Why is our 10-fold CV accuracy (76.54%) lower than the paper's single 90/10 split (86%)?**  
> Training the meta-learner on out-of-fold predictions and fitting scaling/SMOTE strictly inside each fold eliminates optimistic data leakage, and averaging across all 10 folds removes single-split luck. This gives a realistic estimate of how the model generalizes to unseen patients.

---

## Repository Structure

```text
.
├── .github/workflows/ci.yml    # GitHub Actions CI workflow
├── app.py                      # Flask web app
├── train.py                    # Runs 90/10 split, 10-fold CV, ablation, XAI, saves model bundle
├── vercel.json                 # Vercel Python serverless deployment config
├── diabetes.csv                # PIMA Indians Diabetes dataset
├── requirements.txt            # Inference dependencies (used by Vercel)
├── requirements-train.txt      # Full training, CV, SHAP, and LIME dependencies
├── artifacts/
│   ├── diabetes_bundle.joblib  # Full scikit-learn + CatBoost model bundle
│   └── model_weights.json      # Exported weights for lightweight NumPy inference
├── docs/                       # Reference paper & proposed methodology PDFs
├── notebooks/
│   └── diabetes_xai_colab.ipynb
├── outputs/                    # ROC curves, confusion matrix, SHAP summary, LIME, ablation CSV
├── src/
│   ├── data.py
│   ├── models.py
│   ├── evaluate.py
│   └── explain.py
├── templates/
│   └── index.html              # Single-page predictor landing page
└── tests/
    └── test_pipeline.py        # Unit and endpoint tests
```

---

## Running Locally

```bash
git clone https://github.com/Efti-Hasan/Hybrid-Diabetes-Predicton.git
cd Hybrid-Diabetes-Predicton

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-train.txt

# Optional: re-run training, 10-fold CV, ablation, and regenerate plots
python train.py

# Start the web app
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

---

## Testing

```bash
python -m unittest discover -s tests -v
```

---

## Google Colab & Vercel

- **Google Colab:** Open [`notebooks/diabetes_xai_colab.ipynb`](https://colab.research.google.com/github/Efti-Hasan/Hybrid-Diabetes-Predicton/blob/main/notebooks/diabetes_xai_colab.ipynb) directly in Google Colab and run all cells from top to bottom.
- **Vercel:** Live at https://hybrid-diabetes-predicton.vercel.app/ (`vercel.json` routes requests to `app.py` using `requirements.txt` and `artifacts/model_weights.json`).
