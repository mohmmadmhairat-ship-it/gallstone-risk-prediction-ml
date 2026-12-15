# Gallstone Disease Risk Prediction & Explainable ML Pipeline

An end-to-end supervised machine learning and explainable AI (XAI) pipeline for the early, non-invasive screening of gallstone disease risk using structured patient physiological, bioimpedance, and biochemical blood panel metrics.

---

## 📋 Overview & Clinical Motivation

Gallstone disease is frequently diagnosed only after acute symptoms or complications require surgical intervention. This project frames gallstone screening as a binary classification task (`Gallstone Status`: `1` = Present, `0` = Absent) on the **UCI Gallstone Dataset** (`319` patient records, `38` clinical and biochemical features), aiming to:

1. **Benchmark & Tune Multiple Classifiers:** Compare linear, kernel-based, single-tree, and gradient-boosted ensemble models using stratified train/test splitting and cross-validated `GridSearchCV`.
2. **Analyze Generalization & Clinical Trade-Offs:** Evaluate models across Accuracy, Precision, Recall, and F1-Score while diagnosing bias-variance behavior on small clinical cohorts.
3. **Deliver Clinical Explainability:** Combine global tree-based feature importance with **SHAP (SHapley Additive exPlanations)** to surface individual biomarker risk drivers for transparent Clinical Decision Support (CDSS).

---

## 📊 Dataset Summary

- **Source:** [UCI Machine Learning Repository — Gallstone Dataset (ID: 1150)](https://archive.ics.uci.edu/dataset/1150/gallstone-1)
- **Dimensions:** `319` samples × `39` columns (`38` independent features + `1` binary target)
- **Class Balance:** Balanced distribution — `161` negative cases (`50.47%`) vs. `158` positive cases (`49.53%`)
- **Data Integrity:** `0` missing values and `0` duplicate records verified during initial auditing
- **Feature Domains:**
  - **Demographics & Comorbidities:** Age, Gender, Comorbidity, Coronary Artery Disease (CAD), Hypothyroidism, Hyperlipidemia, Diabetes Mellitus (DM)
  - **Anthropometrics & Bioimpedance:** Height, Weight, BMI, Total/Extracellular/Intracellular Body Water (TBW, ECW, ICW), Visceral Fat Area (VFA), Obesity (%), Lean Mass (%), Bone Mass (BM)
  - **Biochemical Blood Panel:** C-Reactive Protein (CRP), Vitamin D, Total Cholesterol (TC), LDL, HDL, Triglycerides, AST, ALT, ALP, Creatinine, GFR, Hemoglobin (HGB)

---

## ⚙️ Methodology & Pipeline

1. **Exploratory Data Analysis & Correlation Auditing:** Computed full-feature correlation matrices to inspect linear relationships with `Gallstone Status` and identify multicollinearity (e.g., Weight vs. BMI, body water compartments).
2. **Stratified Train-Test Split:** Partitioned data into **80% Training (`255` patients)** and **20% Holdout Test (`64` patients)** using stratified sampling to preserve exact class proportions.
3. **Feature Scaling:** Applied `StandardScaler` (`mean = 0`, `std = 1`) fit strictly on the training set to prevent data leakage and normalize wide magnitude differences across biomarkers (e.g., Vitamin D vs. Total Cholesterol).
4. **Hyperparameter Tuning:** Conducted `GridSearchCV` with cross-validation across five classification algorithms.

---

## 🏆 Model Benchmarking & Test Results

### Hyperparameter Tuning & Validation Performance

| Algorithm | Optimal Hyperparameters | Train Accuracy | CV Validation Accuracy |
| :--- | :--- | :---: | :---: |
| **Logistic Regression** | `{'C': 10, 'penalty': 'l2'}` | 87.45% | 76.86% |
| **Decision Tree** | `{'criterion': 'entropy', 'max_depth': 3, 'min_samples_split': 10}` | 79.90% | 71.76% |
| **SVM (RBF Kernel)** | `{'C': 10, 'gamma': 'scale', 'kernel': 'rbf'}` | 98.63% | 75.69% |
| **Gradient Boosting** | `{'learning_rate': 0.3, 'max_depth': 3, 'n_estimators': 70}` | 100.00% | **79.22%** |
| **XGBoost** | `{'learning_rate': 0.3, 'max_depth': 10, 'n_estimators': 70}` | 100.00% | 78.04% |

### Holdout Test Set Performance (`n = 64`)

| Algorithm | Train Accuracy | Test Accuracy | Test Precision | Test Recall | Test F1-Score | Train–Test Gap |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** | 100.00% | **84.38%** | **89.29%** | 78.12% | **83.33%** | 15.62% |
| **Logistic Regression** | 87.84% | 79.69% | 78.79% | **81.25%** | 80.00% | **8.16%** |
| **Gradient Boosting** | 100.00% | 79.69% | 78.79% | **81.25%** | 80.00% | 20.31% |
| **SVM (RBF Kernel)** | 98.04% | 79.69% | 80.65% | 78.12% | 79.37% | 18.35% |
| **Decision Tree** | 79.61% | 64.06% | 66.67% | 56.25% | 61.02% | 15.55% |

### Key Analytical Takeaways
- **Top Predictive Performance (`XGBoost`):** Achieved the highest overall test accuracy (**84.38%**), precision (**89.29%**), and F1-score (**0.8333**), making it well-suited for high-confidence risk flagging prior to costly imaging (e.g., abdominal ultrasound).
- **Best Bias–Variance Stability (`Logistic Regression`):** Exhibited the smallest train–test generalization gap (**8.16%**) and highest recall (**81.25%**, tied with Gradient Boosting), offering strong stability on a `319`-sample cohort.
- **Overfitting Diagnosis:** Tree ensembles (`XGBoost`, `Gradient Boosting`) and `SVM` reached `98%–100%` training accuracy, reflecting variance sensitivity due to sample size constraints.

---

## 🔍 Explainable AI (XAI) Insights

To eliminate black-box predictions for clinical users, both **XGBoost Global Feature Importance** and **SHAP Summary Analysis** were applied:

- **Primary Risk Driver — C-Reactive Protein (CRP):** Ranked `#1` in both feature importance and SHAP impact; elevated CRP values strongly push predictions toward gallstone risk, aligning with clinical inflammation pathways.
- **Primary Protective Factor — Vitamin D:** Ranked `#2` overall; higher serum Vitamin D levels consistently yield negative SHAP values (lower predicted gallstone probability), while deficiency increases risk.
- **Secondary Physiological Signals:** Comorbidity status, AST liver enzyme levels, Visceral Fat Area (VFA), and extracellular/intracellular body water ratios (`ECW`, `ICW`, `ECF/TBW`) provide complementary diagnostic signal.

---

## ⚠️ Limitations & Future Roadmap

- **Sample Size & External Validation:** Trained on `319` single-center records; multi-center external validation is required before clinical deployment.
- **Expanded Feature Modalities:** Incorporating genetic predisposition, dietary profiles, and longitudinal patient histories could further improve recall.
- **Model Ensembling:** Combining `Logistic Regression` (low variance, high recall) and regularized `XGBoost` (high precision) via a **Stacking Ensemble** offers a promising path to balance sensitivity and specificity.

---

## 🚀 Getting Started

### Prerequisites
```bash
pip install pandas numpy scikit-learn xgboost shap matplotlib seaborn
```

### Running the Notebook
1. Clone this repository:
   ```bash
   git clone [https://github.com/mohmmadmhairat-ship-it/gallstone-risk-prediction-ml.git](https://github.com/mohmmadmhairat-ship-it/gallstone-risk-prediction-ml.git)
   cd gallstone-risk-prediction-ml
   ```
2. Open `Mohammad_AL-Mhairat_ML.ipynb` in Jupyter Lab, VS Code, or Google Colab and ensure `dataset-uci.csv` is in the working directory[cite: 3, 5].
