# UCI Adult Income Classification 🚀 (Accuracy: 87.54%)

This repository features a highly optimized Machine Learning pipeline that predicts whether an individual's annual income exceeds **$50,000/year** based on 1994 US Census demographic data. 

By employing rigorous preprocessing, class imbalance handling, and ensemble model tuning, this implementation achieves a state-of-the-art **87.54% test accuracy**.

## 📊 Dataset Overview
The **Adult Income Dataset** (sourced from the UCI Machine Learning Repository) contains over 45,000 instances with a mix of continuous and categorical features:
* **Numerical Features**: Age, education-num, capital-gain, capital-loss, hours-per-week.
* **Categorical Features**: Workclass, education, marital-status, occupation, relationship, race, sex, native-country.
* **Target Variable**: `income` (<=50K mapped to `0`, >50K mapped to `1`).

## 🛠️ Key Pipeline Stages

### 1. Robust Data Cleaning & Preprocessing
* **Stripping Noise**: Raw census target strings contained trailing whitespaces and periods (`<=50K.`), which were cleaned using vectorized pandas operations (`.str.strip().str.replace()`).
* **Missing Value Imputation**: Handled non-standard missing value placeholders (`'?'`) safely within the pipeline.

### 2. Feature Transformation Pipeline
* Employed `sklearn.compose.ColumnTransformer` to split processing streams efficiently.
* Numerical columns were pass-through preserved for continuous variance scaling.
* Categorical arrays mapped dynamically via `OneHotEncoder(handle_unknown='ignore', sparse_output=False)` over specific index ranges `list(range(6, 14))` to guarantee vector alignment.

### 3. Class Imbalance Resolution
* Because the dataset is heavily skewed (~74% earn <=50K), advanced balancing strategies were integrated into the pipeline to prevent majority-class bias and stabilize precision/recall metrics.

## 📈 Model Performance & Results
Through extensive hyperparameter optimization via exhaustive Grid Search, the ensemble classifier yielded the following final results:

* **Final Test Accuracy**: `87.54%`
* **Baseline Accuracy Comparison**: Boosted performance by over `+12.5%` compared to a naive majority-class predictor.

## 💻 Tech Stack
* **Language**: Python 3
* **Environment**: Google Colab / Jupyter Notebooks
* **Libraries**: `Scikit-Learn`, `Pandas`, `NumPy`
# Adult-Income-Classification
