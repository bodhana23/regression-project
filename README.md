# Linear Regression vs KNN Regression — Comparative Analysis

## Objective

This project walks through a complete supervised regression workflow on the sklearn Diabetes dataset. Starting from exploratory data analysis, it progresses through simple and multiple linear regression, feature selection, framework comparison (statsmodels vs scikit-learn), and KNN regression — culminating in a head-to-head model comparison with residual diagnostics and a data-driven verdict on which model wins and why.

## Dataset

**Source:** `sklearn.datasets.load_diabetes`
**Samples:** 442 patients
**Features:** 10 physiological measurements (age, sex, bmi, bp, s1–s6), all standardised to mean 0, std ~0.048
**Target:** Quantitative measure of diabetes disease progression one year after baseline (integer, range 25–346, mean 152.1)

## Project Structure

```
regression-project/
│
├── step1_explore.py              # EDA: summary stats, correlations, heatmap
├── step2_simple_regression.py    # Simple OLS: bmi → target
├── step3_multiple_regression.py  # Multiple OLS: all 10 features + VIF analysis
├── step4_feature_selection.py    # F-Regression, Mutual Info, RFE — top 5 features
├── step5_framework_comparison.py # Statsmodels vs scikit-learn on 5 RFE features
├── step6_knn_regression.py       # KNN with GridSearchCV tuning (K=1–30)
├── step7_final_comparison.py     # LR vs KNN: metrics table + diagnostic plots
├── step8_summary.py              # Full pipeline summary report
│
├── plots/
│   ├── 01_correlation_heatmap.png        # Feature correlation matrix
│   ├── 02_simple_linear_regression.png   # BMI scatter + regression line
│   ├── 03_knn_tuning.png                 # K vs CV R² (uniform & distance)
│   └── 04_model_comparison.png           # 2×2 residual & actual-vs-predicted
│
├── requirements.txt
└── README.md
```

## Key Findings

1. **BMI is the single strongest predictor** (r = 0.587, F-score rank #1 across all three selection methods), followed by s5 (log-triglycerides) and bp (blood pressure).

2. **Multicollinearity is a real problem in the full model** — four cholesterol-related features (s1, s2, s3, s5) have VIF > 10 (s1 reaches VIF = 59), making their individual coefficients unreliable despite the overall model being significant.

3. **RFE feature selection drops 5 features for only 1.9 pp of R²** — reducing from R² = 0.518 (10 features) to R² = 0.499 (5 features: bmi, bp, s1, s2, s5) while completely eliminating all VIF > 10 issues.

4. **Statsmodels and scikit-learn produce identical predictions** (R², MAE, RMSE match to 6 decimal places) — the difference is purely the API: statsmodels for inference and diagnostics, scikit-learn for pipelines and cross-validation.

5. **Linear Regression outperforms KNN (R² 0.438 vs 0.429)** on this dataset. With only 442 samples and largely linear feature-target relationships, OLS leverages global structure more efficiently than KNN's distance-based local neighbourhoods.

## How to Run

```bash
# 1. Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate        # macOS/Linux
# venv\Scripts\activate         # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run steps in order
python step1_explore.py
python step2_simple_regression.py
python step3_multiple_regression.py
python step4_feature_selection.py
python step5_framework_comparison.py
python step6_knn_regression.py
python step7_final_comparison.py
python step8_summary.py         # end-to-end summary report
```

Plots are saved to the `plots/` directory automatically.

## Tools Used

| Tool | Purpose |
|---|---|
| Python 3 | Core language |
| pandas | Data loading, manipulation, DataFrames |
| numpy | Numerical operations |
| scikit-learn | ML models, feature selection, cross-validation, scaling |
| statsmodels | OLS regression, p-values, confidence intervals, VIF |
| matplotlib | Base plotting |
| seaborn | Correlation heatmap |

## What I Learned

**When to use Linear Regression:**
OLS is the right default when the relationship between features and target is approximately linear, when you need interpretable coefficients with statistical inference (p-values, confidence intervals), or when working with small datasets where distance-based methods produce noisy neighbourhoods. It is also far easier to deploy and explain to stakeholders.

**When to use KNN Regression:**
KNN shines when the true relationship is non-linear or has complex local structure that a global linear model cannot capture. It requires no distributional assumptions and adapts naturally to multi-modal targets. Its main prerequisites are a large enough dataset to form meaningful neighbourhoods and feature scaling — without these, it tends to underperform simpler parametric models.

**The broader lesson:**
The two models are complementary, not competing. Use statsmodels OLS early to understand *which features matter and why*; use scikit-learn's pipeline and cross-validation infrastructure to *measure generalisation honestly* and compare candidates fairly. On small, mostly-linear datasets like the Diabetes benchmark, the interpretable model wins — but on larger datasets with non-linear structure, KNN (or tree ensembles) will pull ahead.
