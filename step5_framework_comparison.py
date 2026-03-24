"""
Step 5: Framework Comparison — Statsmodels vs Scikit-learn
         (5 RFE-selected features: bmi, bp, s1, s2, s5)
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import cross_val_score, train_test_split

# ── 1. Load dataset, keep only RFE-selected features ─────────────────────────
diabetes = load_diabetes()
df = pd.DataFrame(diabetes.data, columns=diabetes.feature_names)
df["target"] = diabetes.target

FEATURES = ["bmi", "bp", "s1", "s2", "s5"]
X = df[FEATURES]
y = df["target"]

# ── 2. Train / test split (80 / 20) ──────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Train size: {len(X_train)}  |  Test size: {len(X_test)}\n")

# ── 3. Statsmodels OLS ────────────────────────────────────────────────────────
print("=" * 60)
print("STATSMODELS OLS")
print("=" * 60)

X_train_sm = sm.add_constant(X_train)
X_test_sm  = sm.add_constant(X_test)

sm_model = sm.OLS(y_train, X_train_sm).fit()
print(sm_model.summary())

sm_preds = sm_model.predict(X_test_sm)
sm_r2   = 1 - np.sum((y_test - sm_preds) ** 2) / np.sum((y_test - y_test.mean()) ** 2)
sm_mae  = mean_absolute_error(y_test, sm_preds)
sm_rmse = root_mean_squared_error(y_test, sm_preds)

print(f"\nStatsmodels — Test-set metrics:")
print(f"  R²   = {sm_r2:.4f}")
print(f"  MAE  = {sm_mae:.4f}")
print(f"  RMSE = {sm_rmse:.4f}")

# ── 4. Scikit-learn LinearRegression ─────────────────────────────────────────
print("\n" + "=" * 60)
print("SCIKIT-LEARN LinearRegression")
print("=" * 60)

sk_model = LinearRegression()
sk_model.fit(X_train, y_train)
sk_preds = sk_model.predict(X_test)

sk_r2   = sk_model.score(X_test, y_test)
sk_mae  = mean_absolute_error(y_test, sk_preds)
sk_rmse = root_mean_squared_error(y_test, sk_preds)

print("\nCoefficients:")
for feat, coef in zip(FEATURES, sk_model.coef_):
    print(f"  {feat:<6} {coef:+.4f}")
print(f"  {'const':<6} {sk_model.intercept_:+.4f}")

print(f"\nScikit-learn — Test-set metrics:")
print(f"  R²   = {sk_r2:.4f}")
print(f"  MAE  = {sk_mae:.4f}")
print(f"  RMSE = {sk_rmse:.4f}")

# ── 5. Side-by-side comparison table ─────────────────────────────────────────
print("\n" + "=" * 60)
print("SIDE-BY-SIDE COMPARISON (test set)")
print("=" * 60)
print(f"\n{'Metric':<10} {'Statsmodels':>14} {'Scikit-learn':>14} {'Match?':>8}")
print("-" * 50)
for label, sv, skv in [("R²", sm_r2, sk_r2), ("MAE", sm_mae, sk_mae), ("RMSE", sm_rmse, sk_rmse)]:
    match = "✓" if abs(sv - skv) < 1e-8 else "✗"
    print(f"{label:<10} {sv:>14.6f} {skv:>14.6f} {match:>8}")


# ── 7. 5-fold cross-validation on training data ───────────────────────────────
print("=" * 60)
print("5-FOLD CROSS-VALIDATION (training data, scikit-learn)")
print("=" * 60)

cv_scores = cross_val_score(
    LinearRegression(), X_train, y_train,
    cv=5, scoring="r2"
)

print(f"\n  Individual fold R² scores: {np.round(cv_scores, 4)}")
print(f"  Mean  R² : {cv_scores.mean():.4f}")
print(f"  Std   R² : {cv_scores.std():.4f}")
print(f"  95% CI   : [{cv_scores.mean() - 2*cv_scores.std():.4f}, "
      f"{cv_scores.mean() + 2*cv_scores.std():.4f}]")

