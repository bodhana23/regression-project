"""
Step 3: Multiple Linear Regression — All 10 Features → Diabetes Progression
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.datasets import load_diabetes
from statsmodels.stats.outliers_influence import variance_inflation_factor

# ── 1. Load dataset ───────────────────────────────────────────────────────────
diabetes = load_diabetes()
df = pd.DataFrame(diabetes.data, columns=diabetes.feature_names)
df["target"] = diabetes.target

# ── 2. Multiple OLS regression: target ~ all 10 features ─────────────────────
X = sm.add_constant(df.drop(columns="target"))
y = df["target"]

model = sm.OLS(y, X).fit()

print("=" * 60)
print("MULTIPLE OLS REGRESSION SUMMARY")
print("=" * 60)
print(model.summary())

# ── 3. Plain-English interpretation ──────────────────────────────────────────
R2_simple   = 0.344          # from step 2
R2_multiple = model.rsquared
R2_adj      = model.rsquared_adj

sig_features     = []
nonsig_features  = []

for feature, pval in model.pvalues.items():
    if feature == "const":
        continue
    if pval < 0.05:
        sig_features.append((feature, pval))
    else:
        nonsig_features.append((feature, pval))

print("\n" + "=" * 60)
print("PLAIN-ENGLISH INTERPRETATION")
print("=" * 60)

print("\n--- Significant features (p < 0.05) ---")
for feat, pval in sorted(sig_features, key=lambda x: x[1]):
    coef = model.params[feat]
    direction = "increases" if coef > 0 else "decreases"
    print(f"  {feat:>5s}  coef={coef:+.2f}  p={pval:.4f}  →  "
          f"target {direction} by {abs(coef):.2f} per 1-SD rise in {feat}")

print("\n--- NOT significant features (p ≥ 0.05) ---")
for feat, pval in sorted(nonsig_features, key=lambda x: x[1]):
    print(f"  {feat:>5s}  p={pval:.4f}  →  no reliable independent effect detected")

print(f"""
--- R² improvement ---
  Simple regression (bmi only) : R² = {R2_simple:.3f}
  Multiple regression (all 10) : R² = {R2_multiple:.3f}
  Improvement                  : +{R2_multiple - R2_simple:.3f} ({(R2_multiple - R2_simple)*100:.1f} percentage points)

--- Adjusted R² ---
  R²      = {R2_multiple:.4f}
  Adj. R² = {R2_adj:.4f}
  Gap     = {R2_multiple - R2_adj:.4f}
""")

# ── 4. Variance Inflation Factor (VIF) ───────────────────────────────────────
# VIF is computed on the feature matrix WITHOUT the intercept column
X_features = df.drop(columns="target")

vif_data = pd.DataFrame({
    "feature": X_features.columns,
    "VIF": [
        variance_inflation_factor(X_features.values, i)
        for i in range(X_features.shape[1])
    ],
})
vif_data = vif_data.sort_values("VIF", ascending=False).reset_index(drop=True)
vif_data["flag"] = vif_data["VIF"].apply(
    lambda v: "HIGH - multicollinearity problem" if v > 10 else "OK"
)

print("=" * 60)
print("VARIANCE INFLATION FACTORS (sorted by VIF descending)")
print("=" * 60)
print(vif_data.to_string(index=False))

# Identify high-VIF features for interpretation
high_vif = vif_data[vif_data["VIF"] > 10]

print("\n--- What high VIF means for this model ---")
if high_vif.empty:
    print("  No features exceed VIF = 10. Multicollinearity is not a concern.")
else:
    for _, row in high_vif.iterrows():
        print(f"\n  {row['feature']} (VIF = {row['VIF']:.2f})")
        print(f"    ~{(1 - 1/row['VIF'])*100:.0f}% of this feature's variance is"
              f" explained by the other predictors.")

