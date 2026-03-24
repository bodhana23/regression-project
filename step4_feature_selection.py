"""
Step 4: Feature Selection — F-Regression, Mutual Information, RFE
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.datasets import load_diabetes
from sklearn.feature_selection import RFE, f_regression, mutual_info_regression
from sklearn.linear_model import LinearRegression
from statsmodels.stats.outliers_influence import variance_inflation_factor

# ── 1. Load dataset ───────────────────────────────────────────────────────────
diabetes = load_diabetes()
X_df = pd.DataFrame(diabetes.data, columns=diabetes.feature_names)
y    = pd.Series(diabetes.target, name="target")

R2_FULL = 0.518   # from step 3

def sig_stars(p):
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return ""

# ── 2. Method 1 — F-Regression ───────────────────────────────────────────────
print("=" * 60)
print("METHOD 1: F-REGRESSION")
print("=" * 60)

f_scores, f_pvalues = f_regression(X_df, y)
f_df = (
    pd.DataFrame({"feature": X_df.columns, "F_score": f_scores, "p_value": f_pvalues})
    .sort_values("F_score", ascending=False)
    .reset_index(drop=True)
)
f_df["stars"] = f_df["p_value"].apply(sig_stars)
f_df["rank"]  = range(1, len(f_df) + 1)

print(f"\n{'Rank':<6}{'Feature':<10}{'F-score':>10}{'p-value':>14}{'Sig':>6}")
print("-" * 46)
for _, row in f_df.iterrows():
    print(f"{int(row['rank']):<6}{row['feature']:<10}{row['F_score']:>10.2f}"
          f"{row['p_value']:>14.4e}{row['stars']:>6}")

print("\n  *** p<0.001  ** p<0.01  * p<0.05")
top5_f = set(f_df.head(5)["feature"])

# ── 3. Method 2 — Mutual Information ─────────────────────────────────────────
print("\n" + "=" * 60)
print("METHOD 2: MUTUAL INFORMATION")
print("=" * 60)

mi_scores = mutual_info_regression(X_df, y, random_state=42)
mi_df = (
    pd.DataFrame({"feature": X_df.columns, "MI_score": mi_scores})
    .sort_values("MI_score", ascending=False)
    .reset_index(drop=True)
)
mi_df["rank"] = range(1, len(mi_df) + 1)

print(f"\n{'Rank':<6}{'Feature':<10}{'MI Score':>12}")
print("-" * 28)
for _, row in mi_df.iterrows():
    print(f"{int(row['rank']):<6}{row['feature']:<10}{row['MI_score']:>12.4f}")

print("\n  MI score = bits of information feature shares with target.")
print("  Higher → more predictive (captures non-linear relationships too).")
top5_mi = set(mi_df.head(5)["feature"])

# ── 4. Method 3 — Recursive Feature Elimination (RFE) ────────────────────────
print("\n" + "=" * 60)
print("METHOD 3: RFE (Recursive Feature Elimination, top 5)")
print("=" * 60)

rfe = RFE(estimator=LinearRegression(), n_features_to_select=5)
rfe.fit(X_df, y)

rfe_df = (
    pd.DataFrame({"feature": X_df.columns, "rank": rfe.ranking_, "selected": rfe.support_})
    .sort_values("rank")
    .reset_index(drop=True)
)

print(f"\n{'Feature':<10}{'RFE Rank':>10}{'Status':>20}")
print("-" * 40)
for _, row in rfe_df.iterrows():
    status = "SELECTED" if row["selected"] else f"eliminated (rank {int(row['rank'])})"
    print(f"{row['feature']:<10}{int(row['rank']):>10}  {status}")

rfe_selected = list(rfe_df[rfe_df["selected"]]["feature"])
top5_rfe = set(rfe_selected)

# ── 5. Comparison summary ─────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("COMPARISON SUMMARY — TOP 5 FEATURES PER METHOD")
print("=" * 60)

all_features = list(X_df.columns)
header = f"\n{'Feature':<10}{'F-Reg':>10}{'Mut.Info':>10}{'RFE':>10}{'Votes':>8}"
print(header)
print("-" * 48)

for feat in all_features:
    in_f   = "✓" if feat in top5_f   else "-"
    in_mi  = "✓" if feat in top5_mi  else "-"
    in_rfe = "✓" if feat in top5_rfe else "-"
    votes  = sum([feat in top5_f, feat in top5_mi, feat in top5_rfe])
    print(f"{feat:<10}{in_f:>10}{in_mi:>10}{in_rfe:>10}{votes:>8}")

consensus = {f for f in all_features
             if sum([f in top5_f, f in top5_mi, f in top5_rfe]) >= 2}
print(f"\n  Features selected by ≥ 2 methods: {sorted(consensus)}")

# ── 6. Refit OLS on RFE-selected features ────────────────────────────────────
print("\n" + "=" * 60)
print(f"OLS MODEL — RFE-SELECTED FEATURES: {sorted(rfe_selected)}")
print("=" * 60)

X_sel  = sm.add_constant(X_df[rfe_selected])
model_sel = sm.OLS(y, X_sel).fit()
print(model_sel.summary())

# VIF for selected features (no intercept column)
X_sel_raw = X_df[rfe_selected]
vif_sel = pd.DataFrame({
    "feature": X_sel_raw.columns,
    "VIF": [
        variance_inflation_factor(X_sel_raw.values, i)
        for i in range(X_sel_raw.shape[1])
    ],
}).sort_values("VIF", ascending=False).reset_index(drop=True)
vif_sel["flag"] = vif_sel["VIF"].apply(
    lambda v: "HIGH" if v > 10 else "OK"
)

print("\n--- VIF for selected features ---")
print(vif_sel.to_string(index=False))

# ── 7. Tradeoff summary ───────────────────────────────────────────────────────
R2_sel  = model_sel.rsquared
R2_loss = R2_FULL - R2_sel
high_vif_full = 4   # s1, s2, s3, s5 from step 3
high_vif_sel  = int((vif_sel["VIF"] > 10).sum())

print("\n" + "=" * 60)
print("TRADEOFF: FULL MODEL vs RFE-SELECTED MODEL")
print("=" * 60)
print(f"""
  Full model  (10 features) : R² = {R2_FULL:.3f}   |  High-VIF features: {high_vif_full}
  Selected model (5 features): R² = {R2_sel:.3f}   |  High-VIF features: {high_vif_sel}
  R² loss                    :    -{R2_loss:.3f} ({R2_loss*100:.1f} percentage points)
""")
