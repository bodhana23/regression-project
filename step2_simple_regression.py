"""
Step 2: Simple Linear Regression — BMI → Diabetes Progression
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.datasets import load_diabetes

# ── 1. Load dataset ───────────────────────────────────────────────────────────
diabetes = load_diabetes()
df = pd.DataFrame(diabetes.data, columns=diabetes.feature_names)
df["target"] = diabetes.target

# ── 2. Simple OLS regression: target ~ bmi ────────────────────────────────────
X = sm.add_constant(df["bmi"])   # adds intercept column (const = 1)
y = df["target"]

model = sm.OLS(y, X).fit()

print("=" * 60)
print("OLS REGRESSION SUMMARY")
print("=" * 60)
print(model.summary())

# ── 3. Scatter plot with regression line ─────────────────────────────────────
intercept = model.params["const"]
coef_bmi  = model.params["bmi"]
r_squared = model.rsquared

x_vals = np.linspace(df["bmi"].min(), df["bmi"].max(), 200)
y_vals = intercept + coef_bmi * x_vals

label = f"ŷ = {intercept:.1f} + {coef_bmi:.1f}·bmi   (R² = {r_squared:.3f})"

fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(df["bmi"], df["target"], alpha=0.4, s=25, color="steelblue", label="Observed")
ax.plot(x_vals, y_vals, color="red", linewidth=2, label=label)

ax.set_xlabel("BMI (standardised)", fontsize=12)
ax.set_ylabel("Diabetes Progression Score", fontsize=12)
ax.set_title("Simple Linear Regression: BMI → Diabetes Progression", fontsize=13)
ax.legend(fontsize=10)
plt.tight_layout()
plt.savefig("plots/02_simple_linear_regression.png", dpi=150)
plt.close()

print("Plot saved → plots/02_simple_linear_regression.png")
