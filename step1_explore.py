"""
Step 1: Exploratory Data Analysis — Diabetes Dataset
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for saving plots
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_diabetes

# ── 1. Load dataset ──────────────────────────────────────────────────────────
diabetes = load_diabetes()

# Build DataFrame: features + target in one table
df = pd.DataFrame(diabetes.data, columns=diabetes.feature_names)
df["target"] = diabetes.target

# ── 2. Basic info ─────────────────────────────────────────────────────────────
print("=" * 60)
print("DATASET OVERVIEW")
print("=" * 60)
print(f"Shape         : {df.shape[0]} rows × {df.shape[1]} columns")
print(f"Feature names : {diabetes.feature_names}")
print(f"\nTarget description: quantitative measure of diabetes disease progression one year after baseline (integer 25–346)")

# ── 3. Summary statistics ─────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("SUMMARY STATISTICS")
print("=" * 60)
print(df.describe().round(4).to_string())

# ── 4. Feature–target correlations ───────────────────────────────────────────
print("\n" + "=" * 60)
print("FEATURE CORRELATIONS WITH TARGET (sorted by |r|)")
print("=" * 60)
corr_with_target = (
    df.corr()["target"]
    .drop("target")                        # exclude self-correlation
    .rename("pearson_r")
    .to_frame()
    .assign(abs_r=lambda x: x["pearson_r"].abs())
    .sort_values("abs_r", ascending=False)
    .drop(columns="abs_r")
)
print(corr_with_target.round(4).to_string())

# ── 5. Correlation heatmap ────────────────────────────────────────────────────
os.makedirs("plots", exist_ok=True)

fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(
    df.corr().round(2),
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    linewidths=0.5,
    ax=ax,
)
ax.set_title("Diabetes Dataset — Full Correlation Matrix", fontsize=14, pad=12)
plt.tight_layout()
plt.savefig("plots/01_correlation_heatmap.png", dpi=150)
plt.close()
print("\nHeatmap saved → plots/01_correlation_heatmap.png")
