"""
Step 6: KNN Regression — Hyperparameter Tuning & Comparison vs Linear Regression
         (5 RFE-selected features: bmi, bp, s1, s2, s5)
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

LR_TEST_R2 = 0.4382   # from step 5

# ── 1. Load dataset, keep RFE-selected features ───────────────────────────────
diabetes = load_diabetes()
df = pd.DataFrame(diabetes.data, columns=diabetes.feature_names)
df["target"] = diabetes.target

FEATURES = ["bmi", "bp", "s1", "s2", "s5"]
X = df[FEATURES]
y = df["target"]

# ── 2. Train / test split ─────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ── 3. Scale features ─────────────────────────────────────────────────────────
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)   # fit + transform on training data
X_test_sc  = scaler.transform(X_test)        # transform ONLY on test data
# Why never fit on test data:
#   Fitting the scaler on test data would leak information about the test
#   distribution into preprocessing, giving an overly optimistic evaluation.
#   In production the scaler sees only training statistics, so we must
#   replicate that here.  Always: fit on train, transform on both.

# ── 4. GridSearchCV hyperparameter tuning ────────────────────────────────────
print("=" * 60)
print("GRIDSEARCHCV — KNN HYPERPARAMETER TUNING")
print("=" * 60)

param_grid = {
    "n_neighbors": list(range(1, 31)),
    "weights": ["uniform", "distance"],
}

grid = GridSearchCV(
    KNeighborsRegressor(),
    param_grid,
    cv=5,
    scoring="r2",
    n_jobs=-1,
    return_train_score=True,
)
grid.fit(X_train_sc, y_train)

best_k       = grid.best_params_["n_neighbors"]
best_weights = grid.best_params_["weights"]
best_cv_r2   = grid.best_score_

print(f"\n  Best K            : {best_k}")
print(f"  Best weights      : {best_weights}")
print(f"  Best CV R²        : {best_cv_r2:.4f}")

# ── 5. K vs CV R² plot ───────────────────────────────────────────────────────
results = pd.DataFrame(grid.cv_results_)

# Separate results by weight type
for wt in ["uniform", "distance"]:
    mask = results["param_weights"] == wt
    results.loc[mask, "mean_test_score_label"] = wt

k_range    = list(range(1, 31))
r2_uniform = results[results["param_weights"] == "uniform"].sort_values(
    "param_n_neighbors")["mean_test_score"].values
r2_distance = results[results["param_weights"] == "distance"].sort_values(
    "param_n_neighbors")["mean_test_score"].values

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(k_range, r2_uniform,  marker="o", markersize=4, label="uniform weights",  color="steelblue")
ax.plot(k_range, r2_distance, marker="s", markersize=4, label="distance weights", color="darkorange")
ax.axvline(best_k, color="red", linestyle="--", linewidth=1.5,
           label=f"Best K = {best_k} ({best_weights})")
ax.set_xlabel("K (number of neighbours)", fontsize=12)
ax.set_ylabel("Mean CV R²", fontsize=12)
ax.set_title("KNN Regression: K vs Cross-Validated R²", fontsize=13)
ax.legend(fontsize=10)
ax.set_xticks(k_range)
plt.tight_layout()
plt.savefig("plots/03_knn_tuning.png", dpi=150)
plt.close()

# Overfitting–underfitting tradeoff visible in the plot:
#   • Small K (e.g. K=1): each prediction uses only the single nearest
#     training point → extremely low bias but very high variance (overfitting).
#     The model memorises noise; CV R² is low and unstable.
#   • Large K: predictions average many neighbours → high bias, low variance
#     (underfitting). The curve flattens and starts to decline as the
#     neighbourhood becomes too broad to capture local patterns.
#   • The peak in the middle is the bias-variance sweet spot — the K where
#     the model is flexible enough to fit signal but not so flexible that
#     it fits noise.

print("\n  Plot saved → plots/03_knn_tuning.png")

# ── 6. Evaluate best model on test set ───────────────────────────────────────
print("\n" + "=" * 60)
print("BEST KNN MODEL — TEST-SET EVALUATION")
print("=" * 60)

best_knn = grid.best_estimator_
knn_preds = best_knn.predict(X_test_sc)

knn_r2   = best_knn.score(X_test_sc, y_test)
knn_mae  = mean_absolute_error(y_test, knn_preds)
knn_rmse = root_mean_squared_error(y_test, knn_preds)

print(f"\n  Test R²   = {knn_r2:.4f}")
print(f"  Test MAE  = {knn_mae:.4f}")
print(f"  Test RMSE = {knn_rmse:.4f}")

cv_scores = cross_val_score(best_knn, X_train_sc, y_train, cv=5, scoring="r2")
print(f"\n  5-fold CV R²  : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
print(f"  Individual    : {np.round(cv_scores, 4)}")

# ── 7. KNN vs Linear Regression summary ──────────────────────────────────────
r2_diff = knn_r2 - LR_TEST_R2
winner  = "KNN" if r2_diff > 0 else "Linear Regression"

print("\n" + "=" * 60)
print("KNN vs LINEAR REGRESSION")
print("=" * 60)
print(f"""
  Linear Regression : {LR_TEST_R2:.4f}
  KNN (best)        : {knn_r2:.4f}
  Difference        : {r2_diff:+.4f} ({r2_diff*100:+.1f} pp)
  Winner            : {winner}
""")
