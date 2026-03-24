"""
Step 7: Final Model Comparison — Linear Regression vs KNN
         (5 RFE-selected features: bmi, bp, s1, s2, s5)
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

# ── 1–3. Load, split, scale ───────────────────────────────────────────────────
diabetes = load_diabetes()
df = pd.DataFrame(diabetes.data, columns=diabetes.feature_names)
df["target"] = diabetes.target

FEATURES = ["bmi", "bp", "s1", "s2", "s5"]
X, y = df[FEATURES], df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler     = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

n_train, n_features = X_train_sc.shape

# ── 4. Train both models ──────────────────────────────────────────────────────
lr  = LinearRegression().fit(X_train_sc, y_train)
knn = KNeighborsRegressor(n_neighbors=15, weights="uniform").fit(X_train_sc, y_train)

lr_preds  = lr.predict(X_test_sc)
knn_preds = knn.predict(X_test_sc)

# ── 5. Compute all metrics ────────────────────────────────────────────────────
def adj_r2(r2, n, p):
    return 1 - (1 - r2) * (n - 1) / (n - p - 1)

def metrics(model, X_tr, X_te, y_tr, y_te, preds):
    r2   = model.score(X_te, y_te)
    ar2  = adj_r2(r2, len(y_te), n_features)
    mae  = mean_absolute_error(y_te, preds)
    rmse = root_mean_squared_error(y_te, preds)
    cv   = cross_val_score(model, X_tr, y_tr, cv=5, scoring="r2")
    return {"R²": r2, "Adj R²": ar2, "MAE": mae, "RMSE": rmse,
            "CV R² mean": cv.mean(), "CV R² std": cv.std()}

lr_m  = metrics(lr,  X_train_sc, X_test_sc, y_train, y_test, lr_preds)
knn_m = metrics(knn, X_train_sc, X_test_sc, y_train, y_test, knn_preds)

# ── 6. Comparison table ───────────────────────────────────────────────────────
print("=" * 62)
print("FINAL MODEL COMPARISON")
print("=" * 62)

metrics_fmt = {
    "R²":         (".4f", True),   # True = higher is better
    "Adj R²":     (".4f", True),
    "MAE":        (".4f", False),  # False = lower is better
    "RMSE":       (".4f", False),
    "CV R² mean": (".4f", True),
    "CV R² std":  (".4f", False),
}

header = f"\n{'Metric':<16} {'Linear Reg':>14} {'KNN (K=15)':>14} {'Winner':>10}"
print(header)
print("-" * 56)

for metric, (fmt, higher_better) in metrics_fmt.items():
    lv, kv = lr_m[metric], knn_m[metric]
    if higher_better:
        winner = "Linear Reg" if lv >= kv else "KNN"
    else:
        winner = "Linear Reg" if lv <= kv else "KNN"
    print(f"{metric:<16} {lv:>14{fmt}} {kv:>14{fmt}} {winner:>10}")

# ── 7. 2×2 diagnostic figure ─────────────────────────────────────────────────
lr_resid  = y_test.values - lr_preds
knn_resid = y_test.values - knn_preds

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Linear Regression vs KNN — Diagnostic Plots", fontsize=15, y=1.01)

plot_cfg = [
    # (ax, x, y, xlabel, ylabel, title, ref_line_type)
    (axes[0, 0], lr_preds,  lr_resid,  "Predicted",        "Residual",
     f"LR Residuals  (R²={lr_m['R²']:.3f}, RMSE={lr_m['RMSE']:.1f})",  "hline"),
    (axes[0, 1], knn_preds, knn_resid, "Predicted",        "Residual",
     f"KNN Residuals (R²={knn_m['R²']:.3f}, RMSE={knn_m['RMSE']:.1f})", "hline"),
    (axes[1, 0], y_test.values, lr_preds,  "Actual", "Predicted",
     f"LR Actual vs Predicted  (R²={lr_m['R²']:.3f})",  "diag"),
    (axes[1, 1], y_test.values, knn_preds, "Actual", "Predicted",
     f"KNN Actual vs Predicted (R²={knn_m['R²']:.3f})", "diag"),
]

colors = {"LR": "steelblue", "KNN": "darkorange"}

for i, (ax, xdata, ydata, xl, yl, title, reftype) in enumerate(plot_cfg):
    color = "steelblue" if i in (0, 2) else "darkorange"
    ax.scatter(xdata, ydata, alpha=0.45, s=22, color=color)
    if reftype == "hline":
        ax.axhline(0, color="red", linewidth=1.5, linestyle="--")
        ax.set_xlabel(xl, fontsize=11)
        ax.set_ylabel(yl, fontsize=11)
    else:  # diagonal y=x
        mn = min(xdata.min(), ydata.min()) - 5
        mx = max(xdata.max(), ydata.max()) + 5
        ax.plot([mn, mx], [mn, mx], color="red", linewidth=1.5,
                linestyle="--", label="y = x (perfect)")
        ax.set_xlabel(xl, fontsize=11)
        ax.set_ylabel(yl, fontsize=11)
        ax.legend(fontsize=9)
    ax.set_title(title, fontsize=11)

plt.tight_layout()
plt.savefig("plots/04_model_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("\n  Plot saved → plots/04_model_comparison.png")

# ── 8. Final verdict ──────────────────────────────────────────────────────────
lr_wins  = sum(
    (lr_m[m] >= knn_m[m] if hb else lr_m[m] <= knn_m[m])
    for m, (_, hb) in metrics_fmt.items()
)
knn_wins = len(metrics_fmt) - lr_wins
overall  = "Linear Regression" if lr_wins >= knn_wins else "KNN"

print("\n" + "=" * 62)
print("FINAL VERDICT")
print("=" * 62)
print(f"""
  Winner            : {overall}
  Linear Reg wins   : {lr_wins}/{len(metrics_fmt)} metrics
  KNN wins          : {knn_wins}/{len(metrics_fmt)} metrics
""")
