"""
evaluate.py — Model evaluation: metrics, plots, persistence.
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from src.config import FIGURES_DIR, METRICS_DIR


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, label: str = "") -> dict:
    """Compute RMSE, MAE, R². Print and return as dict."""
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae  = float(mean_absolute_error(y_true, y_pred))
    r2   = float(r2_score(y_true, y_pred))
    print(f"{'─'*45}")
    print(f"  {label or 'Metrics'}")
    print(f"{'─'*45}")
    print(f"  RMSE : {rmse:>10.2f}  lbs")
    print(f"  MAE  : {mae:>10.2f}  lbs")
    print(f"  R²   : {r2:>10.4f}")
    print(f"{'─'*45}")
    return {"label": label, "RMSE": rmse, "MAE": mae, "R2": r2}


def save_metrics(metrics: dict, filename: str) -> Path:
    """Save metrics to reports/metrics/{filename}."""
    path = METRICS_DIR / filename
    # Exclude numpy arrays (preds, trues) — not JSON-serializable
    _skip = {"preds", "trues"}
    with open(path, "w") as f:
        json.dump({k: v for k, v in metrics.items() if k not in _skip}, f, indent=2)
    print(f"  Metrics saved → {path}")
    return path


def load_metrics(filename: str) -> dict:
    """Load metrics from reports/metrics/{filename}."""
    with open(METRICS_DIR / filename) as f:
        return json.load(f)


def plot_pred_vs_actual(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str = "",
    save_name: str = None,
) -> None:
    plt.figure(figsize=(6, 6))
    n = min(len(y_true), 3000)
    plt.scatter(y_true[:n], y_pred[:n], alpha=0.2, s=8, color="steelblue")
    lim = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    plt.plot(lim, lim, "r--", linewidth=2)
    plt.xlabel("Actual total_lift"); plt.ylabel("Predicted total_lift")
    plt.title(f"{title}  (R²={r2_score(y_true, y_pred):.4f})")
    plt.tight_layout()
    if save_name:
        path = FIGURES_DIR / save_name
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"  Figure saved → {path}")
    plt.show()


def plot_feature_importance(
    model,
    feature_cols: list,
    title: str = "",
    top_n: int = 15,
    save_name: str = None,
) -> None:
    import pandas as pd
    imp = pd.Series(model.feature_importances_, index=feature_cols)
    imp.nlargest(top_n).sort_values().plot(kind="barh", figsize=(10, 6), color="teal")
    plt.title(title or f"Top {top_n} Feature Importances")
    plt.xlabel("Importance"); plt.tight_layout()
    if save_name:
        path = FIGURES_DIR / save_name
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"  Figure saved → {path}")
    plt.show()


def compare_metrics_bar(
    metrics_list: list,
    title: str = "",
    save_name: str = None,
) -> None:
    """Bar chart comparing multiple metrics dicts. Each dict needs 'label' key."""
    import pandas as pd
    df = pd.DataFrame(metrics_list).set_index("label")
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    colors = plt.cm.tab10.colors
    for ax, metric in zip(axes, ["RMSE", "MAE", "R2"]):
        bars = df[metric].plot(
            kind="bar", ax=ax, color=colors[:len(df)], edgecolor="black", rot=20, width=0.6
        )
        ax.set_title(metric); ax.set_ylabel("Value")
        for bar, val in zip(ax.patches, df[metric]):
            ax.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.01,
                f"{val:.2f}" if metric != "R2" else f"{val:.4f}",
                ha="center", fontsize=9, fontweight="bold",
            )
    if title:
        fig.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    if save_name:
        path = FIGURES_DIR / save_name
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"  Figure saved → {path}")
    plt.show()
