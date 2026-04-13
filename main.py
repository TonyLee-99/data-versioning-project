#!/usr/bin/env python3
"""
main.py — Training entry point.  This is the "unchanged training code" that
data versioning tools allow you to run against any data version.

Usage
─────
# 1. Prepare processed data (run once):
    python main.py --prepare

# 2. Train on a specific data version:
    python main.py --data data/processed/v1/data.csv --label v1
    python main.py --data data/processed/v2/data.csv --label v2

# 3. Train on a DVC/LFS-managed file (version controlled externally):
    python main.py --data versioning/dvc_repo/current_data.csv --label v1
    # switch data version via:  git checkout v2 && dvc checkout
    python main.py --data versioning/dvc_repo/current_data.csv --label v2
    #                                          ↑ same command, different data

# 4. Also run Differential Privacy model:
    python main.py --data data/processed/v2/data.csv --label v2 --dp
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")          # non-interactive backend for script use

# Allow running from project root without installing the package
sys.path.insert(0, str(Path(__file__).parent))

from src.config import FIGURES_DIR, METRICS_DIR
from src.data_prep import load_raw, add_total_lift, clean_data, prepare_features, save_processed
from src.train import train_rf, split_data
from src.evaluate import compute_metrics, save_metrics, plot_pred_vs_actual


# ── Sub-commands ──────────────────────────────────────────────────────────────

def cmd_prepare():
    """Generate data/processed/v1/data.csv and v2/data.csv from raw athletes.csv."""
    print("=" * 55)
    print("Preparing processed data")
    print("=" * 55)

    raw = load_raw()
    print(f"  Raw data loaded: {raw.shape[0]:,} rows")

    print("\n[v1] Adding total_lift to raw data ...")
    v1 = add_total_lift(raw)
    save_processed(v1, "v1")

    print("\n[v2] Applying cleaning pipeline ...")
    v2 = clean_data(raw)
    save_processed(v2, "v2")

    print(f"\nDone.  v1: {len(v1):,} rows  |  v2: {len(v2):,} rows")


def cmd_train(data_path: str, label: str, fit_cols: list = None) -> dict:
    """
    Load CSV at data_path, engineer features, train RF, evaluate, save outputs.
    Returns a dict with model, metrics, feature_cols, X_test, y_test.
    """
    print("\n" + "=" * 55)
    print(f"Training on: {data_path}  (label={label})")
    print("=" * 55)

    import pandas as pd
    df = pd.read_csv(data_path)
    print(f"  Loaded: {df.shape[0]:,} rows x {df.shape[1]} cols")

    X, y, feature_cols = prepare_features(df, fit_cols=fit_cols)
    X_train, X_test, y_train, y_test = split_data(X, y)
    print(f"  Features: {len(feature_cols)}  |  Train: {len(X_train):,}  |  Test: {len(X_test):,}")

    model   = train_rf(X_train, y_train)
    y_pred  = model.predict(X_test)
    metrics = compute_metrics(y_test, y_pred, label=f"RF {label}")

    save_metrics(metrics, f"rf_{label}.json")
    plot_pred_vs_actual(
        y_test, y_pred,
        title=f"RF {label}",
        save_name=f"pred_vs_actual_{label}.png",
    )

    return {
        "model":        model,
        "metrics":      metrics,
        "feature_cols": feature_cols,
        "X_test":       X_test,
        "y_test":       y_test,
        "y_pred":       y_pred,
    }


def cmd_train_dp(data_path: str, label: str, fit_cols: list = None) -> dict:
    """Train DP-SGD MLP with Opacus on data at data_path."""
    from src.train_dp import make_loaders, train_nodp, train_dp
    import matplotlib.pyplot as plt
    import pandas as pd

    print("\n" + "=" * 55)
    print(f"DP Training on: {data_path}  (label={label})")
    print("=" * 55)

    df = pd.read_csv(data_path)
    X, y, feature_cols = prepare_features(df, fit_cols=fit_cols)
    X_train, X_test, y_train, y_test = split_data(X, y)

    train_loader, test_loader, _, y_mean, y_std = make_loaders(X_train, y_train, X_test, y_test)
    n_features = X_train.shape[1]

    # Non-DP baseline (same architecture, for fair comparison)
    _, nodp_metrics, nodp_losses = train_nodp(train_loader, test_loader, n_features, y_mean, y_std)

    # DP model
    _, dp_metrics, final_eps, dp_losses = train_dp(train_loader, test_loader, n_features, y_mean, y_std)

    save_metrics({**nodp_metrics, "label": f"MLP no-DP {label}"}, f"mlp_nodp_{label}.json")
    save_metrics({**dp_metrics,   "label": f"MLP DP {label}"},    f"mlp_dp_{label}.json")

    # Slide-ready comparison figure
    matplotlib.use("Agg")
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    bar_labels = ["No DP", f"DP (ε={final_eps:.2f})"]
    colors     = ["steelblue", "tomato"]

    for ax, metric in zip(axes[:3], ["RMSE", "MAE", "R2"]):
        vals = [nodp_metrics[metric], dp_metrics[metric]]
        bars = ax.bar(bar_labels, vals, color=colors, edgecolor="black", width=0.5)
        ax.set_title(f"Test {metric}")
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.01,
                f"{val:.2f}" if metric != "R2" else f"{val:.4f}",
                ha="center", fontsize=9, fontweight="bold",
            )
        ax.tick_params(axis="x", rotation=10)

    axes[3].plot(nodp_losses, "steelblue", lw=2, label="No DP")
    axes[3].plot(dp_losses,   "tomato",    lw=2, ls="--", label=f"DP (ε={final_eps:.2f})")
    axes[3].set_xlabel("Epoch"); axes[3].set_ylabel("Loss"); axes[3].legend()
    axes[3].set_title("Training Loss")

    fig.suptitle(
        f"Non-DP vs DP MLP  |  {label}  |  ε={final_eps:.4f}, δ=1e-5",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout()
    fig_path = FIGURES_DIR / f"dp_comparison_{label}.png"
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    print(f"  Slide figure saved → {fig_path}")

    return {"nodp_metrics": nodp_metrics, "dp_metrics": dp_metrics, "epsilon": final_eps}


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Train total_lift prediction model (data-version-agnostic).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--prepare", action="store_true",
        help="Generate data/processed/v1/ and v2/ from raw data.",
    )
    parser.add_argument(
        "--data", type=str, default=None,
        help="Path to the CSV file to train on.",
    )
    parser.add_argument(
        "--label", type=str, default="run",
        help="Label for saved metrics/figures (default: 'run').",
    )
    parser.add_argument(
        "--dp", action="store_true",
        help="Also train a DP model with Opacus.",
    )
    args = parser.parse_args()

    if args.prepare:
        cmd_prepare()
        return

    if args.data is None:
        parser.print_help()
        sys.exit(1)

    if not Path(args.data).exists():
        print(f"Error: data file not found: {args.data}")
        sys.exit(1)

    result = cmd_train(args.data, args.label)

    if args.dp:
        cmd_train_dp(args.data, args.label, fit_cols=result["feature_cols"])

    print("\nAll outputs saved to reports/")


if __name__ == "__main__":
    main()
