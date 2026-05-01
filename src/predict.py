"""Prediction tables and diagnostic plots.

Operates on the fold-result dicts produced by `model.leave_one_race_out`.
Pure post-processing — no model training happens here.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def prediction_table(fold_result: dict) -> pd.DataFrame:
    """Per-driver predicted average pace vs. actual finish for one held-out race."""
    test_df = fold_result["test_df"]
    tbl = test_df.groupby("Driver").agg(
        Team=("Team", "first") if "Team" in test_df.columns else ("Driver", "first"),
        ActualAvgLap=("LapTimeSec", "mean"),
        PredAvgLap=("Pred", "mean"),
        FinishPos=("FinishPos", "first"),
    ).reset_index()
    tbl["PredictedRank"] = tbl["PredAvgLap"].rank(method="min").astype(int)
    tbl = tbl.sort_values("PredictedRank")
    tbl["LapErrorSec"] = tbl["PredAvgLap"] - tbl["ActualAvgLap"]
    return tbl


def plot_diagnostics(fold_result: dict, out_path: str) -> None:
    """Predicted-vs-actual scatter + per-driver residual boxplot."""
    test_df = fold_result["test_df"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Predicted vs. actual lap times
    sns.scatterplot(x="LapTimeSec", y="Pred", hue="Compound",
                    data=test_df, alpha=0.5, ax=axes[0])
    lo, hi = test_df["LapTimeSec"].min(), test_df["LapTimeSec"].max()
    axes[0].plot([lo, hi], [lo, hi], "k--", lw=1)
    axes[0].set_xlabel("Actual lap time (s)")
    axes[0].set_ylabel("Predicted lap time (s)")
    axes[0].set_title(f"Pred vs. Actual — held-out: {fold_result['HeldOut']}")

    # Per-driver residual boxplot
    test_df = test_df.assign(Resid=test_df["Pred"] - test_df["LapTimeSec"])
    order = test_df.groupby("Driver")["Resid"].median().sort_values().index
    sns.boxplot(x="Driver", y="Resid", data=test_df, order=order, ax=axes[1])
    axes[1].axhline(0, color="k", lw=1)
    axes[1].set_title("Residuals by driver (s)")
    axes[1].tick_params(axis="x", rotation=75)

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_feature_importance(fold_result: dict, out_path: str, top_k: int = 20) -> None:
    """Top-K feature importance bar chart (only for tree-based models)."""
    model = fold_result["model"]
    names = fold_result["feat_names"]
    if not hasattr(model, "feature_importances_"):
        return
    imp = model.feature_importances_
    s = pd.Series(imp, index=names).sort_values(ascending=False).head(top_k)
    fig, ax = plt.subplots(figsize=(8, 6))
    s[::-1].plot(kind="barh", ax=ax, color="steelblue")
    ax.set_title(f"Top {top_k} feature importances ({fold_result['HeldOut']} held out)")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
