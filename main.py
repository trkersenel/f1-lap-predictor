"""F1 lap-time predictor — pipeline entrypoint.

Run from project root:
    python main.py
"""

from __future__ import annotations

import os
import warnings

import pandas as pd

# Register FastF1's matplotlib styles (kept for parity with original script)
import fastf1.plotting  # noqa: F401

from src.data_loader import RaceSpec, load_many_races
from src.feature_engineering import clean_and_engineer
from src.model import HAS_LGBM, leave_one_race_out
from src.predict import (
    plot_diagnostics,
    plot_feature_importance,
    prediction_table,
)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


def _summary(folds, label: str) -> None:
    """Print mean MAE/RMSE/rho across folds for one model."""
    if not folds:
        return
    m = pd.DataFrame(folds)[["MAE", "RMSE", "RankRho"]]
    print(f"\n{label} mean: MAE={m.MAE.mean():.3f}s  RMSE={m.RMSE.mean():.3f}s  "
          f"rho={m.RankRho.mean():+.2f}")


def main() -> None:
    # A small but varied set: different track types and weather profiles.
    # Add/remove freely. The first run is slow (downloads); later runs use the cache.
    races = [
        RaceSpec(2023, "Bahrain"),
        RaceSpec(2023, "Spain"),
        RaceSpec(2023, "Britain"),
        RaceSpec(2023, "Hungary"),
        RaceSpec(2023, "Belgium"),
        RaceSpec(2023, "Monza"),
        RaceSpec(2023, "Singapore"),
        RaceSpec(2023, "Japan"),
    ]

    print("\n=== 1. Loading races ===")
    raw = load_many_races(races)
    print(f"Loaded {len(raw):,} laps across {raw['Event'].nunique()} events")

    print("\n=== 2. Cleaning + feature engineering ===")
    df = clean_and_engineer(raw)
    print(f"After filtering: {len(df):,} clean racing laps")

    out_dir = os.path.dirname(os.path.abspath(__file__))

    print("\n=== 3+4. Random Forest (leave-one-race-out) ===")
    rf_folds = leave_one_race_out(df, model_name="rf")

    if HAS_LGBM:
        print("\n=== 3+4. LightGBM (leave-one-race-out) ===")
        lgbm_folds = leave_one_race_out(df, model_name="lgbm")
    else:
        lgbm_folds = []
        print("\n(skipping LightGBM — not installed)")

    _summary(rf_folds, "Random Forest")
    _summary(lgbm_folds, "LightGBM")

    # Pick the best-performing held-out race for diagnostics + prediction table
    best = min(rf_folds, key=lambda r: r["MAE"])
    tbl = prediction_table(best)
    print(f"\n=== 5. Predicted finishing order — {best['HeldOut']} ===")
    print(tbl.to_string(index=False))

    tbl.to_csv(os.path.join(out_dir, "predictions.csv"), index=False)
    plot_diagnostics(best, os.path.join(out_dir, "diagnostics.png"))
    plot_feature_importance(best, os.path.join(out_dir, "feature_importance.png"))
    print(f"\nSaved predictions.csv, diagnostics.png, feature_importance.png to {out_dir}")


if __name__ == "__main__":
    main()
