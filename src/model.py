"""Model definitions and training/evaluation logic.

Exports:
- `HAS_LGBM`             — True if LightGBM is importable on this machine.
- `make_model(name)`     — fresh untrained estimator (Ridge / RF / LightGBM).
- `leave_one_race_out`   — train on N-1 races, evaluate on the held-out race.
                           Returns one fold-result dict per held-out event.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error

from .feature_engineering import build_xy

try:
    import lightgbm as lgb
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False


def make_model(name: str):
    """Return a fresh untrained estimator. Names: 'ridge', 'rf', 'lgbm'."""
    if name == "ridge":
        return Ridge(alpha=1.0)
    if name == "rf":
        return RandomForestRegressor(
            n_estimators=300, max_depth=14, min_samples_leaf=3,
            n_jobs=-1, random_state=42,
        )
    if name == "lgbm":
        if not HAS_LGBM:
            raise ImportError("lightgbm not installed — `pip install lightgbm`")
        return lgb.LGBMRegressor(
            n_estimators=600, learning_rate=0.05, num_leaves=63,
            min_child_samples=20, subsample=0.9, colsample_bytree=0.9,
            random_state=42, verbose=-1,
        )
    raise ValueError(name)


def leave_one_race_out(df: pd.DataFrame, model_name: str = "rf") -> List[Dict[str, Any]]:
    """Train on all-but-one race, test on the held-out race. Repeat for each."""
    events = sorted(df["Event"].unique())
    rows: List[Dict[str, Any]] = []
    for held_out in events:
        train_df = df[df["Event"] != held_out]
        test_df = df[df["Event"] == held_out]
        if len(train_df) < 100 or len(test_df) < 50:
            continue

        X_tr, y_tr, enc, feat_names = build_xy(train_df)
        X_te, y_te, _, _ = build_xy(test_df, encoder=enc)

        model = make_model(model_name)
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)

        mae = mean_absolute_error(y_te, pred)
        rmse = float(np.sqrt(mean_squared_error(y_te, pred)))

        # Rank correlation: predicted average pace per driver vs. actual finish
        test_eval = test_df.dropna(subset=["Sector1Sec", "Sector2Sec"]).copy()
        test_eval["Pred"] = pred
        per_driver = test_eval.groupby("Driver").agg(
            PredPace=("Pred", "mean"),
            FinishPos=("FinishPos", "first"),
        ).dropna()
        if len(per_driver) >= 5:
            rho, _ = spearmanr(per_driver["PredPace"], per_driver["FinishPos"])
        else:
            rho = np.nan

        rows.append({
            "HeldOut": held_out, "MAE": mae, "RMSE": rmse, "RankRho": rho,
            "model": model, "encoder": enc, "feat_names": feat_names,
            "test_df": test_eval,
        })
        print(f"  {held_out:>20s}  MAE={mae:5.3f}s  RMSE={rmse:5.3f}s  rho={rho:+.2f}")
    return rows
