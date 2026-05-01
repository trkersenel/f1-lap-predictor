"""Feature engineering for per-lap data.

Cleans junk laps (in/out laps, SC/VSC, > 107% slow laps), adds rolling
pace and tyre/track-evolution features, then builds X/y matrices with
one-hot-encoded categoricals for sklearn-style models.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder


# --- Feature lists (also used by model.py for diagnostics) ---
FEATURES_NUM = [
    "LapNumber", "Stint", "TyreLife", "Position", "LapFrac",
    "AirTemp", "TrackTemp", "Humidity", "WindSpeed", "Rainfall",
    "RollingPace3", "Sector1Sec", "Sector2Sec",  # leave Sector3 out (often = LapTime - S1 - S2)
]
FEATURES_CAT = ["Compound", "Team", "Driver", "Event"]
TARGET = "LapTimeSec"


def clean_and_engineer(laps: pd.DataFrame) -> pd.DataFrame:
    """Filter junk laps and build the feature set."""
    df = laps.copy()

    # Drop rows without a lap time (DNF lap, etc.)
    df = df.dropna(subset=["LapTimeSec"])

    # Remove in/out laps and pit laps — they don't reflect pure pace
    if "PitInTime" in df.columns:
        df = df[df["PitInTime"].isna() & df["PitOutTime"].isna()]

    # Track-status filter: keep only green-flag laps. TrackStatus '1' = clear.
    if "TrackStatus" in df.columns:
        df = df[df["TrackStatus"].astype(str).str.fullmatch("1")]

    # 107%-of-fastest filter per event — kills SC/VSC slow laps
    df["EventFastest"] = df.groupby("Event")["LapTimeSec"].transform("min")
    df = df[df["LapTimeSec"] <= df["EventFastest"] * 1.07]

    # Numeric-cast common fields (FastF1 sometimes returns objects)
    for col in ["LapNumber", "Stint", "TyreLife", "Position", "Grid", "FinishPos"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Rolling pace: mean of previous 3 laps for the same driver in the same event
    df = df.sort_values(["Event", "Driver", "LapNumber"])
    df["RollingPace3"] = (
        df.groupby(["Event", "Driver"])["LapTimeSec"]
          .transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    )

    # Tyre degradation proxy: laps since stint start (== TyreLife when present)
    df["TyreLife"] = df["TyreLife"].fillna(0)

    # Track-evolution proxy: lap number normalized within event
    df["LapFrac"] = df["LapNumber"] / df.groupby("Event")["LapNumber"].transform("max")

    # Fill weather gaps (some sessions have spotty weather frames)
    for col in ["AirTemp", "TrackTemp", "Humidity", "WindSpeed", "Rainfall"]:
        if col in df.columns:
            df[col] = df[col].astype(float).fillna(df[col].astype(float).median())
        else:
            df[col] = 0.0

    # Compound: keep as categorical, will one-hot later
    df["Compound"] = df["Compound"].fillna("UNKNOWN").astype(str)

    # Drop rows missing critical features
    df = df.dropna(subset=["LapNumber", "Stint", "RollingPace3"])

    return df.reset_index(drop=True)


def build_xy(df: pd.DataFrame, encoder: OneHotEncoder | None = None
             ) -> Tuple[np.ndarray, np.ndarray, OneHotEncoder, List[str]]:
    """Return X, y, fitted encoder, and feature-name list.

    Pass an existing fitted `encoder` when transforming a held-out test set
    so the categorical column layout matches the training matrix.
    """
    df = df.copy()
    # FastF1 calls the team field "Team" on laps but "TeamName" on results — unify
    if "Team" not in df.columns and "TeamName" in df.columns:
        df["Team"] = df["TeamName"]
    df["Team"] = df["Team"].fillna("UNK").astype(str)
    df["Driver"] = df["Driver"].fillna("UNK").astype(str)

    # Drop sector NaNs (some laps don't record all sectors)
    df = df.dropna(subset=["Sector1Sec", "Sector2Sec"])

    X_num = df[FEATURES_NUM].to_numpy(dtype=float)
    cat_df = df[FEATURES_CAT]

    if encoder is None:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        X_cat = encoder.fit_transform(cat_df)
    else:
        X_cat = encoder.transform(cat_df)

    X = np.hstack([X_num, X_cat])
    y = df[TARGET].to_numpy(dtype=float)
    feat_names = FEATURES_NUM + list(encoder.get_feature_names_out(FEATURES_CAT))
    return X, y, encoder, feat_names
