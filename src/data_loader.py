"""Data loading utilities.

Wraps FastF1 session loading with caching. Returns per-lap DataFrames
joined with weather data and session results. Nothing in this module
modifies or models the data — that lives in feature_engineering / model.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List

import fastf1
import pandas as pd

# Cache FastF1 data under <project_root>/fastf1_cache so repeated runs
# don't re-download tens of MB per session.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = str(_PROJECT_ROOT / "fastf1_cache")
os.makedirs(CACHE_DIR, exist_ok=True)
fastf1.Cache.enable_cache(CACHE_DIR)


@dataclass
class RaceSpec:
    """Identifier for a FastF1 session."""
    year: int
    gp: str  # e.g. "Monza", "Bahrain", "Silverstone"
    session: str = "R"  # "R" = race, "Q" = quali, "FP1/2/3"


def load_race(spec: RaceSpec) -> pd.DataFrame:
    """Load a single race session and return a per-lap DataFrame with weather joined."""
    session = fastf1.get_session(spec.year, spec.gp, spec.session)
    session.load(laps=True, telemetry=False, weather=True, messages=False)

    laps = session.laps.copy()
    if laps.empty:
        return pd.DataFrame()

    # --- core lap features ---
    laps["LapTimeSec"] = laps["LapTime"].dt.total_seconds()
    laps["Sector1Sec"] = laps["Sector1Time"].dt.total_seconds()
    laps["Sector2Sec"] = laps["Sector2Time"].dt.total_seconds()
    laps["Sector3Sec"] = laps["Sector3Time"].dt.total_seconds()

    # --- attach weather to each lap by nearest timestamp ---
    weather = session.weather_data.copy()
    if not weather.empty:
        # Use lap end time (LapStartTime + LapTime) for nearest-merge alignment
        laps_sorted = laps.sort_values("LapStartTime").reset_index(drop=True)
        weather_sorted = weather.sort_values("Time").reset_index(drop=True)
        merged = pd.merge_asof(
            laps_sorted,
            weather_sorted[["Time", "AirTemp", "TrackTemp", "Humidity", "WindSpeed", "Rainfall"]],
            left_on="LapStartTime",
            right_on="Time",
            direction="nearest",
        )
        laps = merged

    # --- attach finishing position from session results ---
    results = session.results[["Abbreviation", "Position", "GridPosition", "TeamName"]].rename(
        columns={"Abbreviation": "Driver", "Position": "FinishPos", "GridPosition": "Grid"}
    )
    laps = laps.merge(results, on="Driver", how="left")

    laps["Event"] = f"{spec.year}_{spec.gp}"
    laps["Year"] = spec.year
    laps["GP"] = spec.gp
    return laps


def load_many_races(specs: List[RaceSpec]) -> pd.DataFrame:
    """Load several races and concatenate. Skips ones FastF1 can't fetch."""
    frames = []
    for s in specs:
        try:
            print(f"Loading {s.year} {s.gp} {s.session}...")
            df = load_race(s)
            if not df.empty:
                frames.append(df)
        except Exception as e:
            print(f"  skipped {s.year} {s.gp}: {e}")
    if not frames:
        raise RuntimeError("No races loaded — check internet connection / FastF1 availability.")
    return pd.concat(frames, ignore_index=True)
