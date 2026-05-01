# F1 Lap Time Predictor

Predicts lap times — and derives finishing order — for Formula 1 races using the
[FastF1](https://docs.fastf1.dev/) API and tree-based regression models. Trains
on multiple races, validates with leave-one-race-out cross-validation, and
outputs per-driver predicted average pace alongside diagnostic plots.

## Features

- Pulls race laps, weather, and session results from FastF1 (with disk caching)
- Cleans junk laps (in/out laps, SC/VSC, > 107 % off the fastest lap)
- Engineers per-lap features: tyre life, stint, rolling pace, sector deltas,
  weather, and track-evolution proxy
- Trains Random Forest baseline plus LightGBM (optional)
- Leave-one-race-out validation — no data leakage between training and held-out race
- Reports MAE, RMSE, and Spearman rank correlation between predicted pace and
  actual finishing order
- Saves predictions table (CSV) and two diagnostic plots (PNG)

## Project structure

```
f1-lap-predictor/
├── main.py                     # Pipeline entrypoint
├── requirements.txt
├── README.md
└── src/
    ├── __init__.py
    ├── data_loader.py          # FastF1 fetching + caching
    ├── feature_engineering.py  # Lap cleaning + feature creation
    ├── model.py                # Model definitions + leave-one-race-out training
    └── predict.py              # Prediction tables + diagnostic plots
```

## Installation

Requires Python 3.10+.

```bash
git clone <your-repo-url>
cd f1-lap-predictor
pip install -r requirements.txt
```

LightGBM is optional — the pipeline runs the Random Forest model regardless and
skips LightGBM if it isn't installed.

## Usage

From the project root:

```bash
python main.py
```

The first run downloads each FastF1 session (~10–50 MB per race) into
`fastf1_cache/`. Subsequent runs use the cache and complete in seconds.

To predict different races, edit the `races` list in `main.py`:

```python
races = [
    RaceSpec(2023, "Bahrain"),
    RaceSpec(2023, "Monza"),
    RaceSpec(2024, "Silverstone"),
    # ...
]
```

## How it works

1. **Data loading** (`data_loader.py`) — fetches one FastF1 session per race,
   joins per-lap weather data via nearest-timestamp merge, and attaches
   finishing positions from session results.
2. **Feature engineering** (`feature_engineering.py`) — filters non-racing laps,
   builds rolling 3-lap pace, normalised lap fraction, and one-hot encodes
   compound / team / driver / event categoricals.
3. **Modelling** (`model.py`) — trains Ridge / Random Forest / LightGBM on
   N − 1 races and evaluates on the held-out race, repeated for every race
   in the dataset.
4. **Output** (`predict.py`) — aggregates predictions to per-driver average
   pace, ranks drivers, and renders predicted-vs-actual + residual plots.

## Outputs

After a successful run the project root contains:

| File                       | Description                                       |
| -------------------------- | ------------------------------------------------- |
| `predictions.csv`          | Per-driver predicted average lap time + ranking   |
| `diagnostics.png`          | Predicted-vs-actual scatter + residuals by driver |
| `feature_importance.png`   | Top-20 feature importances (RF / LightGBM)        |
| `fastf1_cache/`            | Cached FastF1 session data                        |

## Metrics

Lap-time MAE typically lands at **0.3–0.6 s** on green-flag laps with the
default feature set. Rank correlation (Spearman ρ) between predicted pace and
actual finishing order usually sits in the **0.5–0.8** range — the gap to
perfect ranking comes from race-day events (safety cars, strategy gambles,
DNFs) that the model can't see from pre-race-style features alone.

## Notes

- Random seeds are fixed so re-runs are reproducible.
- The cache directory lives next to `main.py` and can grow to several hundred
  megabytes if you load full seasons. Delete `fastf1_cache/` to reset.
- FastF1 occasionally fails to fetch a session (network or upstream issues);
  failed loads are skipped with a warning rather than aborting the pipeline.

<<img width="1820" height="700" alt="diagnostics" src="https://github.com/user-attachments/assets/cdcf593b-a993-46ee-9aa1-15b67951c925" />

<img width="1120" height="840" alt="image" src="https://github.com/user-attachments/assets/8f19dfab-eb5e-4a24-a3ea-b0b463107426" />




## License

MIT
