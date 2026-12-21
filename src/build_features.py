"""
DengueCast - Stage 3: build features and targets
------------------------------------------------
Idea: we stand at the END of week t and look into the future.

  FEATURES (what we already know at week t)        TARGETS (what we want to predict)
  - cases this week and the last 3 weeks           - target_1w : cases in week t+1
  - average cases over the last 4 weeks            - target_4w : total cases weeks t+1 .. t+4
  - rainfall this week and 1..8 weeks ago          - target_12w: total cases weeks t+1 .. t+12
  - rainy days / heaviest rain day (last 4 weeks)
  - temperature, humidity (last 4 weeks average)
  - time of year (season)
  - district

Rows are removed when:
  - a reporting gap (fake zeros) is inside the past window or the target window
  - the target window crosses into the next split (train -> validation -> test),
    so no future data leaks into training ("purging")

Run from the DengueCast folder:
    python src/build_features.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
data = pd.read_csv(ROOT / "data/processed/weekly_dataset.csv", parse_dates=["week_start", "week_end"])

HORIZONS = {"1w": 1, "4w": 4, "12w": 12}
RAIN_LAGS = range(0, 9)          # rain this week (lag 0) up to 8 weeks ago
SPLITS = [("train", "2015-01-01", "2020-12-31"),
          ("validation", "2021-01-01", "2022-12-31"),
          ("test", "2023-01-01", "2025-12-31")]


def which_split(date: pd.Timestamp) -> str:
    for name, start, end in SPLITS:
        if pd.Timestamp(start) <= date <= pd.Timestamp(end):
            return name
    return "none"


def build_one_district(d: pd.DataFrame) -> pd.DataFrame:
    d = d.sort_values("week_start").reset_index(drop=True).copy()
    f = d[["district", "year", "week", "week_start", "week_end", "cases"]].copy()

    # ---------- FEATURES: past dengue cases ----------
    f["cases_lag0"] = d["cases"]                       # this week
    for k in [1, 2, 3]:
        f[f"cases_lag{k}"] = d["cases"].shift(k)       # k weeks ago
    f["cases_mean_4w"] = d["cases"].rolling(4).mean()  # average of the last 4 weeks

    # ---------- FEATURES: past rainfall ----------
    for k in RAIN_LAGS:
        f[f"rain_lag{k}"] = d["rain_mm"].shift(k)      # rain k weeks ago
    f["rainy_days_4w"] = d["rainy_days"].rolling(4).sum()
    f["max_daily_rain_4w"] = d["max_daily_rain_mm"].rolling(4).max()

    # ---------- FEATURES: temperature and humidity ----------
    f["temp_mean_4w"] = d["temp_c"].rolling(4).mean()
    f["humidity_mean_4w"] = d["humidity_pct"].rolling(4).mean()

    # ---------- FEATURES: season (week of year as a circle) ----------
    angle = 2 * np.pi * d["week_start"].dt.isocalendar().week.astype(int) / 52
    f["season_sin"] = np.sin(angle)
    f["season_cos"] = np.cos(angle)

    # ---------- reporting gaps in the PAST window (last 4 weeks) ----------
    gap = d["reporting_gap"].astype(int)
    f["gap_in_past"] = gap.rolling(4).max().fillna(1).astype(bool)

    # ---------- TARGETS (future) + which rows are usable ----------
    f["split"] = f["week_start"].apply(which_split)
    for name, h in HORIZONS.items():
        future_sum = d["cases"][::-1].rolling(h).sum()[::-1].shift(-1)   # sum of weeks t+1 .. t+h
        f[f"target_{name}"] = future_sum
        gap_in_future = gap[::-1].rolling(h).max()[::-1].shift(-1).fillna(1).astype(bool)
        target_end = d["week_start"].shift(-h)                            # start date of week t+h
        same_split = target_end.apply(lambda x: which_split(x) if pd.notna(x) else "none") == f["split"]
        f[f"use_{name}"] = f[f"target_{name}"].notna() & same_split & ~gap_in_future & ~f["gap_in_past"]

    return f


def main():
    feats = pd.concat([build_one_district(g) for _, g in data.groupby("district")], ignore_index=True)

    # rows with missing lag values (the first 8 weeks of each district) cannot be used
    lag_cols = [c for c in feats.columns if "lag" in c or c.endswith("_4w")]
    complete = feats[lag_cols].notna().all(axis=1)
    for name in HORIZONS:
        feats[f"use_{name}"] &= complete

    out = ROOT / "data/processed/features.csv"
    num = feats.select_dtypes("number").columns
    feats[num] = feats[num].round(3)
    feats.to_csv(out, index=False)

    print("Usable rows per horizon and split:")
    table = pd.DataFrame({name: feats[feats[f"use_{name}"]].groupby("split").size() for name in HORIZONS})
    print(table.reindex(["train", "validation", "test"]), "\n")
    print("Number of feature columns:", len(lag_cols) + 3)
    print(f"Saved {len(feats)} rows -> {out}")


if __name__ == "__main__":
    main()
