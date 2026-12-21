"""
DengueCast - Stage 4: first models
----------------------------------
Three simple ways to forecast, for each horizon (1, 4, 12 weeks):

  1. Persistence baseline : "the next weeks will look like this week"
                            prediction = cases this week x number of weeks
  2. Seasonal baseline    : "the same weeks last year"
                            prediction = cases in the same future weeks, one year (52 weeks) earlier
  3. Linear Regression    : the first ML model, trained on the 23 features + district

Models learn from the TRAIN period (2015-2020) and are scored on VALIDATION (2021-2022).
The TEST period (2023-2025) is NOT touched here - it is kept for the final evaluation,
like a sealed exam paper.

Run from the DengueCast folder:
    python src/train_baselines.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
feats = pd.read_csv(ROOT / "data/processed/features.csv", parse_dates=["week_start"])
weekly = pd.read_csv(ROOT / "data/processed/weekly_dataset.csv", parse_dates=["week_start"])
(ROOT / "results").mkdir(exist_ok=True)

HORIZONS = {"1w": 1, "4w": 4, "12w": 12}
FEATURES = (["cases_lag0", "cases_lag1", "cases_lag2", "cases_lag3", "cases_mean_4w"]
            + [f"rain_lag{k}" for k in range(9)]
            + ["rainy_days_4w", "max_daily_rain_4w", "temp_mean_4w", "humidity_mean_4w",
               "season_sin", "season_cos"])

# district as numbers the model can use (one column per district: 1 = yes, 0 = no)
feats = pd.get_dummies(feats, columns=["district"], prefix="is", dtype=int).assign(district=feats["district"])
FEATURES += ["is_Galle", "is_Hambantota", "is_Matara"]


def add_seasonal_baseline(df: pd.DataFrame) -> pd.DataFrame:
    """Cases in the same future weeks one year earlier (52 weeks back)."""
    out = []
    for district, w in weekly.groupby("district"):
        w = w.sort_values("week_start").reset_index(drop=True)
        cols = {"district": district, "week_start": w["week_start"]}
        for name, h in HORIZONS.items():
            future = w["cases"][::-1].rolling(h).sum()[::-1].shift(-1)   # weeks t+1..t+h
            cols[f"seasonal_{name}"] = future.shift(52)                  # ...one year earlier
        out.append(pd.DataFrame(cols))
    return df.merge(pd.concat(out), on=["district", "week_start"], how="left")


def scores(y_true, y_pred) -> dict:
    return {"MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "R2": r2_score(y_true, y_pred)}


def main():
    df = add_seasonal_baseline(feats)
    results, val_predictions = [], []

    for name, h in HORIZONS.items():
        target, use = f"target_{name}", f"use_{name}"
        train = df[(df["split"] == "train") & df[use]]
        val = df[(df["split"] == "validation") & df[use]].copy()

        # 1. persistence
        val["pred_persistence"] = val["cases_lag0"] * h
        # 2. seasonal
        val["pred_seasonal"] = val[f"seasonal_{name}"]
        # 3. linear regression (features are scaled first so no feature dominates by size)
        model = make_pipeline(StandardScaler(), LinearRegression())
        model.fit(train[FEATURES], train[target])
        val["pred_linear"] = np.clip(model.predict(val[FEATURES]), 0, None)  # no negative cases

        for label, col in [("Persistence baseline", "pred_persistence"),
                           ("Seasonal baseline", "pred_seasonal"),
                           ("Linear Regression", "pred_linear")]:
            ok = val[col].notna()
            results.append({"horizon": name, "model": label, **scores(val.loc[ok, target], val.loc[ok, col])})

        val["horizon"] = name
        val_predictions.append(val[["district", "week_start", "horizon", target,
                                    "pred_persistence", "pred_seasonal", "pred_linear"]]
                               .rename(columns={target: "actual"}))

    res = pd.DataFrame(results).round(2)
    res.to_csv(ROOT / "results/02_baseline_scores_validation.csv", index=False)
    preds = pd.concat(val_predictions)
    preds.to_csv(ROOT / "results/02_validation_predictions.csv", index=False)

    print("Validation scores (2021-2022)  - lower MAE/RMSE is better, higher R2 is better\n")
    for name in HORIZONS:
        print(f"--- {name} horizon ---")
        print(res[res["horizon"] == name].drop(columns="horizon").to_string(index=False), "\n")

    plot(preds)


def plot(preds: pd.DataFrame):
    p = preds[preds["horizon"] == "4w"]
    fig, axes = plt.subplots(3, 1, figsize=(12, 8.5), sharex=True)
    for ax, district in zip(axes, ["Galle", "Matara", "Hambantota"]):
        d = p[p["district"] == district]
        ax.plot(d["week_start"], d["actual"], color="#0B3945", lw=2.2, label="Actual")
        ax.plot(d["week_start"], d["pred_linear"], color="#F2A541", lw=1.8, label="Linear Regression")
        ax.plot(d["week_start"], d["pred_seasonal"], color="#5EC2D6", lw=1.4, ls="--", label="Seasonal baseline")
        ax.set_title(district, loc="left", fontweight="bold", color="#0B3945")
        ax.set_ylabel("Cases in next 4 weeks")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False, ncol=3, loc="upper left")
    fig.suptitle("DengueCast: 4-week forecasts vs actual cases (validation 2021–2022)",
                 fontweight="bold", color="#0B3945", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(ROOT / "results/02_validation_4w.png", dpi=150)
    print("Saved results/02_validation_4w.png")


if __name__ == "__main__":
    main()
