"""
DengueCast - Stage 5: tree-based models
---------------------------------------
Adds two stronger models and compares them with Stage 4:

  - Random Forest : many decision trees, each trained on a random sample of the data;
                    the forecast is the AVERAGE of all trees.
  - XGBoost       : trees built one after another; each new tree tries to FIX the
                    mistakes of the trees before it ("boosting").

Same rules as Stage 4: learn on TRAIN (2015-2020), score on VALIDATION (2021-2022).
The TEST period (2023-2025) is still sealed.

Run from the DengueCast folder:
    python src/train_models.py
"""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

# re-use the data, feature list and helpers from Stage 4
from train_baselines import feats, FEATURES, HORIZONS, add_seasonal_baseline, scores

ROOT = Path(__file__).resolve().parents[1]
(ROOT / "models").mkdir(exist_ok=True)
SEED = 42  # fixed random seed -> same results every run (reproducible)


def on_log_scale(model):
    """Train the model on log(1 + cases) and turn its answers back into cases.
    Dengue counts grow in jumps (10 -> 20 -> 40). On the log scale those jumps are even
    steps, so the trees no longer over-react to the huge 2017/2019 outbreaks.
    Chosen because it lowered the validation error for both tree models."""
    return TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1)


def make_models():
    return {
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Random Forest": on_log_scale(RandomForestRegressor(
            n_estimators=500,        # number of trees
            min_samples_leaf=3,      # each leaf needs >= 3 weeks (stops memorising single weeks)
            max_features=0.5,        # each split looks at a random half of the features
            random_state=SEED, n_jobs=-1)),
        "XGBoost": on_log_scale(XGBRegressor(
            n_estimators=400,        # number of trees, added one by one
            learning_rate=0.03,      # how much each new tree is allowed to correct
            max_depth=3,             # small trees -> less overfitting on a small dataset
            subsample=0.8, colsample_bytree=0.8,
            random_state=SEED, n_jobs=-1)),
    }


def main():
    df = add_seasonal_baseline(feats)
    results, all_preds = [], []

    for name, h in HORIZONS.items():
        target, use = f"target_{name}", f"use_{name}"
        train = df[(df["split"] == "train") & df[use]]
        val = df[(df["split"] == "validation") & df[use]].copy()

        val["Persistence baseline"] = val["cases_lag0"] * h
        val["Seasonal baseline"] = val[f"seasonal_{name}"]

        for label, model in make_models().items():
            model.fit(train[FEATURES], train[target])
            val[label] = np.clip(model.predict(val[FEATURES]), 0, None)
            joblib.dump(model, ROOT / f"models/{label.replace(' ', '_').lower()}_{name}.joblib")

        for label in ["Persistence baseline", "Seasonal baseline",
                      "Linear Regression", "Random Forest", "XGBoost"]:
            ok = val[label].notna()
            results.append({"horizon": name, "model": label,
                            **scores(val.loc[ok, target], val.loc[ok, label])})

        val["horizon"] = name
        all_preds.append(val.rename(columns={target: "actual"})[
            ["district", "week_start", "horizon", "actual", "Persistence baseline",
             "Seasonal baseline", "Linear Regression", "Random Forest", "XGBoost"]])

    res = pd.DataFrame(results).round(2)
    res.to_csv(ROOT / "results/03_model_scores_validation.csv", index=False)
    preds = pd.concat(all_preds)
    preds.to_csv(ROOT / "results/03_validation_predictions.csv", index=False)

    print("Validation scores (2021-2022) - lower MAE/RMSE is better, higher R2 is better\n")
    for name in HORIZONS:
        r = res[res["horizon"] == name].drop(columns="horizon").sort_values("MAE")
        print(f"--- {name} horizon (best first) ---")
        print(r.to_string(index=False), "\n")

    plot(preds)


def plot(preds: pd.DataFrame):
    p = preds[preds["horizon"] == "4w"]
    fig, axes = plt.subplots(3, 1, figsize=(12, 8.5), sharex=True)
    for ax, district in zip(axes, ["Galle", "Matara", "Hambantota"]):
        d = p[p["district"] == district]
        ax.plot(d["week_start"], d["actual"], color="#0B3945", lw=2.4, label="Actual")
        ax.plot(d["week_start"], d["Linear Regression"], color="#BBBBBB", lw=1.2, label="Linear Regression")
        ax.plot(d["week_start"], d["Random Forest"], color="#4CC38A", lw=1.6, label="Random Forest")
        ax.plot(d["week_start"], d["XGBoost"], color="#F2A541", lw=1.8, label="XGBoost")
        ax.set_title(district, loc="left", fontweight="bold", color="#0B3945")
        ax.set_ylabel("Cases in next 4 weeks")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False, ncol=4, loc="upper left")
    fig.suptitle("DengueCast: 4-week forecasts by model (validation 2021–2022)",
                 fontweight="bold", color="#0B3945", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(ROOT / "results/03_validation_4w_models.png", dpi=150)
    print("Saved results/03_validation_4w_models.png")


if __name__ == "__main__":
    main()
