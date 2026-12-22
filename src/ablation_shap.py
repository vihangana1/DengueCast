"""
DengueCast - Stage 7b: ablation test + SHAP explanations
--------------------------------------------------------
Why did Random Forest and XGBoost hardly react to rainfall changes in Stage 7?
Two ways to check:

1. ABLATION - train each model three times with different inputs:
     cases only   : past dengue cases (+ season and district)
     weather only : rainfall, rainy days, heaviest rain day, temperature, humidity (+ season and district)
     combined     : everything (the normal models)
   If "cases only" is about as good as "combined", rainfall adds little new information.

2. SHAP - for every forecast, SHAP splits the prediction into a contribution from each
   feature. Averaging the size of those contributions shows which features each model
   relies on most. We also add them up per GROUP (past cases / rainfall / temp+humidity /
   season+district) to compare the models.

Run from the DengueCast folder (after train_models.py):
    python src/ablation_shap.py
"""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from train_baselines import feats, FEATURES, HORIZONS, scores
from train_models import make_models

ROOT = Path(__file__).resolve().parents[1]

CASES = ["cases_lag0", "cases_lag1", "cases_lag2", "cases_lag3", "cases_mean_4w"]
RAIN = [f"rain_lag{k}" for k in range(9)] + ["rainy_days_4w", "max_daily_rain_4w"]
CLIMATE = ["temp_mean_4w", "humidity_mean_4w"]
CONTEXT = ["season_sin", "season_cos", "is_Galle", "is_Hambantota", "is_Matara"]

FEATURE_SETS = {
    "cases only": CASES + CONTEXT,
    "weather only": RAIN + CLIMATE + CONTEXT,
    "combined": FEATURES,
}
GROUPS = {"Past cases": CASES, "Rainfall": RAIN, "Temp + humidity": CLIMATE, "Season + district": CONTEXT}
GROUP_COLORS = {"Past cases": "#0B3945", "Rainfall": "#5EC2D6", "Temp + humidity": "#F2A541",
                "Season + district": "#C9D3D6"}


# ------------------------------------------------------------------ ablation ----
def ablation() -> pd.DataFrame:
    rows = []
    for h in HORIZONS:
        target, use = f"target_{h}", f"use_{h}"
        train = feats[(feats["split"] == "train") & feats[use]]
        val = feats[(feats["split"] == "validation") & feats[use]]
        for set_name, cols in FEATURE_SETS.items():
            for label, model in make_models().items():
                model.fit(train[cols], train[target])
                pred = np.clip(model.predict(val[cols]), 0, None)
                rows.append({"horizon": h, "model": label, "inputs": set_name,
                             **scores(val[target], pred)})
    res = pd.DataFrame(rows)
    res.round(2).to_csv(ROOT / "results/06_ablation_validation.csv", index=False)
    print("Ablation - validation MAE (lower is better)\n")
    for h in HORIZONS:
        t = res[res["horizon"] == h].pivot(index="model", columns="inputs", values="MAE")
        print(f"--- {h} horizon ---")
        print(t[list(FEATURE_SETS)].round(1).to_string(), "\n")
    return res


# ---------------------------------------------------------------------- SHAP ----
def shap_values(label: str, file: str, h: str, X: pd.DataFrame) -> np.ndarray:
    model = joblib.load(ROOT / f"models/{file}_{h}.joblib")
    if label == "Linear Regression":
        scaler, lr = model.named_steps["standardscaler"], model.named_steps["linearregression"]
        Xs = scaler.transform(X)
        masker = shap.maskers.Independent(Xs, max_samples=len(Xs))  # use all weeks as background
        return shap.LinearExplainer(lr, masker).shap_values(Xs)
    tree = model.regressor_                      # the tree model inside the log-scale wrapper
    return shap.TreeExplainer(tree).shap_values(X)


def shap_analysis():
    models = {"Linear Regression": "linear_regression", "Random Forest": "random_forest", "XGBoost": "xgboost"}
    h = "4w"
    X = feats[(feats["split"] == "validation") & feats[f"use_{h}"]][FEATURES]

    shares, importance = {}, {}
    for label, file in models.items():
        sv = np.abs(shap_values(label, file, h, X)).mean(axis=0)
        imp = pd.Series(sv, index=FEATURES)
        importance[label] = imp
        shares[label] = {g: imp[cols].sum() / imp.sum() * 100 for g, cols in GROUPS.items()}

    share_df = pd.DataFrame(shares).T
    share_df.round(1).to_csv(ROOT / "results/06_shap_group_shares_4w.csv")
    print("SHAP - share of each feature group in the 4-week forecasts (%)")
    print(share_df.round(1).to_string(), "\n")
    print("Top 8 features for Random Forest (4w):")
    print(importance["Random Forest"].sort_values(ascending=False).head(8).round(3).to_string())

    # ---- chart: group shares (left) + top features of Random Forest (right) ----
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1.1, 1]})
    left = np.zeros(len(share_df))
    for g in GROUPS:
        a1.barh(share_df.index, share_df[g], left=left, color=GROUP_COLORS[g], label=g)
        for i, v in enumerate(share_df[g]):
            if v >= 6:
                a1.text(left[i] + v / 2, i, f"{v:.0f}%", ha="center", va="center", fontsize=10,
                        color="white" if g in ("Past cases",) else "#0B3945")
        left += share_df[g].values
    a1.set_xlim(0, 100)
    a1.set_xlabel("Share of total SHAP importance (%)")
    a1.set_title("What each model relies on (4-week forecasts)", fontweight="bold", color="#0B3945", loc="left")
    a1.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=9)
    a1.invert_yaxis()
    a1.spines[["top", "right"]].set_visible(False)

    top = importance["Random Forest"].sort_values().tail(10)
    colors = [next(GROUP_COLORS[g] for g, cols in GROUPS.items() if f in cols) for f in top.index]
    a2.barh(top.index, top.values, color=colors)
    a2.set_xlabel("Mean |SHAP value| (log scale of cases)")
    a2.set_title("Random Forest: top 10 features", fontweight="bold", color="#0B3945", loc="left")
    a2.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(ROOT / "results/06_shap_importance_4w.png", dpi=150)
    print("\nSaved results/06_shap_importance_4w.png")


if __name__ == "__main__":
    ablation()
    shap_analysis()
