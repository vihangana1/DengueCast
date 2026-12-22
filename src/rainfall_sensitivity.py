"""
DengueCast - Stage 7: rainfall sensitivity analysis (the project's main novelty)
--------------------------------------------------------------------------------
Question: if rainfall had been different, how would each model's forecast change -
and do the models AGREE?

Models: Linear Regression, Random Forest, XGBoost and LSTM.
For every validation week (2021-2022):
  1. "Actual-rainfall prediction": the model's forecast with the real rainfall.
  2. Rainfall scenarios: multiply LAGGED rainfall (2 to 8 weeks before, rain_lag2..rain_lag8)
     by 0.70, 0.85, 1.15 and 1.30 (-30%, -15%, +15%, +30%). Everything else is unchanged.
  3. Compare each scenario with the actual-rainfall prediction:
       - change in predicted cases (%)
       - share of weeks where the RISK LEVEL changes
  4. Model agreement: do the models move in the same DIRECTION, and by a similar SIZE?

This is a SENSITIVITY test of the models, not an accuracy test: the scenarios did not
happen, so there is no "correct" answer to compare with. It also does not prove that
rain CAUSES dengue - it shows what each model has learned.

Run from the DengueCast folder (after train_models.py and risk_levels.py):
    python src/rainfall_sensitivity.py
"""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from train_baselines import feats, FEATURES, HORIZONS
from risk_levels import thresholds, to_level
from train_lstm import build_sequences, load_lstm, WEEK_VARS, SEQ_LEN

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"Linear Regression": "linear_regression", "Random Forest": "random_forest", "XGBoost": "xgboost"}
SCENARIOS = {"-30%": 0.70, "-15%": 0.85, "+15%": 1.15, "+30%": 1.30}
LAGGED_RAIN = [f"rain_lag{k}" for k in range(2, 9)]   # rain 2..8 weeks before
COLORS = {"Linear Regression": "#9AA5AB", "Random Forest": "#4CC38A", "XGBoost": "#F2A541", "LSTM": "#7B61FF"}
ALL_MODELS = list(MODELS) + ["LSTM"]
# in the LSTM's 9-week sequence the newest week is position 8, so "k weeks before" = position 8 - k
LSTM_RAIN_POS = [SEQ_LEN - 1 - k for k in range(2, 9)]      # positions 6..0
LSTM_RAIN_VAR = WEEK_VARS.index("rain_mm")


def make_predictors(h, val, seq_X, seq_index):
    """One function per model: f(factor) -> forecasts for the validation rows,
    with lagged rainfall (2-8 weeks before) multiplied by `factor`."""
    preds = {}
    for label, file in MODELS.items():
        model = joblib.load(ROOT / f"models/{file}_{h}.joblib")
        def f(factor, model=model):
            X = val[FEATURES].copy()
            X[LAGGED_RAIN] = X[LAGGED_RAIN] * factor
            return np.clip(model.predict(X), 0, None)
        preds[label] = f
    lstm = load_lstm(h)
    idx = [seq_index[(d, w)] for d, w in zip(val["district"], val["week_start"])]
    def f_lstm(factor):
        X = seq_X[idx].copy()
        X[:, LSTM_RAIN_POS, LSTM_RAIN_VAR] *= factor
        return lstm.predict(X)
    preds["LSTM"] = f_lstm
    return preds


def main():
    th = thresholds()
    rows = []
    seq_X, seq_rows = build_sequences()
    seq_index = {(d, w): i for i, (d, w) in enumerate(zip(seq_rows["district"], seq_rows["week_start"]))}

    for h in HORIZONS:
        train = feats[(feats["split"] == "train") & feats[f"use_{h}"]]
        val = feats[(feats["split"] == "validation") & feats[f"use_{h}"]].copy()
        val = val.merge(th[th["horizon"] == h], on="district", how="left")
        rain_max = train[LAGGED_RAIN].max()          # highest rainfall the models have seen

        for label, predict in make_predictors(h, val, seq_X, seq_index).items():
            base = predict(1.0)                                          # actual-rainfall prediction
            base_level = to_level(pd.Series(base, index=val.index), val)

            for scen, factor in SCENARIOS.items():
                pred = predict(factor)
                level = to_level(pd.Series(pred, index=val.index), val)
                out_of_range = (val[LAGGED_RAIN] * factor > rain_max).any(axis=1)

                rows.append(pd.DataFrame({
                    "horizon": h, "model": label, "scenario": scen,
                    "district": val["district"].values, "week_start": val["week_start"].values,
                    "actual_rain_pred": base, "scenario_pred": pred,
                    "change_cases": pred - base,
                    "change_pct": np.divide(pred - base, base, out=np.zeros_like(base),
                                            where=base > 0) * 100,
                    "level_changed": (level != base_level).values,
                    "level_up": (level > base_level).values,
                    "out_of_range": out_of_range.values,
                }))

    weekly = pd.concat(rows, ignore_index=True)
    weekly.to_csv(ROOT / "results/05_sensitivity_weekly.csv", index=False)

    # ---------- Table 1: average effect per model ----------
    summary = (weekly.groupby(["horizon", "model", "scenario"])
               .agg(mean_change_pct=("change_pct", "mean"),
                    mean_change_cases=("change_cases", "mean"),
                    weeks_level_changed_pct=("level_changed", lambda s: s.mean() * 100),
                    weeks_out_of_range_pct=("out_of_range", lambda s: s.mean() * 100))
               .reset_index())
    summary.round(2).to_csv(ROOT / "results/05_sensitivity_summary.csv", index=False)

    # ---------- Table 2: model agreement ----------
    agree_rows = []
    for (h, scen), g in weekly.groupby(["horizon", "scenario"]):
        wide = g.pivot_table(index=["district", "week_start"], columns="model", values="change_pct")
        signs = np.sign(wide.round(1))                       # -1 down, 0 no change, +1 up
        same_direction = (signs.nunique(axis=1) == 1).mean() * 100
        spread = (wide.max(axis=1) - wide.min(axis=1)).mean()
        agree_rows.append({"horizon": h, "scenario": scen,
                           "weeks_all_models_same_direction_pct": same_direction,
                           "mean_gap_between_models_pct_points": spread})
    agree = pd.DataFrame(agree_rows)
    agree["horizon"] = pd.Categorical(agree["horizon"], list(HORIZONS))
    agree["scenario"] = pd.Categorical(agree["scenario"], list(SCENARIOS))
    agree = agree.sort_values(["horizon", "scenario"])
    agree.round(1).to_csv(ROOT / "results/05_model_agreement.csv", index=False)

    order = list(SCENARIOS)
    for h in HORIZONS:
        s = summary[summary["horizon"] == h]
        print(f"\n=== {h} horizon: average change vs actual-rainfall prediction (%) ===")
        print(s.pivot(index="model", columns="scenario", values="mean_change_pct")[order].round(1).to_string())
        print(f"--- weeks where the risk level changes (%) ---")
        print(s.pivot(index="model", columns="scenario", values="weeks_level_changed_pct")[order].round(1).to_string())
    print("\n=== Model agreement ===")
    print(agree.round(1).to_string(index=False))
    print("\nWeeks with rainfall above the training range (+30% scenario):",
          f"{weekly[weekly['scenario'] == '+30%']['out_of_range'].mean() * 100:.1f}%")

    plot(summary)


def plot(summary: pd.DataFrame):
    x = [-30, -15, 0, 15, 30]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    for ax, h in zip(axes, HORIZONS):
        for label in ALL_MODELS:
            s = summary[(summary["horizon"] == h) & (summary["model"] == label)].set_index("scenario")
            y = [s.loc["-30%", "mean_change_pct"], s.loc["-15%", "mean_change_pct"], 0,
                 s.loc["+15%", "mean_change_pct"], s.loc["+30%", "mean_change_pct"]]
            ax.plot(x, y, marker="o", lw=2.2, color=COLORS[label], label=label)
        ax.axhline(0, color="#0B3945", lw=0.8)
        ax.axvline(0, color="#0B3945", lw=0.8, ls=":")
        ax.set_xticks(x, ["−30%", "−15%", "actual", "+15%", "+30%"])
        ax.set_xlabel("Change in rainfall 2–8 weeks before")
        ax.set_title(f"{h} horizon", fontweight="bold", color="#0B3945")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Average change in predicted cases (%)")
    axes[0].legend(frameon=False)
    fig.suptitle("DengueCast: how each model responds to rainfall changes (validation 2021–2022)",
                 fontweight="bold", color="#0B3945", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(ROOT / "results/05_rainfall_sensitivity.png", dpi=150)
    print("Saved results/05_rainfall_sensitivity.png")


if __name__ == "__main__":
    main()
