"""
DengueCast - Stage 8: FINAL TEST (2023-2025)
--------------------------------------------
The sealed exam. Every choice (features, models, settings, log scale, risk thresholds,
rainfall scenarios) was fixed using the validation years. Nothing is changed after this.

  1. Re-train every model on 2015-2022 (train + validation = more data).
       - rows whose future window would reach into 2023 are removed (no leakage)
       - LSTM: learns from 2015-2021, early-stops on 2022 (same method as before)
  2. Score all models on 2023-2025 (MAE, RMSE, R2).
  3. Risk levels on 2023-2025, using the SAME thresholds as before (training years 2015-2020).
  4. Rainfall sensitivity + model agreement on 2023-2025 with the final models.

Run ONCE from the DengueCast folder (after all earlier scripts):
    python src/final_test.py
"""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

from train_baselines import feats, FEATURES, HORIZONS, add_seasonal_baseline, scores
from train_models import make_models
from train_lstm import build_sequences, train_one, LSTMEnsemble, save_lstm, WEEK_VARS, SEQ_LEN
from risk_levels import thresholds, to_level, LEVELS

ROOT = Path(__file__).resolve().parents[1]
(ROOT / "models/final").mkdir(parents=True, exist_ok=True)
TRAIN_END = pd.Timestamp("2022-12-31")
ML_MODELS = ["Linear Regression", "Random Forest", "XGBoost", "LSTM"]
ALL_MODELS = ["Persistence baseline", "Seasonal baseline"] + ML_MODELS
SCENARIOS = {"-30%": 0.70, "-15%": 0.85, "+15%": 1.15, "+30%": 1.30}
LAGGED_RAIN = [f"rain_lag{k}" for k in range(2, 9)]
LSTM_RAIN_POS = [SEQ_LEN - 1 - k for k in range(2, 9)]
LSTM_RAIN_VAR = WEEK_VARS.index("rain_mm")
COLORS = {"Linear Regression": "#9AA5AB", "Random Forest": "#4CC38A", "XGBoost": "#F2A541", "LSTM": "#7B61FF"}


def final_training_rows(df: pd.DataFrame, h: str, n: int) -> pd.Series:
    """Rows usable for training the final models: 2015-2022, complete features, no reporting
    gap in the past or future window, and the whole future window ends by 2022-12-31."""
    weekly = pd.read_csv(ROOT / "data/processed/weekly_dataset.csv", parse_dates=["week_start"])
    ok = []
    for district, w in weekly.groupby("district"):
        w = w.sort_values("week_start").reset_index(drop=True)
        gap = w["reporting_gap"].astype(int)
        gap_future = gap[::-1].rolling(n).max()[::-1].shift(-1).fillna(1).astype(bool)
        target_end = w["week_start"].shift(-n)
        ok.append(pd.DataFrame({"district": district, "week_start": w["week_start"],
                                "future_ok": (~gap_future) & (target_end <= TRAIN_END)}))
    ok = df[["district", "week_start"]].merge(pd.concat(ok), on=["district", "week_start"], how="left")
    lag_cols = [c for c in FEATURES if "lag" in c or c.endswith("_4w")]
    return (df["split"].isin(["train", "validation"]).values & ok["future_ok"].fillna(False).values
            & df[lag_cols].notna().all(axis=1).values & ~df["gap_in_past"].values
            & df[f"target_{h}"].notna().values)


def main():
    df = add_seasonal_baseline(feats)
    seq_X, seq_rows = build_sequences()
    seq_index = {(d, w): i for i, (d, w) in enumerate(zip(seq_rows["district"], seq_rows["week_start"]))}
    th = thresholds()

    score_rows, risk_rows, sens_rows, pred_frames, matrices = [], [], [], [], {}

    for h, n in HORIZONS.items():
        target = f"target_{h}"
        fit = final_training_rows(df, h, n)
        test = df[(df["split"] == "test") & df[f"use_{h}"]].copy().reset_index(drop=True)
        test = test.merge(th[th["horizon"] == h], on="district", how="left")
        print(f"{h}: final training on {fit.sum()} rows (2015-2022), testing on {len(test)} rows (2023-2025)")

        # ---------- 1. re-train ----------
        predictors = {}
        for label, model in make_models().items():
            model.fit(df.loc[fit, FEATURES], df.loc[fit, target])
            joblib.dump(model, ROOT / f"models/final/{label.replace(' ', '_').lower()}_{h}.joblib")
            def f(factor, model=model):
                X = test[FEATURES].copy()
                X[LAGGED_RAIN] = X[LAGGED_RAIN] * factor
                return np.clip(model.predict(X), 0, None)
            predictors[label] = f

        # LSTM: same recipe as train_lstm.py, shifted one period later
        fit_keys = df.loc[fit, ["district", "week_start", target]]
        idx_fit = [seq_index[(d, w)] for d, w in zip(fit_keys["district"], fit_keys["week_start"])]
        years = fit_keys["week_start"].dt.year.values
        Xf, yf = seq_X[idx_fit], np.log1p(fit_keys[target].to_numpy(dtype=np.float32))
        fm, sm = years <= 2021, years == 2022
        mean = Xf[fm].reshape(-1, Xf.shape[2]).mean(axis=0)
        std = Xf[fm].reshape(-1, Xf.shape[2]).std(axis=0) + 1e-6
        y_mean, y_std = yf[fm].mean(), yf[fm].std()
        Xs = ((Xf - mean) / std).astype(np.float32)
        ys = ((yf - y_mean) / y_std).astype(np.float32)
        nets = [train_one(Xs[fm], ys[fm], Xs[sm], ys[sm], s) for s in (42, 7, 2024)]
        lstm = LSTMEnsemble(mean, std, y_mean, y_std, nets)
        torch_path_h = f"final_{h}"
        save_lstm(lstm, torch_path_h)
        idx_test = [seq_index[(d, w)] for d, w in zip(test["district"], test["week_start"])]
        def f_lstm(factor):
            X = seq_X[idx_test].copy()
            X[:, LSTM_RAIN_POS, LSTM_RAIN_VAR] *= factor
            return lstm.predict(X)
        predictors["LSTM"] = f_lstm

        # ---------- 2. test scores ----------
        test["Persistence baseline"] = test["cases_lag0"] * n
        test["Seasonal baseline"] = test[f"seasonal_{h}"]
        for label, predict in predictors.items():
            test[label] = predict(1.0)
        for label in ALL_MODELS:
            ok = test[label].notna()
            score_rows.append({"horizon": h, "model": label, **scores(test.loc[ok, target], test.loc[ok, label])})

        # ---------- 3. risk levels ----------
        actual_lvl = to_level(test[target], test)
        for label in ["Persistence baseline"] + ML_MODELS:
            pred_lvl = to_level(test[label], test)
            matrices[(h, label)] = confusion_matrix(actual_lvl, pred_lvl, labels=[0, 1, 2, 3])
            real_high, warn_high = actual_lvl >= 2, pred_lvl >= 2
            caught = (real_high & warn_high).sum()
            risk_rows.append({"horizon": h, "model": label,
                              "exact_accuracy": (pred_lvl == actual_lvl).mean(),
                              "high_recall": caught / real_high.sum() if real_high.sum() else np.nan,
                              "high_precision": caught / warn_high.sum() if warn_high.sum() else np.nan,
                              "very_high_caught": f"{int(((actual_lvl == 3) & (pred_lvl == 3)).sum())}/{int((actual_lvl == 3).sum())}"})
        print(f"    actual weeks per level: " + ", ".join(f"{LEVELS[i]} {int((actual_lvl == i).sum())}" for i in range(4)))

        # ---------- 4. rainfall sensitivity ----------
        for label in ML_MODELS:
            base = test[label].to_numpy()
            base_lvl = to_level(pd.Series(base), test)
            for scen, factor in SCENARIOS.items():
                p = predictors[label](factor)
                lvl = to_level(pd.Series(p), test)
                sens_rows.append(pd.DataFrame({
                    "horizon": h, "model": label, "scenario": scen,
                    "district": test["district"], "week_start": test["week_start"],
                    "change_pct": np.divide(p - base, base, out=np.zeros_like(base), where=base > 0) * 100,
                    "level_changed": (lvl != base_lvl).values}))

        test["horizon"] = h
        pred_frames.append(test.rename(columns={target: "actual"})[["district", "week_start", "horizon", "actual"] + ALL_MODELS])

    # ---------- save + print ----------
    sc = pd.DataFrame(score_rows).round(2)
    sc.to_csv(ROOT / "results/08_test_scores.csv", index=False)
    rk = pd.DataFrame(risk_rows).round(2)
    rk.to_csv(ROOT / "results/08_test_risk_scores.csv", index=False)
    preds = pd.concat(pred_frames)
    preds.to_csv(ROOT / "results/08_test_predictions.csv", index=False)
    sens = pd.concat(sens_rows, ignore_index=True)
    summ = (sens.groupby(["horizon", "model", "scenario"])
            .agg(mean_change_pct=("change_pct", "mean"),
                 median_change_pct=("change_pct", "median"),   # robust to weeks with forecasts near 0
                 weeks_level_changed_pct=("level_changed", lambda s: s.mean() * 100)).reset_index())
    summ.round(2).to_csv(ROOT / "results/08_test_sensitivity_summary.csv", index=False)
    agree = []
    for (h, scen), g in sens.groupby(["horizon", "scenario"]):
        wide = g.pivot_table(index=["district", "week_start"], columns="model", values="change_pct")
        agree.append({"horizon": h, "scenario": scen,
                      "weeks_all_models_same_direction_pct": (np.sign(wide.round(1)).nunique(axis=1) == 1).mean() * 100,
                      "mean_gap_between_models_pct_points": (wide.max(axis=1) - wide.min(axis=1)).mean()})
    agree = pd.DataFrame(agree)
    agree["horizon"] = pd.Categorical(agree["horizon"], list(HORIZONS))
    agree["scenario"] = pd.Categorical(agree["scenario"], list(SCENARIOS))
    agree = agree.sort_values(["horizon", "scenario"]).round(1)
    agree.to_csv(ROOT / "results/08_test_model_agreement.csv", index=False)

    print("\n================ FINAL TEST SCORES (2023-2025) - best first ================")
    for h in HORIZONS:
        print(f"\n--- {h} horizon ---")
        print(sc[sc["horizon"] == h].drop(columns="horizon").sort_values("MAE").to_string(index=False))
    print("\n================ RISK LEVELS (2023-2025) ================")
    print(rk.to_string(index=False))
    print("\n================ RAINFALL SENSITIVITY (2023-2025): average change in cases (%) ================")
    for h in HORIZONS:
        print(f"\n--- {h} horizon ---")
        s = summ[summ["horizon"] == h]
        print("mean:");   print(s.pivot(index="model", columns="scenario", values="mean_change_pct")[list(SCENARIOS)].round(1).to_string())
        print("median:"); print(s.pivot(index="model", columns="scenario", values="median_change_pct")[list(SCENARIOS)].round(1).to_string())
    print("\n================ MODEL AGREEMENT (2023-2025) ================")
    print(agree.to_string(index=False))

    plot_forecasts(preds)
    plot_sensitivity(summ)


def plot_forecasts(preds):
    p = preds[preds["horizon"] == "4w"]
    fig, axes = plt.subplots(3, 1, figsize=(12, 8.5), sharex=True)
    for ax, district in zip(axes, ["Galle", "Matara", "Hambantota"]):
        d = p[p["district"] == district]
        ax.plot(d["week_start"], d["actual"], color="#0B3945", lw=2.4, label="Actual")
        for m in ["Random Forest", "XGBoost", "LSTM"]:
            ax.plot(d["week_start"], d[m], color=COLORS[m], lw=1.5, label=m)
        ax.set_title(district, loc="left", fontweight="bold", color="#0B3945")
        ax.set_ylabel("Cases in next 4 weeks")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False, ncol=4, loc="upper left")
    fig.suptitle("DengueCast FINAL TEST: 4-week forecasts vs actual cases (2023–2025)",
                 fontweight="bold", color="#0B3945", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(ROOT / "results/08_test_4w_forecasts.png", dpi=150)


def plot_sensitivity(summ):
    x = [-30, -15, 0, 15, 30]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    for ax, h in zip(axes, HORIZONS):
        for m in ML_MODELS:
            s = summ[(summ["horizon"] == h) & (summ["model"] == m)].set_index("scenario")["mean_change_pct"]
            ax.plot(x, [s["-30%"], s["-15%"], 0, s["+15%"], s["+30%"]], marker="o", lw=2.2, color=COLORS[m], label=m)
        ax.axhline(0, color="#0B3945", lw=0.8)
        ax.set_xticks(x, ["−30%", "−15%", "actual", "+15%", "+30%"])
        ax.set_xlabel("Change in rainfall 2–8 weeks before")
        ax.set_title(f"{h} horizon", fontweight="bold", color="#0B3945")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Average change in predicted cases (%)")
    axes[0].legend(frameon=False)
    fig.suptitle("DengueCast FINAL TEST: model responses to rainfall changes (2023–2025)",
                 fontweight="bold", color="#0B3945", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(ROOT / "results/08_test_rainfall_sensitivity.png", dpi=150)
    print("\nSaved results/08_test_4w_forecasts.png and results/08_test_rainfall_sensitivity.png")


if __name__ == "__main__":
    main()
