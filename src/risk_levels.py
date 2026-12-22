"""
DengueCast - Stage 6: risk levels
---------------------------------
1. Thresholds: for each district and horizon, take the 50th, 75th and 90th percentiles
   of the TRAINING targets (2015-2020). Only training data is used, so no leakage.
        below P50        -> Low
        P50 to P75       -> Medium
        P75 to P90       -> High
        P90 and above    -> Very High
2. Turn every forecast AND every actual value into a level.
3. Compare predicted levels with actual levels (validation 2021-2022):
     - confusion matrix (how often each actual level was predicted as each level)
     - exact accuracy (predicted level == actual level)
     - "High or above" warnings: recall (how many real High/Very High weeks were caught)
       and precision (how many warnings were real)

Run from the DengueCast folder (after train_models.py, and train_lstm.py to include the LSTM):
    python src/risk_levels.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
LEVELS = ["Low", "Medium", "High", "Very High"]
MODELS = ["Persistence baseline", "Linear Regression", "Random Forest", "XGBoost", "LSTM"]
HORIZONS = ["1w", "4w", "12w"]


def thresholds() -> pd.DataFrame:
    feats = pd.read_csv(ROOT / "data/processed/features.csv")
    rows = []
    for h in HORIZONS:
        train = feats[(feats["split"] == "train") & feats[f"use_{h}"]]
        q = train.groupby("district")[f"target_{h}"].quantile([0.5, 0.75, 0.9]).unstack()
        q.columns = ["p50", "p75", "p90"]
        rows.append(q.assign(horizon=h).reset_index())
    return pd.concat(rows, ignore_index=True)


def to_level(values: pd.Series, t: pd.DataFrame) -> pd.Series:
    """0 = Low, 1 = Medium, 2 = High, 3 = Very High"""
    return (values >= t["p50"]).astype(int) + (values >= t["p75"]).astype(int) + (values >= t["p90"]).astype(int)


def main():
    th = thresholds()
    th.round(0).to_csv(ROOT / "results/04_risk_thresholds.csv", index=False)
    print("Risk thresholds (from training data, cases):")
    print(th.round(0).to_string(index=False), "\n")

    preds = pd.read_csv(ROOT / "results/03_validation_predictions.csv")
    lstm_file = ROOT / "results/07_lstm_validation_predictions.csv"
    if lstm_file.exists():                       # add the LSTM once train_lstm.py has been run
        preds = preds.merge(pd.read_csv(lstm_file), on=["district", "week_start", "horizon"], how="left")
    else:
        MODELS.remove("LSTM")
    preds = preds.merge(th, on=["district", "horizon"])
    preds["level_actual"] = to_level(preds["actual"], preds)

    summary, matrices = [], {}
    for h in HORIZONS:
        p = preds[preds["horizon"] == h]
        actual = p["level_actual"]
        print(f"--- {h} horizon: actual weeks per level  "
              + ", ".join(f"{LEVELS[i]} {int((actual == i).sum())}" for i in range(4)))
        for m in MODELS:
            pred = to_level(p[m], p)
            cm = confusion_matrix(actual, pred, labels=[0, 1, 2, 3])
            matrices[(h, m)] = cm
            real_high, warn_high = actual >= 2, pred >= 2
            caught = (real_high & warn_high).sum()
            summary.append({
                "horizon": h, "model": m,
                "exact_accuracy": (pred == actual).mean(),
                "high_recall": caught / real_high.sum() if real_high.sum() else np.nan,
                "high_precision": caught / warn_high.sum() if warn_high.sum() else np.nan,
                "very_high_caught": f"{int(((actual == 3) & (pred == 3)).sum())}/{int((actual == 3).sum())}",
            })

    s = pd.DataFrame(summary)
    s.round(2).to_csv(ROOT / "results/04_risk_level_scores.csv", index=False)
    print("\nRisk level scores (validation 2021-2022):")
    print(s.round(2).to_string(index=False))

    plot(matrices)


def plot(matrices: dict):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, h in zip(axes, HORIZONS):
        best = "XGBoost" if h == "1w" else "Random Forest"
        cm = matrices[(h, best)]
        ax.imshow(cm, cmap="Blues")
        for i in range(4):
            for j in range(4):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=12,
                        color="white" if cm[i, j] > cm.max() / 2 else "#0B3945")
        ax.set_xticks(range(4), LEVELS, fontsize=9)
        ax.set_yticks(range(4), LEVELS, fontsize=9)
        ax.set_xlabel("Predicted level")
        ax.set_ylabel("Actual level")
        ax.set_title(f"{h} horizon — {best}", fontweight="bold", color="#0B3945")
    fig.suptitle("DengueCast: predicted vs actual risk levels (validation 2021–2022)",
                 fontweight="bold", color="#0B3945", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(ROOT / "results/04_risk_confusion_matrices.png", dpi=150)
    print("\nSaved results/04_risk_confusion_matrices.png")


if __name__ == "__main__":
    main()
