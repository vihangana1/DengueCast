"""
DengueCast - prediction ranges (80% intervals)
----------------------------------------------
Turns each forecast into "about X cases, likely between L and U".

How the range is found (split conformal, multiplicative):
  1. On the VALIDATION years (2021-2022) take every forecast of the validation-stage models
     and its real value, and compute   ratio = (actual + 1) / (forecast + 1)
     (+1 so weeks with 0 cases still work).
  2. For each model, horizon and district keep the middle 80% of those ratios:
     the 10th percentile (low factor) and 90th percentile (high factor).
  3. For a new forecast:  L = (forecast + 1) x low  - 1,   U = (forecast + 1) x high - 1
  4. Check ONCE on the TEST years (2023-2025): did the real value fall inside the range
     about 80% of the time? ("coverage")

Also checks the "could reach High" warning: use the upper end U to decide High/Very High.

Run from the DengueCast folder (after final_test.py and train_lstm.py):
    python src/prediction_intervals.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from risk_levels import thresholds, to_level

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["Linear Regression", "Random Forest", "XGBoost", "LSTM"]
LOW_Q, HIGH_Q = 0.10, 0.90          # middle 80%


def interval_factors() -> pd.DataFrame:
    val = pd.read_csv(ROOT / "results/03_validation_predictions.csv")
    lstm = ROOT / "results/07_lstm_validation_predictions.csv"
    if lstm.exists():
        val = val.merge(pd.read_csv(lstm), on=["district", "week_start", "horizon"], how="left")
    rows = []
    for (h, d), g in val.groupby(["horizon", "district"]):
        for m in MODELS:
            ratio = (g["actual"] + 1) / (g[m] + 1)
            rows.append({"horizon": h, "district": d, "model": m,
                         "low_factor": ratio.quantile(LOW_Q), "high_factor": ratio.quantile(HIGH_Q),
                         "n_weeks": len(g)})
    return pd.DataFrame(rows)


def add_ranges(preds: pd.DataFrame, factors: pd.DataFrame, model: str) -> pd.DataFrame:
    f = factors[factors["model"] == model][["horizon", "district", "low_factor", "high_factor"]]
    out = preds.merge(f, on=["horizon", "district"], how="left")
    out["lower"] = np.clip((out[model] + 1) * out["low_factor"] - 1, 0, None)
    out["upper"] = np.clip((out[model] + 1) * out["high_factor"] - 1, 0, None)
    return out


def main():
    factors = interval_factors()
    factors.round(3).to_csv(ROOT / "results/10_interval_factors.csv", index=False)
    print("80% range factors (from validation 2021-2022), Random Forest:")
    rf = factors[factors["model"] == "Random Forest"].copy()
    rf["horizon"] = pd.Categorical(rf["horizon"], ["1w", "4w", "12w"])
    print(rf.sort_values(["horizon", "district"])[["horizon", "district", "low_factor", "high_factor"]]
          .round(2).to_string(index=False), "\n")

    test = pd.read_csv(ROOT / "results/08_test_predictions.csv")
    th = thresholds()

    # ---------- coverage on the test years ----------
    cov_rows, warn_rows = [], []
    for m in MODELS:
        t = add_ranges(test, factors, m)
        t["inside"] = (t["actual"] >= t["lower"]) & (t["actual"] <= t["upper"])
        for (h, d), g in list(t.groupby(["horizon", "district"])) + [((h, "ALL"), g) for h, g in t.groupby("horizon")]:
            cov_rows.append({"model": m, "horizon": h, "district": d,
                             "coverage_pct": g["inside"].mean() * 100,
                             "below_pct": (g["actual"] < g["lower"]).mean() * 100,
                             "above_pct": (g["actual"] > g["upper"]).mean() * 100,
                             "avg_width": (g["upper"] - g["lower"]).mean()})

        # ---------- "could reach High" warning ----------
        t = t.merge(th, on=["district", "horizon"], how="left")
        actual_lvl = to_level(t["actual"], t)
        for h, g in t.groupby("horizon"):
            a = actual_lvl[g.index] >= 2
            for rule, col in [("forecast only", m), ("could reach High (upper end)", "upper")]:
                w = to_level(g[col], g) >= 2
                caught = (a & w).sum()
                warn_rows.append({"model": m, "horizon": h, "warning rule": rule,
                                  "high_recall": caught / a.sum() if a.sum() else np.nan,
                                  "high_precision": caught / w.sum() if w.sum() else np.nan,
                                  "warnings_given": int(w.sum()), "real_high_weeks": int(a.sum())})

    cov = pd.DataFrame(cov_rows)
    cov["horizon"] = pd.Categorical(cov["horizon"], ["1w", "4w", "12w"])
    cov = cov.sort_values(["model", "horizon", "district"]).round(1)
    cov.to_csv(ROOT / "results/10_interval_coverage_test.csv", index=False)
    warn = pd.DataFrame(warn_rows).round(2)
    warn.to_csv(ROOT / "results/10_could_reach_high_test.csv", index=False)

    print("Coverage on TEST 2023-2025 (target = 80%), all districts:")
    print(cov[cov["district"] == "ALL"].pivot(index="model", columns="horizon", values="coverage_pct").to_string(), "\n")
    print("Random Forest, per district:")
    print(cov[(cov["model"] == "Random Forest")].pivot(index="district", columns="horizon",
          values="coverage_pct").to_string(), "\n")
    print("'Could reach High' warning, Random Forest (test 2023-2025):")
    print(warn[warn["model"] == "Random Forest"].drop(columns="model").to_string(index=False))

    plot(add_ranges(test, factors, "Random Forest"))


def plot(t: pd.DataFrame):
    p = t[t["horizon"] == "4w"]
    p["week_start"] = pd.to_datetime(p["week_start"])
    fig, axes = plt.subplots(3, 1, figsize=(12, 8.5), sharex=True)
    for ax, district in zip(axes, ["Galle", "Matara", "Hambantota"]):
        d = p[p["district"] == district]
        ax.fill_between(d["week_start"], d["lower"], d["upper"], color="#4CC38A", alpha=0.22,
                        label="Likely range (80%)")
        ax.plot(d["week_start"], d["Random Forest"], color="#2E9E6A", lw=1.6, label="Forecast (Random Forest)")
        ax.plot(d["week_start"], d["actual"], color="#0B3945", lw=2.2, label="Actual")
        outside = d[(d["actual"] < d["lower"]) | (d["actual"] > d["upper"])]
        ax.scatter(outside["week_start"], outside["actual"], color="#E8664F", s=14, zorder=5,
                   label="Actual outside range")
        ax.set_title(district, loc="left", fontweight="bold", color="#0B3945")
        ax.set_ylabel("Cases in next 4 weeks")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False, ncol=4, loc="upper left", fontsize=9)
    fig.suptitle("DengueCast: 4-week forecasts with likely ranges (test 2023–2025)",
                 fontweight="bold", color="#0B3945", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(ROOT / "results/10_test_4w_ranges.png", dpi=150)
    print("\nSaved results/10_test_4w_ranges.png")


if __name__ == "__main__":
    main()
