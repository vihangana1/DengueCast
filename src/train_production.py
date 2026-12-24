"""
DengueCast - Stage 9: production models (for the backend / dashboard)
---------------------------------------------------------------------
The final test (2023-2025) is finished, so the models can now learn from ALL the data
(2015-2025). These are the models the backend uses to forecast the coming weeks.
Nothing about the models changes (same features, settings, log scale) - only more data.

Also writes models/production/metadata.json: the information the backend needs
(feature list, risk thresholds, primary model per horizon, test scores).

Primary model per horizon = the best model on the VALIDATION set (chosen before the test):
    1w -> XGBoost, 4w -> Random Forest, 12w -> Random Forest

Run from the DengueCast folder (after final_test.py):
    python src/train_production.py
"""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import torch

from train_baselines import feats, FEATURES, HORIZONS
from train_models import make_models
from train_lstm import build_sequences, train_one, LSTMEnsemble, WEEK_VARS, SEQ_LEN, DISTRICTS
from risk_levels import thresholds

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "models/production"
OUT.mkdir(parents=True, exist_ok=True)
PRIMARY = {"1w": "XGBoost", "4w": "Random Forest", "12w": "Random Forest"}


def usable_rows(h: str, n: int) -> np.ndarray:
    """All weeks with complete features, a known target, and no reporting gap in the past or future window."""
    weekly = pd.read_csv(ROOT / "data/processed/weekly_dataset.csv", parse_dates=["week_start"])
    ok = []
    for district, w in weekly.groupby("district"):
        w = w.sort_values("week_start").reset_index(drop=True)
        gap = w["reporting_gap"].astype(int)
        gap_future = gap[::-1].rolling(n).max()[::-1].shift(-1).fillna(1).astype(bool)
        ok.append(pd.DataFrame({"district": district, "week_start": w["week_start"], "future_ok": ~gap_future}))
    ok = feats[["district", "week_start"]].merge(pd.concat(ok), on=["district", "week_start"], how="left")
    lag_cols = [c for c in FEATURES if "lag" in c or c.endswith("_4w")]
    return (ok["future_ok"].fillna(False).values & feats[lag_cols].notna().all(axis=1).values
            & ~feats["gap_in_past"].values & feats[f"target_{h}"].notna().values)


def main():
    seq_X, seq_rows = build_sequences()
    seq_index = {(d, w): i for i, (d, w) in enumerate(zip(seq_rows["district"], seq_rows["week_start"]))}

    for h, n in HORIZONS.items():
        target = f"target_{h}"
        fit = usable_rows(h, n)
        rows = feats.loc[fit]
        print(f"{h}: training on {fit.sum()} rows ({rows['week_start'].min().date()} to {rows['week_start'].max().date()})")

        for label, model in make_models().items():
            model.fit(rows[FEATURES], rows[target])
            joblib.dump(model, OUT / f"{label.replace(' ', '_').lower()}_{h}.joblib")

        # LSTM: learn up to 2024, early-stop on 2025 (same recipe as before)
        idx = [seq_index[(d, w)] for d, w in zip(rows["district"], rows["week_start"])]
        years = rows["week_start"].dt.year.values
        Xf, yf = seq_X[idx], np.log1p(rows[target].to_numpy(dtype=np.float32))
        fm, sm = years <= 2024, years == 2025
        mean = Xf[fm].reshape(-1, Xf.shape[2]).mean(axis=0)
        std = Xf[fm].reshape(-1, Xf.shape[2]).std(axis=0) + 1e-6
        y_mean, y_std = float(yf[fm].mean()), float(yf[fm].std())
        Xs, ys = ((Xf - mean) / std).astype(np.float32), ((yf - y_mean) / y_std).astype(np.float32)
        nets = [train_one(Xs[fm], ys[fm], Xs[sm], ys[sm], s) for s in (42, 7, 2024)]
        torch.save({"mean": mean, "std": std, "y_mean": y_mean, "y_std": y_std,
                    "n_inputs": nets[0].lstm.input_size, "states": [m.state_dict() for m in nets]},
                   OUT / f"lstm_{h}.pt")

    # ---------- metadata for the backend ----------
    th = thresholds()
    test_scores = pd.read_csv(ROOT / "results/08_test_scores.csv")
    meta = {
        "trained_on": "2015-2025 (all available weeks)",
        "last_data_week": str(feats["week_start"].max().date()),
        "districts": DISTRICTS,
        "horizons": {h: n for h, n in HORIZONS.items()},
        "features": FEATURES,
        "lstm": {"seq_len": SEQ_LEN, "week_vars": WEEK_VARS},
        "lagged_rain_for_scenarios": [f"rain_lag{k}" for k in range(2, 9)],
        "primary_model": PRIMARY,
        "risk_levels": ["Low", "Medium", "High", "Very High"],
        "risk_thresholds": {h: {r["district"]: {"p50": r["p50"], "p75": r["p75"], "p90": r["p90"]}
                                for _, r in th[th["horizon"] == h].iterrows()} for h in HORIZONS},
        "test_scores_2023_2025": test_scores.to_dict(orient="records"),
    }
    (OUT / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"\nSaved {len(list(OUT.glob('*')))} files to models/production/")


if __name__ == "__main__":
    main()
