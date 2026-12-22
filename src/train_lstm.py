"""
DengueCast - Stage 5b: LSTM (deep learning)
-------------------------------------------
An LSTM reads the last 9 weeks IN ORDER (oldest -> newest), like reading a sentence word
by word, and keeps a "memory" of what it has seen. The other models get the same weeks as
separate columns (lag0, lag1, ...); the LSTM gets them as a sequence.

Each week in the sequence has 9 values:
  log(1 + cases), rain_mm, rainy_days, max_daily_rain_mm, temp_c, humidity_pct,
  reporting_gap (1 = fake-zero week), season_sin, season_cos
plus the district (3 values, same for every week).

Training:
  - learns from 2015-2019, uses 2020 to decide when to STOP training (early stopping),
    so the validation years (2021-2022) are still only used for scoring
  - target on the log scale, like Random Forest and XGBoost
  - 3 LSTMs with different random seeds are averaged (an "ensemble"), because one small
    neural network on ~800 rows gives unstable results

Scored on the SAME validation rows as the other models.

Run from the DengueCast folder (after train_models.py):
    python src/train_lstm.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn

from train_baselines import HORIZONS, scores

ROOT = Path(__file__).resolve().parents[1]
SEQ_LEN = 9                      # this week + 8 weeks before (same as rain_lag0..rain_lag8)
SEEDS = [42, 7, 2024]
WEEK_VARS = ["log_cases", "rain_mm", "rainy_days", "max_daily_rain_mm", "temp_c", "humidity_pct",
             "gap", "season_sin", "season_cos"]
DISTRICTS = ["Galle", "Hambantota", "Matara"]
torch.set_num_threads(2)


# ------------------------------------------------------------ build sequences ----
def build_sequences():
    """Returns X (rows x 9 weeks x 12 values) aligned with features.csv rows."""
    weekly = pd.read_csv(ROOT / "data/processed/weekly_dataset.csv", parse_dates=["week_start"])
    feats = pd.read_csv(ROOT / "data/processed/features.csv", parse_dates=["week_start"])

    weekly["log_cases"] = np.log1p(weekly["cases"])
    weekly["gap"] = weekly["reporting_gap"].astype(float)
    angle = 2 * np.pi * weekly["week_start"].dt.isocalendar().week.astype(int) / 52
    weekly["season_sin"], weekly["season_cos"] = np.sin(angle), np.cos(angle)

    X, keep = [], []
    for i, row in feats.iterrows():
        w = weekly[weekly["district"] == row["district"]].set_index("week_start")
        pos = w.index.get_loc(row["week_start"])
        if pos < SEQ_LEN - 1:
            continue
        seq = w.iloc[pos - SEQ_LEN + 1: pos + 1][WEEK_VARS].to_numpy(dtype=np.float32)
        onehot = np.tile([float(row["district"] == d) for d in DISTRICTS], (SEQ_LEN, 1))
        X.append(np.hstack([seq, onehot]))
        keep.append(i)
    return np.stack(X), feats.loc[keep].reset_index(drop=True)


# ----------------------------------------------------------------- the model ----
class LSTMForecaster(nn.Module):
    def __init__(self, n_inputs, hidden=32):
        super().__init__()
        self.lstm = nn.LSTM(n_inputs, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(hidden, 1))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)   # use the memory after the LAST week


def train_one(X_tr, y_tr, X_stop, y_stop, seed, max_epochs=300, patience=30):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = LSTMForecaster(X_tr.shape[2])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    Xt, yt = torch.tensor(X_tr), torch.tensor(y_tr)
    Xs, ys = torch.tensor(X_stop), torch.tensor(y_stop)
    best, best_state, wait = np.inf, None, 0
    for epoch in range(max_epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        for b in range(0, len(Xt), 32):                     # mini-batches of 32 weeks
            idx = perm[b:b + 32]
            opt.zero_grad()
            loss_fn(model(Xt[idx]), yt[idx]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            stop_loss = loss_fn(model(Xs), ys).item()
        if stop_loss < best - 1e-4:
            best, wait = stop_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:                            # no improvement for 30 epochs -> stop
                break
    model.load_state_dict(best_state)
    return model


class LSTMEnsemble:
    """Holds the scaler values and the 3 trained LSTMs; predicts in CASES."""
    def __init__(self, mean, std, y_mean, y_std, models):
        self.mean, self.std, self.y_mean, self.y_std, self.models = mean, std, y_mean, y_std, models

    def predict(self, X_raw):
        X = torch.tensor((X_raw - self.mean) / self.std, dtype=torch.float32)
        with torch.no_grad():
            outs = [m.eval()(X).numpy() for m in self.models]
        log_pred = np.mean(outs, axis=0) * self.y_std + self.y_mean
        return np.clip(np.expm1(log_pred), 0, None)


def save_lstm(ens: LSTMEnsemble, h: str):
    """Save only numbers (scaler values + network weights), so any script can load it."""
    torch.save({"mean": ens.mean, "std": ens.std, "y_mean": ens.y_mean, "y_std": ens.y_std,
                "n_inputs": ens.models[0].lstm.input_size,
                "states": [m.state_dict() for m in ens.models]}, ROOT / f"models/lstm_{h}.pt")


def load_lstm(h: str) -> LSTMEnsemble:
    d = torch.load(ROOT / f"models/lstm_{h}.pt", weights_only=False)
    models = []
    for state in d["states"]:
        m = LSTMForecaster(d["n_inputs"])
        m.load_state_dict(state)
        models.append(m.eval())
    return LSTMEnsemble(d["mean"], d["std"], d["y_mean"], d["y_std"], models)


def main():
    X_all, rows = build_sequences()
    years = rows["week_start"].dt.year
    results, preds = [], []

    for h in HORIZONS:
        target, use = f"target_{h}", f"use_{h}"
        is_train = (rows["split"] == "train") & rows[use]
        fit_mask = (is_train & (years <= 2019)).to_numpy()
        stop_mask = (is_train & (years == 2020)).to_numpy()
        val_mask = ((rows["split"] == "validation") & rows[use]).to_numpy()

        # scale inputs and target using the fitting rows only (no leakage)
        mean = X_all[fit_mask].reshape(-1, X_all.shape[2]).mean(axis=0)
        std = X_all[fit_mask].reshape(-1, X_all.shape[2]).std(axis=0) + 1e-6
        Xs = ((X_all - mean) / std).astype(np.float32)
        y_log = np.log1p(rows[target].to_numpy(dtype=np.float32))
        y_mean, y_std = np.nanmean(y_log[fit_mask]), np.nanstd(y_log[fit_mask])
        y = ((y_log - y_mean) / y_std).astype(np.float32)

        models = [train_one(Xs[fit_mask], y[fit_mask], Xs[stop_mask], y[stop_mask], s) for s in SEEDS]
        ens = LSTMEnsemble(mean, std, y_mean, y_std, models)
        save_lstm(ens, h)

        pred = ens.predict(X_all[val_mask])
        actual = rows.loc[val_mask, target].to_numpy()
        results.append({"horizon": h, "model": "LSTM", **scores(actual, pred)})
        preds.append(pd.DataFrame({"district": rows.loc[val_mask, "district"].values,
                                   "week_start": rows.loc[val_mask, "week_start"].values,
                                   "horizon": h, "LSTM": pred}))
        print(f"{h}: trained on {fit_mask.sum()} rows, early-stopping on {stop_mask.sum()}, "
              f"scored on {val_mask.sum()} validation rows")

    # add the LSTM to the Stage 5 tables
    lstm_preds = pd.concat(preds)
    lstm_preds.to_csv(ROOT / "results/07_lstm_validation_predictions.csv", index=False)
    old = pd.read_csv(ROOT / "results/03_model_scores_validation.csv")
    allres = pd.concat([old[old["model"] != "LSTM"], pd.DataFrame(results)]).round(2)
    allres.to_csv(ROOT / "results/07_all_model_scores_validation.csv", index=False)

    print("\nValidation scores (2021-2022), all models - best first\n")
    for h in HORIZONS:
        print(f"--- {h} horizon ---")
        print(allres[allres["horizon"] == h].drop(columns="horizon").sort_values("MAE").to_string(index=False), "\n")


if __name__ == "__main__":
    main()
