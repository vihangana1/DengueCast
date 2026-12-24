"""
DengueCast backend - service layer
----------------------------------
All the forecasting logic the API needs, kept separate from the web routes (main.py)
so it can be tested on its own.

Two sets of models:
  - FINAL models (models/final, trained on 2015-2022)      -> Replay mode on 2023-2025
    (these years were never seen in training, so replay results are honest)
  - PRODUCTION models (models/production, trained on 2015-2025) -> Live forecasts

Primary model per horizon (chosen on the validation set): 1w XGBoost, 4w/12w Random Forest.
"""
from __future__ import annotations

import io
import json
import sys
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
import torch

# On Apple Silicon Macs, PyTorch's oneDNN (mkldnn) LSTM kernel can fail with
# "could not create a primitive" when called from FastAPI's worker threads.
# The plain PyTorch kernel gives the same numbers, so we switch oneDNN off here.
torch.backends.mkldnn.enabled = False

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from train_baselines import feats as _feats, FEATURES, HORIZONS          # noqa: E402
from train_lstm import (build_sequences, LSTMForecaster, LSTMEnsemble,    # noqa: E402
                        WEEK_VARS, SEQ_LEN, DISTRICTS)
from risk_levels import thresholds                                       # noqa: E402
from guidance import get_guidance                                        # noqa: E402

LEVELS = ["Low", "Medium", "High", "Very High"]
ML_MODELS = ["Linear Regression", "Random Forest", "XGBoost", "LSTM"]
PRIMARY = {"1w": "XGBoost", "4w": "Random Forest", "12w": "Random Forest"}
LAGGED_RAIN = [f"rain_lag{k}" for k in range(2, 9)]
LSTM_RAIN_POS = [SEQ_LEN - 1 - k for k in range(2, 9)]
LSTM_RAIN_VAR = WEEK_VARS.index("rain_mm")
STATIONS = {"Galle": ["Galle", "Elpitiya", "Hiniduma"],
            "Matara": ["Matara", "Deniyaya"],
            "Hambantota": ["Hambantota", "Tangalle", "Tissamaharama"]}
NASA_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"


class InputError(ValueError):
    """Bad request from the user (shown as HTTP 400)."""


class WeatherError(RuntimeError):
    """NASA POWER could not be reached (shown as HTTP 503)."""


def _file(label: str) -> str:
    return label.replace(" ", "_").lower()


def _load_lstm(path: Path) -> LSTMEnsemble:
    d = torch.load(path, weights_only=False)
    nets = []
    for state in d["states"]:
        m = LSTMForecaster(d["n_inputs"])
        m.load_state_dict(state)
        nets.append(m.eval())
    return LSTMEnsemble(d["mean"], d["std"], d["y_mean"], d["y_std"], nets)


def _clean(obj):
    """Make numpy / NaN values JSON-safe."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if np.isnan(obj) else round(float(obj), 2)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (pd.Timestamp, date)):
        return str(obj)[:10]
    return obj


class DengueService:
    def __init__(self):
        self.feats = _feats.copy()
        self.weekly = pd.read_csv(ROOT / "data/processed/weekly_dataset.csv", parse_dates=["week_start"])
        self.th = thresholds()
        self.factors = pd.read_csv(ROOT / "results/10_interval_factors.csv")
        self.models = {"final": {}, "production": {}}
        for h in HORIZONS:
            self.models["final"][h] = {m: joblib.load(ROOT / f"models/final/{_file(m)}_{h}.joblib")
                                       for m in ML_MODELS if m != "LSTM"}
            self.models["final"][h]["LSTM"] = _load_lstm(ROOT / f"models/lstm_final_{h}.pt")
            self.models["production"][h] = {m: joblib.load(ROOT / f"models/production/{_file(m)}_{h}.joblib")
                                            for m in ML_MODELS if m != "LSTM"}
            self.models["production"][h]["LSTM"] = _load_lstm(ROOT / f"models/production/lstm_{h}.pt")
        self.seq_X, seq_rows = build_sequences()
        self.seq_index = {(d, w): i for i, (d, w) in enumerate(zip(seq_rows["district"], seq_rows["week_start"]))}
        train = self.feats[self.feats["split"].isin(["train", "validation"])]
        self.rain_max = train[LAGGED_RAIN].max()
        self.test_weeks = sorted(self.feats.loc[self.feats["split"] == "test", "week_start"].unique())
        self.coords = {s: self._station_coords(s) for ss in STATIONS.values() for s in ss}
        self._series_cache = {}

    # ------------------------------------------------------------------ helpers ----
    @staticmethod
    def _station_coords(name: str) -> tuple[float, float]:
        for line in (ROOT / f"data/raw/{name}.csv").read_text().splitlines():
            if line.startswith("Location"):
                parts = line.split()
                return float(parts[2]), float(parts[4])
        raise RuntimeError(f"no coordinates for {name}")

    def check(self, district: str, horizon: str):
        if district not in STATIONS:
            raise InputError(f"Unknown district '{district}'. Use one of {list(STATIONS)}.")
        if horizon not in HORIZONS:
            raise InputError(f"Unknown horizon '{horizon}'. Use one of {list(HORIZONS)}.")

    def level(self, value: float, district: str, horizon: str) -> str:
        t = self.th[(self.th["district"] == district) & (self.th["horizon"] == horizon)].iloc[0]
        return LEVELS[int(value >= t["p50"]) + int(value >= t["p75"]) + int(value >= t["p90"])]

    def likely_range(self, value: float, district: str, horizon: str, model: str) -> tuple[float, float]:
        f = self.factors[(self.factors["district"] == district) & (self.factors["horizon"] == horizon)
                         & (self.factors["model"] == model)].iloc[0]
        return (max(0.0, (value + 1) * f["low_factor"] - 1), max(0.0, (value + 1) * f["high_factor"] - 1))

    def _predict(self, model_set: str, horizon: str, X: pd.DataFrame, seq: np.ndarray,
                 rain_factor: float = 1.0) -> dict:
        X = X[FEATURES].astype(float)          # one-row tables arrive as text columns
        X[LAGGED_RAIN] = X[LAGGED_RAIN] * rain_factor
        seq = seq.copy()
        seq[:, LSTM_RAIN_POS, LSTM_RAIN_VAR] *= rain_factor
        out = {}
        for m, model in self.models[model_set][horizon].items():
            p = model.predict(seq) if m == "LSTM" else model.predict(X[FEATURES])
            out[m] = np.clip(np.asarray(p, dtype=float), 0, None)
        return out

    def _row(self, district: str, when) -> pd.Series:
        when = pd.Timestamp(when)
        r = self.feats[(self.feats["district"] == district) & (self.feats["week_start"] == when)]
        if r.empty:
            raise InputError(f"No data for {district} in the week starting {when.date()}.")
        return r.iloc[0]

    def _summary(self, preds: dict, district: str, horizon: str) -> dict:
        primary = PRIMARY[horizon]
        value = float(preds[primary])
        lo, hi = self.likely_range(value, district, horizon, primary)
        lvl, upper_lvl = self.level(value, district, horizon), self.level(hi, district, horizon)
        return {
            "primary_model": primary,
            "forecast": value, "lower": lo, "upper": hi,
            "risk_level": lvl, "upper_risk_level": upper_lvl,
            "all_models": {m: float(v) for m, v in preds.items()},
            "guidance": get_guidance(horizon, lvl, upper_level=upper_lvl, forecast=value, upper=hi),
        }

    # ------------------------------------------------------------------- public ----
    def meta(self) -> dict:
        return _clean({
            "districts": list(STATIONS), "horizons": HORIZONS, "models": ML_MODELS,
            "primary_model": PRIMARY, "risk_levels": LEVELS,
            "replay_weeks": [str(w)[:10] for w in self.test_weeks],
            "last_data_week": str(self.feats["week_start"].max())[:10],
        })

    def replay(self, district: str, horizon: str, when) -> dict:
        """Forecast made at the end of a past week (2023-2025) with the FINAL models, next to what happened."""
        self.check(district, horizon)
        row = self._row(district, when)
        if row["split"] != "test":
            raise InputError("Replay is only available for 2023-2025 (weeks the models never saw in training).")
        idx = self.seq_index[(district, row["week_start"])]
        preds = {m: v[0] for m, v in self._predict("final", horizon, row.to_frame().T, self.seq_X[[idx]]).items()}
        n = HORIZONS[horizon]
        w = self.weekly[self.weekly["district"] == district].set_index("week_start")["cases"]
        pos = w.index.get_loc(row["week_start"])
        out = self._summary(preds, district, horizon)
        actual = row[f"target_{horizon}"]
        out.update({
            "district": district, "horizon": horizon, "week_start": row["week_start"],
            "actual": None if pd.isna(actual) else float(actual),
            "actual_risk_level": None if pd.isna(actual) else self.level(float(actual), district, horizon),
            "persistence_baseline": float(row["cases_lag0"] * n),
            "history": [{"week_start": d, "cases": int(c)} for d, c in w.iloc[max(0, pos - 25): pos + 1].items()],
            "future_actual": [{"week_start": d, "cases": int(c)} for d, c in w.iloc[pos + 1: pos + 1 + n].items()],
        })
        return _clean(out)

    def series(self, district: str, horizon: str) -> dict:
        """All replay forecasts for one district + horizon (for the chart), with likely ranges."""
        self.check(district, horizon)
        key = (district, horizon)
        if key not in self._series_cache:
            rows = self.feats[(self.feats["district"] == district) & (self.feats["split"] == "test")
                              & self.feats[f"use_{horizon}"]]
            idx = [self.seq_index[(district, w)] for w in rows["week_start"]]
            preds = self._predict("final", horizon, rows, self.seq_X[idx])
            primary = PRIMARY[horizon]
            ranges = [self.likely_range(v, district, horizon, primary) for v in preds[primary]]
            self._series_cache[key] = _clean({
                "district": district, "horizon": horizon, "primary_model": primary,
                "points": [{"week_start": w, "actual": float(a), "forecast": float(p), "lower": lo, "upper": hi}
                           for w, a, p, (lo, hi) in zip(rows["week_start"], rows[f"target_{horizon}"],
                                                         preds[primary], ranges)],
            })
        return self._series_cache[key]

    def scenario(self, district: str, horizon: str, when, rain_change_pct: float) -> dict:
        """Rainfall what-if: change rainfall 2-8 weeks before by rain_change_pct, for all 4 models."""
        self.check(district, horizon)
        if not -50 <= rain_change_pct <= 50:
            raise InputError("rain_change_pct must be between -50 and 50.")
        row = self._row(district, when)
        X, seq = row.to_frame().T, self.seq_X[[self.seq_index[(district, row["week_start"])]]]
        model_set = "final" if row["split"] == "test" else "production"
        base = {m: float(v[0]) for m, v in self._predict(model_set, horizon, X, seq).items()}
        factor = 1 + rain_change_pct / 100
        scen = {m: float(v[0]) for m, v in self._predict(model_set, horizon, X, seq, factor).items()}
        models = []
        for m in ML_MODELS:
            change = (scen[m] - base[m]) / base[m] * 100 if base[m] > 0 else 0.0
            models.append({"model": m, "actual_rain_prediction": base[m], "scenario_prediction": scen[m],
                           "change_pct": change,
                           "actual_rain_level": self.level(base[m], district, horizon),
                           "scenario_level": self.level(scen[m], district, horizon)})
        curve = []
        for pct in range(-30, 31, 5):
            p = self._predict(model_set, horizon, X, seq, 1 + pct / 100)
            curve.append({"rain_change_pct": pct, **{m: float(v[0]) for m, v in p.items()}})
        signs = {int(np.sign(round(x["change_pct"], 1))) for x in models}
        out_of_range = bool((X[LAGGED_RAIN].iloc[0].astype(float) * factor > self.rain_max.astype(float)).any())
        return _clean({
            "district": district, "horizon": horizon, "week_start": row["week_start"],
            "rain_change_pct": rain_change_pct, "models": models, "curve": curve,
            "models_agree_on_direction": len(signs) == 1,
            "out_of_training_range": out_of_range,
            "note": "Sensitivity of the models, not a causal effect of rain.",
        })

    @lru_cache(maxsize=3)
    def _explainer(self, horizon: str):
        import shap
        return shap.TreeExplainer(self.models["final"][horizon]["Random Forest"].regressor_)

    def explain(self, district: str, horizon: str, when) -> dict:
        """SHAP explanation of the Random Forest forecast for one week (log scale of cases)."""
        self.check(district, horizon)
        row = self._row(district, when)
        X = row.to_frame().T[FEATURES].astype(float)
        sv = self._explainer(horizon).shap_values(X)[0]
        groups = {"Past cases": [f for f in FEATURES if f.startswith("cases")],
                  "Rainfall": [f for f in FEATURES if f.startswith(("rain", "max_daily"))],
                  "Temp + humidity": ["temp_mean_4w", "humidity_mean_4w"],
                  "Season + district": ["season_sin", "season_cos", "is_Galle", "is_Hambantota", "is_Matara"]}
        contrib = pd.Series(sv, index=FEATURES)
        top = contrib.abs().sort_values(ascending=False).head(10).index
        return _clean({
            "district": district, "horizon": horizon, "week_start": row["week_start"], "model": "Random Forest",
            "features": [{"feature": f, "value": float(X.iloc[0][f]), "shap": float(contrib[f])} for f in top],
            "groups": {g: float(contrib[c].abs().sum()) for g, c in groups.items()},
            "note": "Positive SHAP pushes the forecast up, negative pushes it down (log scale).",
        })

    def performance(self) -> dict:
        r = lambda f: pd.read_csv(ROOT / f"results/{f}").replace({np.nan: None}).to_dict(orient="records")
        cov = pd.read_csv(ROOT / "results/10_interval_coverage_test.csv")
        return _clean({
            "test_scores": r("08_test_scores.csv"),
            "test_risk_scores": r("08_test_risk_scores.csv"),
            "test_sensitivity": r("08_test_sensitivity_summary.csv"),
            "test_agreement": r("08_test_model_agreement.csv"),
            "range_coverage": cov[cov["district"] == "ALL"].replace({np.nan: None}).to_dict(orient="records"),
            "shap_group_shares_4w": r("06_shap_group_shares_4w.csv"),
            "ablation_validation": r("06_ablation_validation.csv"),
            "pooled_vs_separate_validation": r("09_pooled_vs_separate_validation.csv"),
        })

    # --------------------------------------------------------------- live mode ----
    def fetch_nasa_daily(self, lat: float, lon: float, start: date, end: date) -> pd.DataFrame:
        """Daily T2M, RH2M, PRECTOTCORR from the NASA POWER API (same source as the training data)."""
        params = {"parameters": "T2M,RH2M,PRECTOTCORR", "community": "AG", "format": "JSON",
                  "latitude": lat, "longitude": lon,
                  "start": start.strftime("%Y%m%d"), "end": end.strftime("%Y%m%d")}
        try:
            resp = requests.get(NASA_URL, params=params, timeout=60)
            resp.raise_for_status()
            p = resp.json()["properties"]["parameter"]
        except (requests.RequestException, KeyError, ValueError) as e:
            raise WeatherError(str(e)) from e
        df = pd.DataFrame({"temp": p["T2M"], "humidity": p["RH2M"], "rain": p["PRECTOTCORR"]})
        df.index = pd.to_datetime(df.index, format="%Y%m%d")
        return df

    def weekly_weather(self, district: str, week_end: date) -> pd.DataFrame:
        """9 weeks of weather ending on week_end, averaged over the district's stations."""
        first = week_end - timedelta(days=7 * SEQ_LEN - 1)
        frames = [self.fetch_nasa_daily(*self.coords[s], first, week_end) for s in STATIONS[district]]
        daily = pd.concat(frames).groupby(level=0).mean()
        if (daily == -999).any().any() or len(daily) < 7 * SEQ_LEN:
            raise InputError("NASA POWER does not have complete weather for these dates yet "
                             "(recent days can be delayed). Try an earlier week.")
        daily["week"] = (daily.index - pd.Timestamp(first)).days // 7
        g = daily.groupby("week")
        return pd.DataFrame({
            "week_start": [pd.Timestamp(first) + pd.Timedelta(days=7 * i) for i in range(SEQ_LEN)],
            "rain_mm": g["rain"].sum().values,
            "rainy_days": g["rain"].apply(lambda s: int((s >= 1.0).sum())).values,
            "max_daily_rain_mm": g["rain"].max().values,
            "temp_c": g["temp"].mean().values,
            "humidity_pct": g["humidity"].mean().values,
        })

    def live_forecast(self, district: str, week_end: date, recent_cases: list[int]) -> dict:
        """Forecast from today's data: the last 9 weekly case counts (oldest first) + NASA weather."""
        if district not in STATIONS:
            raise InputError(f"Unknown district '{district}'.")
        if len(recent_cases) != SEQ_LEN or any(c < 0 for c in recent_cases):
            raise InputError(f"recent_cases must be {SEQ_LEN} non-negative weekly counts, oldest first.")
        wx = self.weekly_weather(district, week_end)
        wx["cases"] = recent_cases
        last = wx.iloc[-1]
        angle = 2 * np.pi * pd.Timestamp(last["week_start"]).isocalendar().week / 52
        row = {f"cases_lag{k}": recent_cases[-1 - k] for k in range(4)}
        row["cases_mean_4w"] = float(np.mean(recent_cases[-4:]))
        row.update({f"rain_lag{k}": float(wx["rain_mm"].iloc[-1 - k]) for k in range(9)})
        row.update({"rainy_days_4w": float(wx["rainy_days"].iloc[-4:].sum()),
                    "max_daily_rain_4w": float(wx["max_daily_rain_mm"].iloc[-4:].max()),
                    "temp_mean_4w": float(wx["temp_c"].iloc[-4:].mean()),
                    "humidity_mean_4w": float(wx["humidity_pct"].iloc[-4:].mean()),
                    "season_sin": float(np.sin(angle)), "season_cos": float(np.cos(angle))})
        row.update({f"is_{d}": int(d == district) for d in ["Galle", "Hambantota", "Matara"]})
        X = pd.DataFrame([row])
        seq_angle = 2 * np.pi * wx["week_start"].dt.isocalendar().week.astype(int) / 52
        seq = np.column_stack([np.log1p(wx["cases"]), wx["rain_mm"], wx["rainy_days"], wx["max_daily_rain_mm"],
                               wx["temp_c"], wx["humidity_pct"], np.zeros(SEQ_LEN), np.sin(seq_angle),
                               np.cos(seq_angle)] + [np.full(SEQ_LEN, float(d == district)) for d in DISTRICTS])
        seq = seq.astype(np.float32)[None, :, :]
        forecasts = {}
        for h in HORIZONS:
            preds = {m: v[0] for m, v in self._predict("production", h, X, seq).items()}
            forecasts[h] = self._summary(preds, district, h)
        return _clean({
            "district": district, "week_end": week_end, "forecasts": forecasts,
            "weather_used": wx.drop(columns="cases").to_dict(orient="records"),
            "models": "production models (trained on 2015-2025)",
        })


@lru_cache(maxsize=1)
def get_service() -> DengueService:
    return DengueService()
