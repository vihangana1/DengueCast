"""
Tests for the DengueCast API.
Run from the DengueCast folder:
    python -m pytest tests/ -v
The NASA POWER call is replaced by fake weather in the live-forecast tests, so these
tests do not need the internet.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api.main import app                        # noqa: E402
from api.service import get_service             # noqa: E402

client = TestClient(app)
WEEK = "2024-06-01"       # a replay week inside the test period


# ------------------------------------------------------------------ system ----
def test_health():
    assert client.get("/api/health").json() == {"status": "ok"}


def test_meta_lists_only_test_period_weeks_for_replay():
    m = client.get("/api/meta").json()
    assert m["districts"] == ["Galle", "Matara", "Hambantota"]
    assert m["replay_weeks"][0] >= "2023-01-01" and m["replay_weeks"][-1] <= "2025-12-31"


# ------------------------------------------------------------------ replay ----
def test_replay_returns_forecast_range_risk_and_guidance():
    r = client.get("/api/replay", params={"district": "Matara", "horizon": "4w", "week_start": WEEK})
    assert r.status_code == 200
    j = r.json()
    assert j["lower"] <= j["forecast"] <= j["upper"]
    assert j["risk_level"] in ["Low", "Medium", "High", "Very High"]
    assert j["primary_model"] == "Random Forest"
    assert set(j["all_models"]) == {"Linear Regression", "Random Forest", "XGBoost", "LSTM"}
    assert "Indicative guidance only" in j["guidance"]["disclaimer"]
    assert len(j["future_actual"]) == 4            # the 4 weeks after the forecast week


def test_replay_refuses_weeks_seen_in_training():
    r = client.get("/api/replay", params={"district": "Galle", "horizon": "4w", "week_start": "2019-06-01"})
    assert r.status_code == 400
    assert "2023-2025" in r.json()["detail"]


@pytest.mark.parametrize("params", [
    {"district": "Colombo", "horizon": "4w", "week_start": WEEK},     # unknown district
    {"district": "Galle", "horizon": "2w", "week_start": WEEK},       # unknown horizon
    {"district": "Galle", "horizon": "4w", "week_start": "not-a-date"},
])
def test_bad_inputs_are_rejected(params):
    assert client.get("/api/replay", params=params).status_code == 422


def test_series_ranges_contain_the_forecast():
    pts = client.get("/api/series", params={"district": "Galle", "horizon": "12w"}).json()["points"]
    assert len(pts) > 100
    assert all(p["lower"] <= p["forecast"] <= p["upper"] for p in pts)


# --------------------------------------------------------------- scenarios ----
def scenario(pct, horizon="4w"):
    return client.post("/api/scenario", json={"district": "Galle", "horizon": horizon,
                                               "week_start": WEEK, "rain_change_pct": pct}).json()


def test_zero_rain_change_gives_zero_change():
    for m in scenario(0)["models"]:
        assert m["change_pct"] == 0
        assert m["scenario_prediction"] == m["actual_rain_prediction"]


def test_scenario_returns_all_four_models_and_a_curve():
    s = scenario(30)
    assert [m["model"] for m in s["models"]] == ["Linear Regression", "Random Forest", "XGBoost", "LSTM"]
    assert [c["rain_change_pct"] for c in s["curve"]] == list(range(-30, 31, 5))


def test_linear_regression_responds_most_to_rain():
    """Matches the research finding: LR reacts most strongly to rainfall changes."""
    changes = {m["model"]: abs(m["change_pct"]) for m in scenario(30)["models"]}
    assert changes["Linear Regression"] > changes["Random Forest"]


def test_scenario_limits():
    r = client.post("/api/scenario", json={"district": "Galle", "horizon": "4w",
                                           "week_start": WEEK, "rain_change_pct": 80})
    assert r.status_code == 422


# ------------------------------------------------------------ explanations ----
def test_explain_returns_top_features_and_groups():
    e = client.get("/api/explain", params={"district": "Galle", "horizon": "4w", "week_start": WEEK}).json()
    assert len(e["features"]) == 10
    assert set(e["groups"]) == {"Past cases", "Rainfall", "Temp + humidity", "Season + district"}


def test_performance_has_all_tables():
    p = client.get("/api/performance").json()
    for key in ["test_scores", "test_risk_scores", "test_sensitivity", "range_coverage"]:
        assert len(p[key]) > 0


# ---------------------------------------------------------------- live mode ----
def fake_nasa(self, lat, lon, start, end):
    days = pd.date_range(start, end)
    rng = np.random.default_rng(0)
    return pd.DataFrame({"temp": 27.0, "humidity": 82.0, "rain": rng.gamma(1.0, 6.0, len(days))}, index=days)


def test_live_forecast_with_fake_weather(monkeypatch):
    monkeypatch.setattr(type(get_service()), "fetch_nasa_daily", fake_nasa)
    r = client.post("/api/live-forecast", json={"district": "Galle", "week_end": "2026-12-18",
                                                "recent_cases": [20, 22, 25, 24, 30, 35, 33, 40, 45]})
    assert r.status_code == 200
    j = r.json()
    assert set(j["forecasts"]) == {"1w", "4w", "12w"}
    assert len(j["weather_used"]) == 9
    for f in j["forecasts"].values():
        assert f["lower"] <= f["forecast"] <= f["upper"]


def test_live_forecast_rejects_missing_weather(monkeypatch):
    def missing(self, lat, lon, start, end):
        df = fake_nasa(self, lat, lon, start, end)
        df.iloc[-1] = -999                      # NASA's "no data yet" value
        return df
    monkeypatch.setattr(type(get_service()), "fetch_nasa_daily", missing)
    r = client.post("/api/live-forecast", json={"district": "Galle", "week_end": "2026-12-18",
                                                "recent_cases": [20] * 9})
    assert r.status_code == 400


def test_live_forecast_needs_nine_weeks_of_cases():
    r = client.post("/api/live-forecast", json={"district": "Galle", "week_end": "2026-12-18",
                                                "recent_cases": [20, 22, 25]})
    assert r.status_code == 422


def test_nasa_down_gives_503(monkeypatch):
    """If NASA POWER can't be reached, the API says so clearly (503), not a crash."""
    import requests

    def no_internet(*args, **kwargs):
        raise requests.ConnectionError("no internet")
    monkeypatch.setattr(requests, "get", no_internet)
    r = client.post("/api/live-forecast", json={"district": "Galle", "week_end": "2026-12-18",
                                                "recent_cases": [20, 22, 25, 24, 30, 35, 33, 40, 45]})
    assert r.status_code == 503
    assert "NASA" in r.json()["detail"]
