"""
DengueCast backend - REST API (FastAPI)
---------------------------------------
Run from the DengueCast folder:
    uvicorn api.main:app --reload
Then open http://127.0.0.1:8000/docs for the interactive API documentation.
"""
from datetime import date
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .service import get_service, InputError, WeatherError

District = Literal["Galle", "Matara", "Hambantota"]
Horizon = Literal["1w", "4w", "12w"]

app = FastAPI(
    title="DengueCast API",
    description="Multi-horizon dengue forecasts, rainfall scenarios, risk levels and "
                "preparedness guidance for Galle, Matara and Hambantota. "
                "Indicative decision support only - not clinical advice.",
    version="1.0.0",
)
app.add_middleware(  # allow the React dev server to call the API
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"], allow_headers=["*"],
)


def run(fn, *args):
    """Call the service and turn input problems into a clear HTTP 400 message."""
    try:
        return fn(*args)
    except InputError as e:
        raise HTTPException(status_code=400, detail=str(e))


class ScenarioRequest(BaseModel):
    district: District
    horizon: Horizon
    week_start: date = Field(description="Week to forecast from (2023-2025 for replay weeks)")
    rain_change_pct: float = Field(ge=-50, le=50, description="Change in rainfall 2-8 weeks before, in %")


class LiveRequest(BaseModel):
    district: District
    week_end: date = Field(description="Last day of the latest reported week")
    recent_cases: list[int] = Field(min_length=9, max_length=9,
                                    description="Last 9 weekly dengue counts, oldest first")


@app.get("/api/health", tags=["system"])
def health():
    return {"status": "ok"}


@app.get("/api/meta", tags=["system"])
def meta():
    return get_service().meta()


@app.get("/api/replay", tags=["forecasts"])
def replay(district: District, horizon: Horizon, week_start: date = Query(...)):
    return run(get_service().replay, district, horizon, week_start)


@app.get("/api/series", tags=["forecasts"])
def series(district: District, horizon: Horizon):
    return run(get_service().series, district, horizon)


@app.post("/api/scenario", tags=["rainfall scenarios"])
def scenario(req: ScenarioRequest):
    return run(get_service().scenario, req.district, req.horizon, req.week_start, req.rain_change_pct)


@app.get("/api/explain", tags=["explanations"])
def explain(district: District, horizon: Horizon, week_start: date = Query(...)):
    return run(get_service().explain, district, horizon, week_start)


@app.get("/api/performance", tags=["evaluation"])
def performance():
    return get_service().performance()


@app.post("/api/live-forecast", tags=["forecasts"])
def live_forecast(req: LiveRequest):
    svc = get_service()
    try:
        return svc.live_forecast(req.district, req.week_end, req.recent_cases)
    except InputError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except WeatherError as e:  # NASA API down / no internet
        raise HTTPException(status_code=503, detail=f"Could not get weather from NASA POWER: {e}")
