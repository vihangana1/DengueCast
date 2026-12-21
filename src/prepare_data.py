"""
DengueCast - Stage 2: prepare the weekly dataset
------------------------------------------------
What this script does:
  1. Loads weekly dengue cases and keeps Galle, Matara and Hambantota (2015-2025).
  2. Loads NASA POWER daily weather for 8 locations.
  3. Averages the locations in each district (e.g. Galle = Galle + Elpitiya + Hiniduma).
  4. Turns daily weather into the SAME weeks as the dengue reports:
       rainfall   -> weekly TOTAL (mm)
       temperature, humidity -> weekly AVERAGE
  5. Joins dengue + weather and saves data/processed/weekly_dataset.csv

Run from the DengueCast folder:
    python src/prepare_data.py
"""
from pathlib import Path
import io
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

START_YEAR, END_YEAR = 2015, 2025

# Which weather stations belong to which district
STATIONS = {
    "Galle":      ["Galle", "Elpitiya", "Hiniduma"],
    "Matara":     ["Matara", "Deniyaya"],
    "Hambantota": ["Hambantota", "Tangalle", "Tissamaharama"],
}


# ---------------------------------------------------------------- dengue ----
def load_dengue() -> pd.DataFrame:
    d = pd.read_csv(RAW / "srilanka_dengue_weekly.csv")
    # the source spells it "Hambanthota" - use the normal spelling
    d["district"] = d["district"].replace({"Hambanthota": "Hambantota"})
    d = d[d["district"].isin(STATIONS)]
    d["week_start"] = pd.to_datetime(d["start.date"], format="%m/%d/%Y")
    d["week_end"] = pd.to_datetime(d["end.date"], format="%m/%d/%Y")
    d = d[(d["year"] >= START_YEAR) & (d["year"] <= END_YEAR)]
    return d[["district", "year", "week", "week_start", "week_end", "cases"]]


# --------------------------------------------------------------- weather ----
def load_station(name: str) -> pd.DataFrame:
    """Read one NASA POWER file (skips the text header) and add a real date."""
    text = (RAW / f"{name}.csv").read_text()
    table = text.split("-END HEADER-")[1]
    w = pd.read_csv(io.StringIO(table))
    w["date"] = pd.to_datetime(w["YEAR"].astype(str), format="%Y") + pd.to_timedelta(w["DOY"] - 1, unit="D")
    w = w.replace(-999, pd.NA)  # NASA uses -999 for missing values
    return w.rename(columns={"T2M": "temp", "RH2M": "humidity", "PRECTOTCORR": "rain"})[
        ["date", "temp", "humidity", "rain"]]


def district_daily_weather() -> pd.DataFrame:
    frames = []
    for district, stations in STATIONS.items():
        daily = pd.concat([load_station(s) for s in stations])
        daily = daily.groupby("date", as_index=False).mean(numeric_only=True)  # average of stations
        daily["district"] = district
        frames.append(daily)
    return pd.concat(frames)


def weekly_weather(dengue: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily weather into each dengue reporting week (week_start..week_end)."""
    rows = []
    for district, weeks in dengue.groupby("district"):
        dd = daily[daily["district"] == district].set_index("date").sort_index()
        for _, wk in weeks.iterrows():
            part = dd.loc[wk["week_start"]:wk["week_end"]]
            rows.append({
                "district": district,
                "week_start": wk["week_start"],
                "rain_mm": part["rain"].sum(),
                # rainfall PATTERN, not only amount:
                "rainy_days": int((part["rain"] >= 1.0).sum()),   # days with >= 1 mm rain
                "max_daily_rain_mm": part["rain"].max(),           # heaviest single day

                "temp_c": part["temp"].mean(),
                "humidity_pct": part["humidity"].mean(),
                "weather_days": len(part),  # should be 7
            })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ main ----
def main():
    dengue = load_dengue()
    daily = district_daily_weather()
    weather = weekly_weather(dengue, daily)

    data = dengue.merge(weather, on=["district", "week_start"], how="left")
    data = data.sort_values(["district", "week_start"]).reset_index(drop=True)

    # ---- flag reporting gaps ----
    # A long run of 0-case weeks (4+ in a row) is almost always missing reports
    # (e.g. Matara March-July 2020, COVID lockdown), not a real absence of dengue.
    # We KEEP the rows but flag them, so models can skip them during training/evaluation.
    def flag_gaps(cases: pd.Series, min_run: int = 4) -> pd.Series:
        zero = cases.eq(0)
        run_id = (zero != zero.shift()).cumsum()
        run_len = zero.groupby(run_id).transform("size")
        return zero & (run_len >= min_run)

    data["reporting_gap"] = data.groupby("district")["cases"].transform(flag_gaps)

    # ---- quick checks (print them so you can see the data is OK) ----
    print("Rows per district:\n", data.groupby("district").size(), "\n")
    print("Missing values:\n", data.isna().sum(), "\n")
    print("Weeks without 7 days of weather:", int((data["weather_days"] != 7).sum()))
    print("Weeks with 0 cases:\n", data[data["cases"] == 0].groupby("district").size(), "\n")
    print("Weeks flagged as reporting gaps:\n", data[data["reporting_gap"]].groupby("district").size(), "\n")

    # drop weeks with incomplete weather (only the first week: it starts 27 Dec 2014,
    # before the NASA data begins on 1 Jan 2015, so its rainfall total would be too low)
    data = data[data["weather_days"] == 7].drop(columns="weather_days")
    num = ["rain_mm", "max_daily_rain_mm", "temp_c", "humidity_pct"]
    data[num] = data[num].round(2)
    out_file = OUT / "weekly_dataset.csv"
    data.to_csv(out_file, index=False)
    print(f"Saved {len(data)} rows -> {out_file}")


if __name__ == "__main__":
    main()
