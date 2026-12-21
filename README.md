# DengueCast

ML-based multi-horizon dengue forecasting, rainfall scenario sensitivity analysis
and decision support for Galle, Matara and Hambantota (Southern Province, Sri Lanka).

## Folder structure
- data/raw/        original files (dengue CSV + 8 NASA POWER weather files) - never edit
- data/processed/  cleaned, joined weekly dataset
- src/             Python scripts
- notebooks/       experiments
- models/          saved trained models
- results/         charts and tables for the report
- app/             dashboard (later)

## Setup
    python -m venv venv
    venv\Scripts\activate        (Mac/Linux: source venv/bin/activate)
    pip install -r requirements.txt

## Stage 2 - prepare the data
    python src/prepare_data.py     -> data/processed/weekly_dataset.csv
    python src/plot_overview.py    -> results/01_cases_and_rain.png

## weekly_dataset.csv columns
| column        | meaning |
|---------------|---------|
| district      | Galle, Matara or Hambantota |
| year, week    | epidemiological year and week number |
| week_start/end| reporting week dates |
| cases         | reported dengue cases that week |
| rain_mm       | total rainfall in the week (mm), average of district stations |
| temp_c        | mean temperature at 2 m (C) |
| humidity_pct  | mean relative humidity at 2 m (%) |
| reporting_gap | True = part of a run of 4+ zero-case weeks (likely missing reports) |

Weather stations per district:
- Galle: Galle, Elpitiya, Hiniduma
- Matara: Matara, Deniyaya
- Hambantota: Hambantota, Tangalle, Tissamaharama

## Stage 3 - features and targets
    python src/build_features.py   -> data/processed/features.csv

At the end of week t we predict:
- target_1w  = cases in week t+1
- target_4w  = total cases in weeks t+1..t+4
- target_12w = total cases in weeks t+1..t+12

Features: cases_lag0..3, cases_mean_4w, rain_lag0..8, rainy_days_4w, max_daily_rain_4w,
temp_mean_4w, humidity_mean_4w, season_sin, season_cos, district.

use_1w / use_4w / use_12w = row is usable for that horizon (no reporting gap in the
past or future window, and the target window stays inside the same split - prevents leakage).
