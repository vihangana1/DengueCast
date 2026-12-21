"""
DengueCast - first look at the data
Plots weekly dengue cases (line) and weekly rainfall (bars) for each district,
with the train / validation / test periods and the flagged reporting gaps.

Run from the DengueCast folder:
    python src/plot_overview.py
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ROOT = Path(__file__).resolve().parents[1]
data = pd.read_csv(ROOT / "data/processed/weekly_dataset.csv", parse_dates=["week_start"])
(ROOT / "results").mkdir(exist_ok=True)

PERIODS = [("Train", "2015-01-01", "2020-12-31", "#EAF3F5"),
           ("Validation", "2021-01-01", "2022-12-31", "#FFF4E0"),
           ("Test", "2023-01-01", "2025-12-31", "#FDECEA")]
CASES, RAIN = "#0B3945", "#5EC2D6"

fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
for ax, district in zip(axes, ["Galle", "Matara", "Hambantota"]):
    d = data[data["district"] == district]

    rain_ax = ax.twinx()
    for name, start, end, colour in PERIODS:
        rain_ax.axvspan(pd.Timestamp(start), pd.Timestamp(end), color=colour, zorder=0)
        if district == "Galle":
            ax.text(pd.Timestamp(start) + pd.Timedelta(days=20), 1.02, name,
                    transform=ax.get_xaxis_transform(), fontsize=10, color="#555")

    rain_ax.bar(d["week_start"], d["rain_mm"], width=6, color=RAIN, alpha=0.6, zorder=1)
    rain_ax.set_ylabel("Rain (mm/week)", color="#1B7F9E", fontsize=9)
    rain_ax.tick_params(axis="y", colors="#1B7F9E", labelsize=8)
    rain_ax.spines[["top"]].set_visible(False)

    ax.plot(d["week_start"], d["cases"], color=CASES, linewidth=1.4, zorder=3)
    gaps = d[d["reporting_gap"]]
    ax.scatter(gaps["week_start"], gaps["cases"], color="#E8664F", s=12, zorder=4,
               label="Reporting gap (flagged)")
    ax.set_zorder(rain_ax.get_zorder() + 1)
    ax.patch.set_visible(False)

    ax.set_title(district, loc="left", fontsize=12, fontweight="bold", color=CASES)
    ax.set_ylabel("Dengue cases/week", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    if len(gaps):
        ax.legend(loc="upper right", fontsize=8, frameon=False)

axes[-1].xaxis.set_major_locator(mdates.YearLocator())
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
fig.suptitle("DengueCast: weekly dengue cases and rainfall, Southern Province (2015–2025)",
             fontsize=14, fontweight="bold", color=CASES, x=0.01, ha="left")
fig.tight_layout()
out = ROOT / "results/01_cases_and_rain.png"
fig.savefig(out, dpi=150)
print("Saved", out)
