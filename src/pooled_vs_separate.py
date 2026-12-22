"""
DengueCast - extra check: one shared model vs one model per district
--------------------------------------------------------------------
  POOLED   : one model trained on Galle + Matara + Hambantota together
             (district given as is_Galle / is_Matara / is_Hambantota)  <- what DengueCast uses
  SEPARATE : three models, each trained only on its own district

Both are trained on 2015-2020 and scored on VALIDATION (2021-2022) only.
The test years (2023-2025) are NOT used, because they were already used for the final test.
The LSTM is left out to keep this check quick; the result is shown for the other three models.

Run from the DengueCast folder:
    python src/pooled_vs_separate.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

from train_baselines import feats, FEATURES, HORIZONS
from train_models import make_models

ROOT = Path(__file__).resolve().parents[1]
DISTRICT_COLS = ["is_Galle", "is_Hambantota", "is_Matara"]
NO_DISTRICT = [f for f in FEATURES if f not in DISTRICT_COLS]


def main():
    rows = []
    for h in HORIZONS:
        target, use = f"target_{h}", f"use_{h}"
        train = feats[(feats["split"] == "train") & feats[use]]
        val = feats[(feats["split"] == "validation") & feats[use]].copy()

        for label in make_models():
            # pooled: one model for all districts
            pooled = make_models()[label].fit(train[FEATURES], train[target])
            val["pooled"] = np.clip(pooled.predict(val[FEATURES]), 0, None)

            # separate: one model per district
            val["separate"] = np.nan
            for d in ["Galle", "Matara", "Hambantota"]:
                tr_d = train[train["district"] == d]
                m = make_models()[label].fit(tr_d[NO_DISTRICT], tr_d[target])
                mask = val["district"] == d
                val.loc[mask, "separate"] = np.clip(m.predict(val.loc[mask, NO_DISTRICT]), 0, None)

            for d, g in list(val.groupby("district")) + [("ALL", val)]:
                for approach in ["pooled", "separate"]:
                    rows.append({"horizon": h, "model": label, "district": d, "approach": approach,
                                 "MAE": np.mean(np.abs(g[approach] - g[target]))})

    r = pd.DataFrame(rows)
    r.round(2).to_csv(ROOT / "results/09_pooled_vs_separate_validation.csv", index=False)

    print("Validation MAE (2021-2022): pooled vs separate - lower is better\n")
    for h in HORIZONS:
        t = (r[(r["horizon"] == h) & (r["district"] == "ALL")]
             .pivot(index="model", columns="approach", values="MAE")[["pooled", "separate"]])
        t["better"] = np.where(t["pooled"] <= t["separate"], "pooled", "separate")
        t["difference_%"] = ((t["separate"] - t["pooled"]) / t["separate"] * 100).round(1)
        print(f"--- {h} horizon (all districts) ---")
        print(t.round(2).to_string(), "\n")

    print("Per district, Random Forest, 4-week horizon:")
    t = (r[(r["horizon"] == "4w") & (r["model"] == "Random Forest") & (r["district"] != "ALL")]
         .pivot(index="district", columns="approach", values="MAE")[["pooled", "separate"]])
    print(t.round(2).to_string())


if __name__ == "__main__":
    main()
