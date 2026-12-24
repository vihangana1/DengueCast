"""
DengueCast - hospital preparedness guidance (rule-based)
--------------------------------------------------------
Turns a forecast into indicative preparedness guidance.

Inputs : horizon ("1w", "4w", "12w"), risk level of the forecast,
         and optionally the risk level of the UPPER end of the likely range.
Output : guidance type (Strategic / Tactical / Operational), actions per category,
         a "watch" note if the range could reach a higher level, and a disclaimer.

The rules live in data/guidance_rules.json (not in the code), so they can be reviewed
and changed without touching Python.

Example:
    python src/guidance.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RULES = json.loads((ROOT / "data/guidance_rules.json").read_text())
LEVELS = ["Low", "Medium", "High", "Very High"]
CATEGORIES = ["monitoring", "beds", "staffing", "supplies", "coordination"]


def get_guidance(horizon: str, level: str, upper_level: str | None = None,
                 forecast: float | None = None, upper: float | None = None) -> dict:
    if horizon not in RULES["horizon_types"]:
        raise ValueError(f"Unknown horizon: {horizon}")
    if level not in LEVELS:
        raise ValueError(f"Unknown risk level: {level}")

    rule = RULES["rules"][level][horizon]
    out = {
        "horizon": horizon,
        "risk_level": level,
        "type": RULES["horizon_types"][horizon]["type"],
        "lead_time": RULES["horizon_types"][horizon]["lead_time"],
        "actions": {c: rule[c] for c in CATEGORIES},
        "watch": None,
        "plan_numbers": None,
        "disclaimer": RULES["disclaimer"],
    }
    # secondary "watch" note: the likely range reaches a HIGHER level than the forecast
    if upper_level and LEVELS.index(upper_level) > LEVELS.index(level) and LEVELS.index(upper_level) >= 2:
        out["watch"] = (f"Watch: the likely range could reach {upper_level}. "
                        f"Consider the {upper_level} actions as a backup plan.")
    if forecast is not None and upper is not None:
        out["plan_numbers"] = f"Plan for about {forecast:.0f} cases; prepare for up to {upper:.0f}."
    return out


def print_guidance(g: dict):
    print(f"\n[{g['risk_level']}] {g['type']} guidance ({g['horizon']}, {g['lead_time']})")
    if g["plan_numbers"]:
        print("  " + g["plan_numbers"])
    for c, text in g["actions"].items():
        print(f"  - {c.capitalize():<13} {text}")
    if g["watch"]:
        print("  ! " + g["watch"])
    print("  * " + g["disclaimer"])


if __name__ == "__main__":
    print_guidance(get_guidance("4w", "Medium", upper_level="High", forecast=95, upper=191))
    print_guidance(get_guidance("12w", "Very High"))
