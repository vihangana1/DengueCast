"""
Tests for the guidance rules.
Run from the DengueCast folder:
    python -m pytest tests/        (or)        python tests/test_guidance.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from guidance import get_guidance, RULES, LEVELS, CATEGORIES

HORIZONS = ["1w", "4w", "12w"]


def test_every_level_and_horizon_has_a_rule():
    """Coverage: 4 levels x 3 horizons = 12 rules, each with all 5 categories filled in."""
    for level in LEVELS:
        for h in HORIZONS:
            rule = RULES["rules"][level][h]
            for c in CATEGORIES:
                assert rule.get(c, "").strip(), f"missing {c} for {level}/{h}"


def test_every_output_has_the_disclaimer():
    for level in LEVELS:
        for h in HORIZONS:
            assert "Indicative guidance only" in get_guidance(h, level)["disclaimer"]


def test_horizon_gives_the_right_guidance_type():
    assert get_guidance("12w", "High")["type"] == "Strategic"
    assert get_guidance("4w", "High")["type"] == "Tactical"
    assert get_guidance("1w", "High")["type"] == "Operational"


def test_higher_risk_gives_different_advice():
    """Consistency: each level up must change the advice (no two levels identical)."""
    for h in HORIZONS:
        texts = [" ".join(get_guidance(h, lvl)["actions"].values()) for lvl in LEVELS]
        assert len(set(texts)) == 4, f"some levels give identical advice at {h}"


def test_watch_note_only_when_range_reaches_a_higher_level():
    assert get_guidance("4w", "Medium", upper_level="High")["watch"] is not None
    assert get_guidance("4w", "High", upper_level="High")["watch"] is None      # same level
    assert get_guidance("4w", "Low", upper_level="Medium")["watch"] is None     # Medium is not a warning
    assert get_guidance("4w", "High", upper_level="Medium")["watch"] is None    # lower level


def test_plan_numbers():
    g = get_guidance("4w", "Medium", forecast=95.2, upper=190.7)
    assert g["plan_numbers"] == "Plan for about 95 cases; prepare for up to 191."


def test_bad_input_is_rejected():
    for bad in [("2w", "High"), ("4w", "Extreme")]:
        try:
            get_guidance(*bad)
            assert False, f"{bad} should raise ValueError"
        except ValueError:
            pass


if __name__ == "__main__":
    tests = [f for name, f in dict(globals()).items() if name.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS  {t.__name__}")
    print(f"\nAll {len(tests)} tests passed.")
