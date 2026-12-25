"""Predict from field readings with the locked final model.

Usage:  python -m src.predict --date 2025-07-15 --turbidity 12 --temperature 24 --ph 7.4 --oxygen 7.1 --conductance 180

The result is a chance that a single sample exceeds 410 E. coli per 100 mL. It is not a laboratory
result and never shows that water is safe.
"""
import argparse
import json
import math
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd

from src.config import CORE_FEATURES, PHYSICAL_LIMITS, ROOT

MODEL = ROOT / "models" / "final.joblib"
REFERENCE = ROOT / "models" / "final_reference.json"  # written by src.dashboard_data
CHOICE = ROOT / "reports" / "results" / "final_choice.json"

READINGS = [*CORE_FEATURES, "turbidity_ntu"]
NAMES = {"temperature_c": "water temperature", "ph": "pH", "dissolved_oxygen_mgl": "dissolved oxygen",
         "conductance_uscm": "conductance", "turbidity_ntu": "turbidity"}
LIMITS = {**{c: PHYSICAL_LIMITS[c] for c in CORE_FEATURES}, "turbidity_ntu": (0, 10_000)}
CLEAR_WATER_NTU = 3  # at or below this the model caught 2 of 29 exceedances in 2025
# Temperature, season and oxygen mostly cancel, so separate bars would mislead (see Phase 7).
JOINT = "Temperature + season + oxygen"
CONTRIBUTION = {"turbidity_ntu": "Turbidity", "conductance_uscm": "Conductance", "ph": "pH",
                **{c: JOINT for c in ("temperature_c", "dissolved_oxygen_mgl", "oxygen_percent",
                                      "season_sin", "season_cos")}}


@dataclass
class Prediction:
    probability: float
    threshold: float
    base: float                 # log-odds of an average training sample
    contributions: pd.Series    # log-odds added by each group of inputs
    warnings: list = field(default_factory=list)

    @property
    def alert(self):
        return self.probability >= self.threshold


def check_readings(readings):
    """Return finite readings within physical limits; raise ValueError otherwise."""
    unknown = set(readings) - set(READINGS)
    if unknown:
        raise ValueError(f"Unknown readings: {sorted(unknown)}")
    out = {}
    for c in READINGS:
        v = readings.get(c)
        if v is None or (isinstance(v, float) and math.isnan(v)):
            out[c] = np.nan
            continue
        low, high = LIMITS[c]
        if not low <= float(v) <= high:
            raise ValueError(f"The {NAMES[c]} must be between {low:,} and {high:,}.")
        out[c] = float(v)
    if np.isnan(out["turbidity_ntu"]):
        raise ValueError("Turbidity is required. Without it the model is not useful.")
    if all(np.isnan(out[c]) for c in CORE_FEATURES):
        raise ValueError("Enter at least one reading besides turbidity.")
    return out


class Predictor:
    def __init__(self):
        self.model = joblib.load(MODEL)
        self.threshold = json.loads(CHOICE.read_text())["final"]["threshold"]
        reference = json.loads(REFERENCE.read_text())
        self.means, self.usual = pd.Series(reference["means"]), reference["usual_range"]

    def predict(self, readings, date):
        values = check_readings(readings)
        angle = 2 * np.pi * pd.Timestamp(date).day_of_year / 365.25
        X = pd.DataFrame([{**values, "season_sin": np.sin(angle), "season_cos": np.cos(angle)}])
        X = X[list(self.model.feature_names_in_)]
        prepared = self.model[:-1].transform(X).iloc[0]
        weights = pd.Series(self.model[-1].coef_[0], index=prepared.index)
        # For logistic regression this is exactly the SHAP value.
        parts = weights * (prepared - self.means[prepared.index])
        base = float(self.model[-1].intercept_[0] + weights @ self.means[prepared.index])
        return Prediction(float(self.model.predict_proba(X)[0, 1]), self.threshold, base,
                          parts.groupby(parts.index.map(CONTRIBUTION)).sum(), self.warn(values))

    def warn(self, values):
        out = []
        missing = [NAMES[c] for c in READINGS if np.isnan(values[c])]
        if missing:
            out.append(f"Not entered: {', '.join(missing)}. A typical training value was used instead.")
        for c in READINGS:
            low, high = self.usual[c]
            if values[c] < low or values[c] > high:  # False for missing values
                out.append(f"This {NAMES[c]} is unusual: 98% of training samples were between "
                           f"{low:,.4g} and {high:,.4g}. The result is less reliable.")
        if values["turbidity_ntu"] <= CLEAR_WATER_NTU:
            out.append("Clear water is this model's blind spot. It misses most contaminated samples "
                       f"with turbidity of {CLEAR_WATER_NTU} NTU or less.")
        return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--date", required=True)
    for name in ("turbidity", "temperature", "ph", "oxygen", "conductance"):
        p.add_argument(f"--{name}", type=float, required=name == "turbidity")
    a = p.parse_args()
    try:
        r = Predictor().predict({"turbidity_ntu": a.turbidity, "temperature_c": a.temperature, "ph": a.ph,
                                 "dissolved_oxygen_mgl": a.oxygen, "conductance_uscm": a.conductance}, a.date)
    except ValueError as error:
        p.error(str(error))
    print(f"Chance of exceeding 410 per 100 mL: {r.probability:.0%} (alert at {r.threshold:.0%} or more)")
    print("Alert: test this sample first." if r.alert else
          "No alert. This does not show that the water is safe.")
    print("What moved this prediction (log-odds):", r.contributions.round(2).to_dict())
    for w in r.warnings:
        print("Note:", w)


if __name__ == "__main__":
    main()
